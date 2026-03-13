"""
GIA (Group Isolation Attention, LAMIC-style) attention processor.

Mục tiêu:
- Ngăn "semantic entanglement" giữa các reference: ref g chỉ attend ref g.
- Main (group 0) vẫn được attend tất cả groups (main + refs).

Quan trọng (CFG):
- Khi classifier-free guidance bật, batch thường được nhân đôi thành 2 nhánh (uncond/cond).
- GIA phải áp dụng *tách theo từng nhánh* để tránh attention bị trộn giữa uncond và cond.
"""

import torch
import torch.nn.functional as F


def build_gia_mask(batch_groups: int, seq_len_per_group: int, device, dtype, main_can_attend_all: bool = True):
    """
    Build GIA mask of shape (1, 1, total_L, total_L) for one CFG branch.

    - total_L = batch_groups * seq_len_per_group
    - group g occupies indices [g*L : (g+1)*L]
    - if main_can_attend_all: group 0 queries can attend all keys
      else: group 0 behaves like other refs (self-only)
    """
    total_L = batch_groups * seq_len_per_group
    mask = torch.full((1, 1, total_L, total_L), float("-inf"), device=device, dtype=dtype)
    for g in range(batch_groups):
        start = g * seq_len_per_group
        end = (g + 1) * seq_len_per_group
        if main_can_attend_all and g == 0:
            mask[:, :, start:end, :] = 0.0
        else:
            mask[:, :, start:end, start:end] = 0.0
    return mask


def _infer_cfg_split(batch_size: int) -> int:
    # Heuristic: SD3 typically duplicates batch for CFG; keep conservative fallback.
    return 2 if (batch_size % 2 == 0 and batch_size > 1) else 1


class TI2I_JointAttnProcessor2_0_visual_gia:
    """
    Pure GIA attention processor (no WTA, no RCM, no VTS).

    It applies GIA on the *full* attention (vision + text) inside each CFG branch.
    """

    def __init__(self, layer: int = -1, gia_on: bool = True, main_can_attend_all: bool = True, **kwargs):
        self.step = -1
        self.layer = layer
        self.gia_on = gia_on
        self.main_can_attend_all = main_can_attend_all

    def __call__(
        self,
        attn,
        hidden_states: torch.FloatTensor,
        encoder_hidden_states: torch.FloatTensor = None,
        attention_mask=None,
        *args,
        **kwargs,
    ):
        self.step += 1
        residual = hidden_states
        batch_size = hidden_states.shape[0]

        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)  # [B,H,N,D]
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        if encoder_hidden_states is None:
            out = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)
            out = out.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim).to(query.dtype)
            out = attn.to_out[0](out)
            out = attn.to_out[1](out)
            return out

        # project added (text) tokens and concat into sequence dim
        enc_q = attn.add_q_proj(encoder_hidden_states)
        enc_k = attn.add_k_proj(encoder_hidden_states)
        enc_v = attn.add_v_proj(encoder_hidden_states)

        enc_q = enc_q.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)  # [B,H,P,D]
        enc_k = enc_k.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        enc_v = enc_v.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_added_q is not None:
            enc_q = attn.norm_added_q(enc_q)
        if attn.norm_added_k is not None:
            enc_k = attn.norm_added_k(enc_k)

        query = torch.cat([query, enc_q], dim=2)  # [B,H,L,D]
        key = torch.cat([key, enc_k], dim=2)
        value = torch.cat([value, enc_v], dim=2)

        if not self.gia_on or query.size(2) != key.size(2):
            out = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)
        else:
            B, H, L, D = query.shape
            cfg = _infer_cfg_split(B)
            if cfg == 1:
                q_flat = query.reshape(1, H, B * L, D)
                k_flat = key.reshape(1, H, B * L, D)
                v_flat = value.reshape(1, H, B * L, D)
                mask = build_gia_mask(B, L, query.device, query.dtype, main_can_attend_all=self.main_can_attend_all)
                out = F.scaled_dot_product_attention(q_flat, k_flat, v_flat, attn_mask=mask, dropout_p=0.0, is_causal=False)
                out = out.reshape(B, H, L, D)
            else:
                B0 = B // cfg
                outs = []
                for t in range(cfg):
                    qb = query[t * B0 : (t + 1) * B0]
                    kb = key[t * B0 : (t + 1) * B0]
                    vb = value[t * B0 : (t + 1) * B0]

                    q_flat = qb.reshape(1, H, B0 * L, D)
                    k_flat = kb.reshape(1, H, B0 * L, D)
                    v_flat = vb.reshape(1, H, B0 * L, D)
                    mask = build_gia_mask(B0, L, query.device, query.dtype, main_can_attend_all=self.main_can_attend_all)
                    ob = F.scaled_dot_product_attention(
                        q_flat, k_flat, v_flat, attn_mask=mask, dropout_p=0.0, is_causal=False
                    ).reshape(B0, H, L, D)
                    outs.append(ob)
                out = torch.cat(outs, dim=0)

        out = out.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim).to(query.dtype)

        if encoder_hidden_states is not None:
            out, encoder_hidden_states = (
                out[:, : residual.shape[1]],
                out[:, residual.shape[1] :],
            )
            if not attn.context_pre_only:
                encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        if encoder_hidden_states is not None:
            return out, encoder_hidden_states
        return out

