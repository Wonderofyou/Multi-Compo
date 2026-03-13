"""
VTS with percentile-based adaptive token selection + WTA + RCM.

- VTS: importance = main query → ref key; (1-p)-quantile → k_eff; select top-k_eff tokens per ref.
- Main branch: main_key = [K_main_vision, K_main_text, K_ref0, K_ref1, ...], then WTA or SDPA.
- RCM (ref_control_signal): ref image → ref prompt attention → process_func (e.g. Otsu) → reweight ref2self;
  overwrite ref hidden_states so ref output is masked by alignment with ref prompt.
"""
import torch
import torch.nn.functional as F
import math


def _import_from_attn_processor():
    from src.attn_processor import (
        compute_attn_weight,
        process_attn_map_otsu,
        process_attn_map_otsu_debug,
        refer_scaled_dot_product_attention,
    )
    return compute_attn_weight, process_attn_map_otsu, process_attn_map_otsu_debug, refer_scaled_dot_product_attention


def percentile_token_count_from_importance(importance, p=0.25):
    imp = importance.float()
    q = 1.0 - p
    thresh = torch.quantile(imp, q, dim=-1, keepdim=True)
    count = (imp >= thresh).sum(dim=-1).float()
    return int(count.mean().item())


def select_top_k_visual_tokens(query, key_visual, value_visual, k=1024):
    scale = 1.0 / math.sqrt(query.size(-1))
    attn_scores = torch.matmul(query, key_visual.transpose(-2, -1)) * scale
    importance = torch.mean(attn_scores, dim=[1, 2])
    k = min(k, key_visual.size(2))
    _, top_indices = torch.topk(importance, k=k, dim=-1)
    bs, num_heads, n_visual, head_dim = key_visual.shape
    top_indices_expanded = top_indices.unsqueeze(1).unsqueeze(-1).expand(bs, num_heads, k, head_dim)
    selected_keys = torch.gather(key_visual, 2, top_indices_expanded)
    selected_values = torch.gather(value_visual, 2, top_indices_expanded)
    return selected_keys, selected_values


def WTA_scaled_dot_product_attention_visual_improved(
    query, key, value, attn_mask=None, dropout_p=0.0,
    is_causal=False, scale=None, enable_gqa=False,
    wta_parameter=None, num_refs=1, n_i=None, n_i_main=4096, n_p=333,
    wta_ref_idxs=None,
) -> torch.Tensor:
    """
    WTA over ref blocks for layout: key = [main_vision (n_i_main), main_text (n_p), ref0 (n_i), ref1 (n_i), ...].
    wta_ref_idxs: ref indices that participate in WTA (e.g. [1,2]). If None, all refs. Main (ref 0) excluded => never masked.
    """
    L, S = query.size(-2), key.size(-2)
    scale_factor = 1.0 / math.sqrt(query.size(-1)) if scale is None else scale
    attn_bias = torch.zeros(L, S, dtype=query.dtype, device=query.device)
    if is_causal:
        assert attn_mask is None
        temp_mask = torch.ones(L, S, dtype=torch.bool, device=query.device).tril(diagonal=0)
        attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
    if attn_mask is not None:
        attn_mask = attn_mask.to(query.device)
        if attn_mask.dtype == torch.bool:
            attn_bias.masked_fill_(attn_mask.logical_not(), float("-inf"))
        else:
            attn_bias = attn_bias + attn_mask
    if enable_gqa:
        key = key.repeat_interleave(query.size(-3) // key.size(-3), -3)
        value = value.repeat_interleave(query.size(-3) // value.size(-3), -3)

    attn_weight = (query @ key.transpose(-2, -1)) * scale_factor
    mean_atn_weight = torch.mean(attn_weight, dim=[0, 1])  # (L, S)
    wta_param = wta_parameter or {}
    wta_weight = wta_param.get("wta_weight", [1.0] * num_refs)
    wta_shift = wta_param.get("wta_shift", [0.0] * num_refs)
    abs_global_contextual_mean = torch.abs(torch.mean(mean_atn_weight[:, n_i_main:])).clamp(min=1e-9)

    ref_start = n_i_main + n_p
    # Only these refs participate in WTA; main (ref 0) excluded => never masked
    if wta_ref_idxs is None:
        wta_ref_idxs = list(range(num_refs))
    refer_score = []
    for ref_idx in wta_ref_idxs:
        w = wta_weight[ref_idx] if ref_idx < len(wta_weight) else 1.0
        shift = wta_shift[ref_idx] if ref_idx < len(wta_shift) else 0.0
        start = ref_start + ref_idx * n_i
        end = ref_start + (ref_idx + 1) * n_i
        if end > S:
            end = S
        if start >= end:
            total_score = torch.zeros(L, device=query.device, dtype=query.dtype)
        else:
            total_score = torch.mean(mean_atn_weight[:, start:end], dim=-1) * w + shift * abs_global_contextual_mean
        refer_score.append(total_score)
    refer_score = torch.stack(refer_score, dim=1)  # (L, len(wta_ref_idxs))
    refers_argmax_local = torch.argmax(refer_score, dim=1)  # (L,) in 0..len(wta_ref_idxs)-1

    wta_bias = torch.zeros(L, S, dtype=query.dtype, device=query.device)
    for local_idx, ref_idx in enumerate(wta_ref_idxs):
        rows_win = (refers_argmax_local == local_idx).nonzero(as_tuple=True)[0]
        if rows_win.numel() == 0:
            continue
        for r in wta_ref_idxs:
            if r == ref_idx:
                continue
            c_start = ref_start + r * n_i
            c_end = min(ref_start + (r + 1) * n_i, S)
            if c_start < c_end:
                wta_bias[rows_win, c_start:c_end] = float("-inf")
    if not wta_param.get("cross2ref", False):
        wta_bias[n_i_main:, ref_start:] = float("-inf")

    attn_weight = attn_weight + attn_bias + wta_bias
    attn_weight = torch.softmax(attn_weight, dim=-1)
    return attn_weight @ value


class TI2I_JointAttnProcessor2_0_visual_percentile:
    """
    VTS Percentile + WTA + RCM.

    - Percentile: k_eff from (1-p)-quantile of importance (main → ref); top-k_eff tokens per ref.
    - WTA: winner-take-all over refs for main branch.
    - RCM: ref_control_signal reweights ref2self (ref image ↔ ref prompt) via process_func (e.g. Otsu).
    """

    def __init__(
        self,
        layer=-1,
        contextual_replace=True,
        replace_start=0,
        replace_end=-1,
        operator="concat",
        wta_control_signal=None,
        ref_control_signal=None,
        p=0.25,
        k_min=256,
        k_max=2048,
    ):
        self.step = -1
        self.layer = layer
        self.wta_control_signal = wta_control_signal or {"on": False}
        self.ref_control_signal = ref_control_signal or {
            "on": False,
            "ref_idxs": [],
            "control_type": "main_context",
        }
        self.contextual_replace = contextual_replace
        self.replace_start = replace_start
        self.replace_end = replace_end
        self.operator = operator
        self.p = p
        self.k_min = k_min
        self.k_max = k_max
        self.debug_dict = {}

    def get_k_eff_from_percentile(self, importance_list, n_i):
        if not importance_list:
            return max(self.k_min, min(n_i // 4, self.k_max))
        counts = [percentile_token_count_from_importance(imp, p=self.p) for imp in importance_list]
        k_eff = int(sum(counts) / len(counts))
        return max(self.k_min, min(k_eff, self.k_max, n_i))

    def __call__(
        self,
        attn,
        hidden_states: torch.FloatTensor,
        encoder_hidden_states: torch.FloatTensor = None,
        attention_mask=None,
        *args,
        **kwargs,
    ) -> torch.FloatTensor:
        self.step += 1
        residual = hidden_states
        batch_size = hidden_states.shape[0]

        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        if encoder_hidden_states is None:
            hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
            hidden_states = attn.to_out[0](hidden_states)
            hidden_states = attn.to_out[1](hidden_states)
            return hidden_states

        n_i = hidden_states.shape[1]
        n_p = encoder_hidden_states.shape[1]

        encoder_hidden_states_query_proj = attn.add_q_proj(encoder_hidden_states)
        encoder_hidden_states_key_proj = attn.add_k_proj(encoder_hidden_states)
        encoder_hidden_states_value_proj = attn.add_v_proj(encoder_hidden_states)

        encoder_hidden_states_query_proj = encoder_hidden_states_query_proj.view(
            batch_size, -1, attn.heads, head_dim
        ).transpose(1, 2)
        encoder_hidden_states_key_proj = encoder_hidden_states_key_proj.view(
            batch_size, -1, attn.heads, head_dim
        ).transpose(1, 2)
        encoder_hidden_states_value_proj = encoder_hidden_states_value_proj.view(
            batch_size, -1, attn.heads, head_dim
        ).transpose(1, 2)

        if attn.norm_added_q is not None:
            encoder_hidden_states_query_proj = attn.norm_added_q(encoder_hidden_states_query_proj)
        if attn.norm_added_k is not None:
            encoder_hidden_states_key_proj = attn.norm_added_k(encoder_hidden_states_key_proj)

        bs = len(encoder_hidden_states_query_proj) // 2
        num_refs = bs - 1

        if self.contextual_replace and self.operator == "concat":
            k_main_vision = key[bs:bs + 1, :, :n_i, :]
            k_main_text = encoder_hidden_states_key_proj[bs:bs + 1]
            v_main_vision = value[bs:bs + 1, :, :n_i, :]
            v_main_text = encoder_hidden_states_value_proj[bs:bs + 1]

            main_query_full = torch.cat(
                [query[bs:bs + 1], encoder_hidden_states_query_proj[bs:bs + 1]],
                dim=2,
            )

            # --- VTS: compute importance per ref ---
            # Dùng main query (main image + prompt_a) làm Q để đo importance.
            

            # --- VTS: select top-k tokens per ref (theo main query) ---
            k_eff = n_i
            ref_k_list = []
            ref_v_list = []
            for ref_idx in range(num_refs):
                k_ir_full = key[bs + ref_idx + 1:bs + ref_idx + 2, :, :n_i, :]
                v_ir_full = value[bs + ref_idx + 1:bs + ref_idx + 2, :, :n_i, :]

                if self.p >= 1.0:
                    # bypass hoàn toàn, không tính importance, không sort
                    ref_k_list.append(k_ir_full)
                    ref_v_list.append(v_ir_full)
                else:
                    scale       = 1.0 / math.sqrt(main_query_full.size(-1))
                    attn_scores = torch.matmul(main_query_full, k_ir_full.transpose(-2, -1)) * scale
                    importance  = torch.mean(attn_scores, dim=[1, 2])
                    del attn_scores  # giải phóng ngay

                    k_eff        = self.get_k_eff_from_percentile([importance], n_i)
                    k_sel, v_sel = select_top_k_visual_tokens(
                        main_query_full, k_ir_full, v_ir_full, k=k_eff
                    )
                    ref_k_list.append(k_sel)
                    ref_v_list.append(v_sel)

            # --- Build main_key, main_value; WTA or SDPA ---
            main_key = torch.cat([k_main_vision, k_main_text] + ref_k_list, dim=2)
            main_value = torch.cat([v_main_vision, v_main_text] + ref_v_list, dim=2)

            

            # WTA condition — dùng wta_control_signal["control_layers"] riêng
            wta_on = self.wta_control_signal.get("on", False)
            wta_layers = self.wta_control_signal.get("control_layers", None)  # None = áp dụng tất cả layers
            wta_layer_ok = (wta_layers is None) or (self.layer in wta_layers)

            if wta_on and wta_layer_ok:
                wta_param = self.wta_control_signal.get("hyper_parameter", {})
                main_ref_idx = self.wta_control_signal.get("main_ref_idx", None)
                wta_ref_idxs = None
                if main_ref_idx is not None:
                    wta_ref_idxs = [i for i in range(num_refs) if i != main_ref_idx]
                main_hidden_states = WTA_scaled_dot_product_attention_visual_improved(
                    main_query_full, main_key, main_value,
                    dropout_p=0.0, is_causal=False,
                    wta_parameter=wta_param,
                    num_refs=num_refs,
                    n_i=k_eff,
                    n_i_main=n_i,
                    n_p=n_p,
                    wta_ref_idxs=wta_ref_idxs,
                )
            else:
                main_hidden_states = F.scaled_dot_product_attention(
                    main_query_full, main_key, main_value, dropout_p=0.0, is_causal=False
                )
            # --- RCM: ref_control_signal reweight ref2self, overwrite ref hidden ---
            ref_control_list = []
            if self.ref_control_signal.get("on", False):
                compute_attn_weight, process_attn_map_otsu, _, refer_scaled_dot_product_attention = _import_from_attn_processor()
                ref_control_hyper = self.ref_control_signal.get("hyper_parameter", {})
                exclude_ref_idxs = set(self.ref_control_signal.get("exclude_ref_idxs", []))

                if "control_layers" not in self.ref_control_signal or self.layer in self.ref_control_signal["control_layers"]:
                    for ref_ref_idx in self.ref_control_signal.get("ref_idxs", []):
                        if ref_ref_idx in exclude_ref_idxs:
                            continue
                        ref_query = torch.cat([
                            query[bs + ref_ref_idx + 1:bs + ref_ref_idx + 2],
                            encoder_hidden_states_query_proj[bs + ref_ref_idx + 1:bs + ref_ref_idx + 2],
                        ], dim=2)
                        ref_key = torch.cat([
                            key[bs + ref_ref_idx + 1:bs + ref_ref_idx + 2],
                            encoder_hidden_states_key_proj[bs + ref_ref_idx + 1:bs + ref_ref_idx + 2],
                        ], dim=2)
                        ref_value = torch.cat([
                            value[bs + ref_ref_idx + 1:bs + ref_ref_idx + 2],
                            encoder_hidden_states_value_proj[bs + ref_ref_idx + 1:bs + ref_ref_idx + 2],
                        ], dim=2)

                        attn_map = compute_attn_weight(ref_query, ref_key)[:, :, :n_i, n_i:]
                        mean_attn_map = torch.mean(attn_map, dim=[1, 3])[0]

                        base_attn_weight = ref_control_hyper.get("base_attn_weight", 0)
                        mask_attn_reweight = ref_control_hyper.get("mask_attn_reweight", 1)
                        process_func = ref_control_hyper.get("process_func", process_attn_map_otsu)

                        r2s_attn_weight = process_func(mean_attn_map * mask_attn_reweight + base_attn_weight)
                        ref_hidden = refer_scaled_dot_product_attention(
                            ref_query, ref_key, ref_value,
                            attn_reweight=[r2s_attn_weight, 1],
                        )
                        ref_control_list.append((ref_ref_idx, ref_hidden))

        query = torch.cat([query, encoder_hidden_states_query_proj], dim=2)
        key = torch.cat([key, encoder_hidden_states_key_proj], dim=2)
        value = torch.cat([value, encoder_hidden_states_value_proj], dim=2)

        hidden_states = F.scaled_dot_product_attention(
            query, key, value, dropout_p=0.0, is_causal=False
        )

        if self.contextual_replace and self.operator == "concat":
            hidden_states[bs:bs + 1] = main_hidden_states
            if self.ref_control_signal.get("on", False) and ref_control_list:
                if "control_layers" not in self.ref_control_signal or self.layer in self.ref_control_signal["control_layers"]:
                    for ref_idx, ref_hidden in ref_control_list:
                        hidden_states[bs + ref_idx + 1:bs + ref_idx + 2] = ref_hidden

        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)

        if encoder_hidden_states is not None:
            hidden_states, encoder_hidden_states = (
                hidden_states[:, : residual.shape[1]],
                hidden_states[:, residual.shape[1]:],
            )
            if not attn.context_pre_only:
                encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if encoder_hidden_states is not None:
            return hidden_states, encoder_hidden_states
        return hidden_states
