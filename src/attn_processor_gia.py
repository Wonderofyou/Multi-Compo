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


def gia_scaled_dot_product_attention(
    query, key, value, attn_mask=None, dropout_p=0.0,
    is_causal=False, scale=None, enable_gqa=False,
    num_refs=1, n_i=None, n_i_main=4096, n_p=333,
    ) -> torch.Tensor:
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
    for ref_idx in range(num_refs):

        q_start = n_i_main + n_p + ref_idx * (n_i + n_p)
        q_end = min(q_start + (n_i + n_p), L)

        k_start = n_i_main + n_p + ref_idx * (n_i + n_p)
        k_end = min(k_start + (n_i + n_p), S)

        if q_start < L:

            # mask toàn bộ key cho query của ref
            attn_bias[q_start:q_end, :] = float("-inf")

            # chỉ mở key block của chính nó
            attn_bias[q_start:q_end, k_start:k_end] = 0.0



    attn_weight = (query @ key.transpose(-2, -1)) * scale_factor + attn_bias
    attn_weight = torch.softmax(attn_weight, dim=-1)
    return attn_weight @ value


def wta_scaled_dot_product_attention(
    query, key, value, attn_mask=None, dropout_p=0.0,
    is_causal=False, scale=None, enable_gqa=False,
    num_refs=1, n_i=None, n_i_main=4096, n_p=333,
    wta_parameter=None, wta_ref_idxs=None,
    ) -> torch.Tensor:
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

class TI2I_JointAttnProcessor2_0_gia:

    def __init__(
        self,
        layer=-1,
        contextual_replace=True,
        operator="concat",
        # p=0.25,
        # k_min=256,
        # k_max=2048,
        weights = None,
        control_layer=None,
        ref_control_signal=None,
        wta_control_signal=None,
        control_prompt_weight=None,
    ):
        # note: the visual‑percentile processor defines these same fields; mirror
        # that behaviour so that code which sets `contextual_replace=True` when
        # instantiating the pipeline doesn't raise an AttributeError later.
        self.step = -1
        self.layer = layer
        self.contextual_replace = contextual_replace
        self.operator = operator
        # self.p = p
        # self.k_min = k_min
        # self.k_max = k_max
        self.debug_dict = {}
        self.control_layer = control_layer if control_layer is not None else []
        self.ref_control_signal = ref_control_signal if ref_control_signal is not None else {}
        self.wta_control_signal = wta_control_signal or {"on": False}
        self.control_prompt_weight = control_prompt_weight or {"on": False}
        self.weights = weights or [1.0] 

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

        query = attn.to_q(hidden_states) # Q_main_vision, Q_ref_vision_1, Q_ref_vision_2, ...
        key = attn.to_k(hidden_states)   # K_main_vision, K_ref_vision_1, K_ref_vision_2, ...
        value = attn.to_v(hidden_states) # V_main_vision, V_ref_vision_1, V_ref_vision_2, ...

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

        if self.contextual_replace and self.operator == "concat" and self.layer in self.control_layer:
            q_main_vision = query[bs:bs + 1] # Q_main_vision
            q_main_text = encoder_hidden_states_query_proj[bs:bs + 1] # Q_main_text
            k_main_vision = key[bs:bs + 1, :, :n_i, :] # K_main_vision
            k_main_text = encoder_hidden_states_key_proj[bs:bs + 1] # K_main_text
            v_main_vision = value[bs:bs + 1, :, :n_i, :] # V_main_vision
            v_main_text = encoder_hidden_states_value_proj[bs:bs + 1] # V_main_text

            ref_k_list = []
            ref_v_list = []
            for ref_idx in range(num_refs):
                k_ir_full = key[bs + ref_idx + 1:bs + ref_idx + 2, :, :n_i, :] # K_ref_vision_i
                v_ir_full = value[bs + ref_idx + 1:bs + ref_idx + 2, :, :n_i, :] # V_ref_vision_i

                encoder_k_ir_full = encoder_hidden_states_key_proj[bs + ref_idx + 1:bs + ref_idx + 2] # K_ref_text_i
                encoder_v_ir_full = encoder_hidden_states_value_proj[bs + ref_idx + 1:bs + ref_idx + 2] # V_ref_text_i

                ref_k_list.append(k_ir_full)
                #ref_k_list.append(encoder_k_ir_full)
                ref_v_list.append(v_ir_full)
                #ref_v_list.append(encoder_v_ir_full)

            # --- Build main_key, main_value; WTA or SDPA ---
            main_query_full = torch.cat(
                [query[bs:bs + 1], encoder_hidden_states_query_proj[bs:bs + 1]],
                dim=2,
            )
            main_key = torch.cat([k_main_vision, k_main_text] + ref_k_list, dim=2) # K_main_full = [K_main_vision, K_main_text, K_ref_1_vision, K_ref_1_text, K_ref_2_vision, K_ref_2_text, ...]
            main_value = torch.cat([v_main_vision, v_main_text] + ref_v_list, dim=2) # V_main_full = [V_main_vision, V_main_text, V_ref_1_vision, V_ref_1_text, V_ref_2_vision, V_ref_2_text, ...]

            wta_on       = self.wta_control_signal.get("on", False)
            wta_layers   = self.wta_control_signal.get("control_layers", None)
            wta_layer_ok = (wta_layers is None) or (self.layer in wta_layers)

            if wta_on and wta_layer_ok:
                wta_param    = self.wta_control_signal.get("hyper_parameter", {})
                main_ref_idx = self.wta_control_signal.get("main_ref_idx", None)
                wta_ref_idxs = None
                if main_ref_idx is not None:
                    wta_ref_idxs = [i for i in range(num_refs) if i != main_ref_idx]
                main_hidden_states = wta_scaled_dot_product_attention(
                    main_query_full, main_key, main_value,
                    dropout_p=0.0, is_causal=False,
                    wta_parameter=wta_param,
                    num_refs=num_refs,
                    n_i=n_i,          
                    n_i_main=n_i,
                    n_p=n_p,
                    wta_ref_idxs=wta_ref_idxs,
                )
                # main_hidden_states = main_hidden_states + 0.25 * F.scaled_dot_product_attention(
                #     main_query_full, main_key, main_value,
                #     dropout_p=0.0, is_causal=False,
                # )
            else:
                if self.control_prompt_weight.get("on", False) and self.layer in self.control_prompt_weight.get("control_layers", []):
                    prompt_weight = self.control_prompt_weight.get("scaling_prompt_weight", 1.0)
                    main_key[:, :, n_i:n_i + n_p, :] *= prompt_weight
                    main_value[:, :, n_i:n_i + n_p, :] *= prompt_weight

                if self.weights is not None:
                    for ref_idx in range(num_refs):
                        w = self.weights[ref_idx] if ref_idx < len(self.weights) else 1.0
                        main_key[:, :, n_i + n_p + ref_idx * n_i:n_i + n_p + (ref_idx + 1) * n_i, :] *= w
                main_hidden_states = F.scaled_dot_product_attention(
                    main_query_full, main_key, main_value,
                    dropout_p=0.0, is_causal=False
                )

            ref_list = []
            rcm_layer_ok = "control_layers" not in self.ref_control_signal \
                        or self.layer in self.ref_control_signal["control_layers"]

            for ref_idx in range(num_refs):
                ref_query = torch.cat([
                    query[bs + ref_idx + 1:bs + ref_idx + 2],
                    encoder_hidden_states_query_proj[bs + ref_idx + 1:bs + ref_idx + 2],
                ], dim=2)
                ref_key = torch.cat([
                    key[bs + ref_idx + 1:bs + ref_idx + 2],
                    encoder_hidden_states_key_proj[bs + ref_idx + 1:bs + ref_idx + 2],
                ], dim=2)
                ref_value = torch.cat([
                    value[bs + ref_idx + 1:bs + ref_idx + 2],
                    encoder_hidden_states_value_proj[bs + ref_idx + 1:bs + ref_idx + 2],
                ], dim=2)

                if self.ref_control_signal.get("on", False) and rcm_layer_ok:
                    compute_attn_weight, process_attn_map_otsu, _, refer_scaled_dot_product_attention = _import_from_attn_processor()
                    ref_control_hyper  = self.ref_control_signal.get("hyper_parameter", {})
                    base_attn_weight   = ref_control_hyper.get("base_attn_weight", 0)
                    mask_attn_reweight = ref_control_hyper.get("mask_attn_reweight", 1)
                    process_func       = ref_control_hyper.get("process_func", process_attn_map_otsu)

                    attn_map      = compute_attn_weight(ref_query, ref_key)[:, :, :n_i, n_i:]
                    mean_attn_map = torch.mean(attn_map, dim=[1, 3])[0]
                    r2s_attn_weight = process_func(mean_attn_map * mask_attn_reweight + base_attn_weight)

                    ref_hidden_states = refer_scaled_dot_product_attention(
                        ref_query, ref_key, ref_value,
                        attn_reweight=[r2s_attn_weight, 1],
                    )
                else:
                    ref_hidden_states = F.scaled_dot_product_attention(
                        ref_query, ref_key, ref_value,
                        dropout_p=0.0, is_causal=False
                    )

                ref_list.append(ref_hidden_states)

        query = torch.cat([query, encoder_hidden_states_query_proj], dim=2)
        key = torch.cat([key, encoder_hidden_states_key_proj], dim=2)
        value = torch.cat([value, encoder_hidden_states_value_proj], dim=2)

        hidden_states = F.scaled_dot_product_attention(
            query, key, value, dropout_p=0.0, is_causal=False
        )

        if self.contextual_replace and self.operator == "concat" and self.layer in self.control_layer:
            hidden_states[bs:bs + 1] = main_hidden_states
            for ref_idx in range(num_refs):
                hidden_states[bs + ref_idx + 1:bs + ref_idx + 2] = ref_list[ref_idx]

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

