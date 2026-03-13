"""
GIA + VTS Percentile. Same as visual_percentile but main branch uses GIA mask (WTA off).
"""
import os
import sys
import math
import torch
import torch.nn.functional as F

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

from src.attn_processor_visual_percentile import (
    TI2I_JointAttnProcessor2_0_visual_percentile,
    select_top_k_visual_tokens,
    percentile_token_count_from_importance,
    WTA_scaled_dot_product_attention_visual_improved,
    _import_from_attn_processor,
)
from gia.gia_utils import spatial_group_ids_64x64, build_gia_mask_main_image


class TI2I_JointAttnProcessor2_0_visual_percentile_GIA(TI2I_JointAttnProcessor2_0_visual_percentile):
    """VTS Percentile + GIA. Main branch: query group i only attends ref i (+ main). WTA off."""

    def __init__(self, layer=-1, contextual_replace=True, replace_start=0, replace_end=-1, operator="concat",
                 wta_control_signal=None, ref_control_signal=None, p=0.25, k_min=256, k_max=2048, gia_signal=None):
        wta_control_signal = wta_control_signal or {}
        wta_control_signal = dict(wta_control_signal)
        wta_control_signal["on"] = False
        super().__init__(
            layer=layer,
            contextual_replace=contextual_replace,
            replace_start=replace_start,
            replace_end=replace_end,
            operator=operator,
            wta_control_signal=wta_control_signal,
            ref_control_signal=ref_control_signal or {},
            p=p,
            k_min=k_min,
            k_max=k_max,
        )
        self.gia_signal = gia_signal or {"on": False, "num_refs": 0}

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, *args, **kwargs):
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
            importance_list = []
            scale = 1.0 / math.sqrt(main_query_full.size(-1))
            for ref_idx in range(num_refs):
                k_ir_full = key[bs + ref_idx + 1:bs + ref_idx + 2, :, :n_i, :]
                attn_scores = torch.matmul(main_query_full, k_ir_full.transpose(-2, -1)) * scale
                importance_list.append(torch.mean(attn_scores, dim=[1, 2]))
            k_eff = self.get_k_eff_from_percentile(importance_list, n_i)
            ref_k_list = []
            ref_v_list = []
            for ref_idx in range(num_refs):
                k_ir_full = key[bs + ref_idx + 1:bs + ref_idx + 2, :, :n_i, :]
                v_ir_full = value[bs + ref_idx + 1:bs + ref_idx + 2, :, :n_i, :]
                k_sel, v_sel = select_top_k_visual_tokens(main_query_full, k_ir_full, v_ir_full, k=k_eff)
                ref_k_list.append(k_sel)
                ref_v_list.append(v_sel)
            main_key = torch.cat([k_main_vision, k_main_text] + ref_k_list, dim=2)
            main_value = torch.cat([v_main_vision, v_main_text] + ref_v_list, dim=2)

            if self.gia_signal.get("on"):
                encoder_segment_lengths = [n_p] + [k_eff] * num_refs
                group_ids = spatial_group_ids_64x64(num_refs, main_query_full.device, main_query_full.dtype)
                same_region_refs = self.gia_signal.get("same_region_refs") or []
                gia_bias_4096 = build_gia_mask_main_image(
                    group_ids, num_refs, encoder_segment_lengths, n_main=n_i,
                    device=main_query_full.device, dtype=main_query_full.dtype,
                    same_region_refs=same_region_refs,
                )
                Lq = main_query_full.size(2)
                if Lq > n_i:
                    extra = torch.zeros(Lq - n_i, gia_bias_4096.size(1), dtype=gia_bias_4096.dtype, device=gia_bias_4096.device)
                    gia_bias = torch.cat([gia_bias_4096, extra], dim=0)
                else:
                    gia_bias = gia_bias_4096[:Lq].contiguous()
                gia_bias = gia_bias.unsqueeze(0).unsqueeze(0)
                main_hidden_states = F.scaled_dot_product_attention(
                    main_query_full, main_key, main_value, attn_mask=gia_bias, dropout_p=0.0, is_causal=False
                )
            elif not self.wta_control_signal.get("on", False):
                main_hidden_states = F.scaled_dot_product_attention(
                    main_query_full, main_key, main_value, dropout_p=0.0, is_causal=False
                )
            else:
                wta_param = self.wta_control_signal.get("hyper_parameter", {})
                main_hidden_states = WTA_scaled_dot_product_attention_visual_improved(
                    main_query_full, main_key, main_value,
                    dropout_p=0.0, is_causal=False, wta_parameter=wta_param,
                    num_refs=num_refs, n_i=k_eff, n_i_main=n_i, n_p=n_p,
                )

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
                            ref_query, ref_key, ref_value, attn_reweight=[r2s_attn_weight, 1],
                        )
                        ref_control_list.append((ref_ref_idx, ref_hidden))

        query = torch.cat([query, encoder_hidden_states_query_proj], dim=2)
        key = torch.cat([key, encoder_hidden_states_key_proj], dim=2)
        value = torch.cat([value, encoder_hidden_states_value_proj], dim=2)
        hidden_states = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)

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
