"""
GIA (Group Isolation Attention) + Quad CTS.
Query from group i only attends ref i (+ main). WTA is off (redundant with GIA).
Uses same pipeline as TF-TI2I_quad_cts; does not modify any file in src/.
"""
import os
import sys
import torch
import torch.nn.functional as F

# run from TF-TI2I root; gia is inside TF-TI2I
if __name__ != "__main__":
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _root not in sys.path:
        sys.path.insert(0, _root)

from src.attn_processor import (
    TI2I_JointAttnProcessor2_0_multi,
    compute_attn_weight,
    process_attn_map_otsu,
    process_attn_map_otsu_debug,
    refer_scaled_dot_product_attention,
    WTA_scaled_dot_product_attention,
    WTA_scaled_dot_product_attention_debug,
)
from gia.gia_utils import spatial_group_ids_64x64, build_gia_mask_main_image


class TI2I_JointAttnProcessor2_0_multi_GIA(TI2I_JointAttnProcessor2_0_multi):
    """
    Same as TI2I_JointAttnProcessor2_0_multi but with GIA: main image query positions
    only attend to main + their group's ref. WTA is forced off.
    """

    def __init__(self, layer=-1, contextual_replace=True, replace_start=0, replace_end=-1, operator="concat",
                 wta_control_signal=None,
                 ref_control_signal=None,
                 gia_signal=None):
        wta_control_signal = wta_control_signal or {}
        wta_control_signal = dict(wta_control_signal)
        wta_control_signal["on"] = False  # GIA makes WTA redundant
        ref_control_signal = ref_control_signal or {"on": False, "ref_idxs": [], "control_tyoe": "main_context"}
        super().__init__(
            layer=layer,
            contextual_replace=contextual_replace,
            replace_start=replace_start,
            replace_end=replace_end,
            operator=operator,
            wta_control_signal=wta_control_signal,
            ref_control_signal=ref_control_signal,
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

        if encoder_hidden_states is not None:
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

            if self.contextual_replace:
                bs = len(encoder_hidden_states_query_proj) // 2

                if self.operator == "mean":
                    encoder_hidden_states_query_proj[bs, :, self.replace_start:self.replace_end, :] = torch.mean(
                        encoder_hidden_states_query_proj[bs + 1 : bs * 2, :, self.replace_start:self.replace_end, :], dim=0
                    )
                    encoder_hidden_states_key_proj[bs, :, self.replace_start:self.replace_end, :] = torch.mean(
                        encoder_hidden_states_key_proj[bs + 1 : bs * 2, :, self.replace_start:self.replace_end, :], dim=0
                    )
                    encoder_hidden_states_value_proj[bs, :, self.replace_start:self.replace_end, :] = torch.mean(
                        encoder_hidden_states_value_proj[bs + 1 : bs * 2, :, self.replace_start:self.replace_end, :], dim=0
                    )
                elif self.operator == "head_wise":
                    qs, ks, vs = [], [], []
                    for i in range(bs):
                        q_split = torch.chunk(encoder_hidden_states_query_proj[bs + i], bs, dim=0)
                        k_split = torch.chunk(encoder_hidden_states_key_proj[bs + i], bs, dim=0)
                        v_split = torch.chunk(encoder_hidden_states_value_proj[bs + i], bs, dim=0)
                        qs.append(q_split[i])
                        ks.append(k_split[i])
                        vs.append(v_split[i])
                    encoder_hidden_states_query_proj[bs] = torch.cat(qs, dim=0)
                    encoder_hidden_states_key_proj[bs] = torch.cat(ks, dim=0)
                    encoder_hidden_states_value_proj[bs] = torch.cat(vs, dim=0)
                elif self.operator == "concat":
                    main_encoder_hidden_states_key_proj = torch.cat(
                        list(encoder_hidden_states_key_proj)[bs : bs * 2], dim=1
                    ).unsqueeze(0)
                    main_encoder_hidden_states_value_proj = torch.cat(
                        list(encoder_hidden_states_value_proj)[bs : bs * 2], dim=1
                    ).unsqueeze(0)
                    main_query = torch.cat([query[bs : bs + 1], encoder_hidden_states_query_proj[bs : bs + 1]], dim=2)
                    main_key = torch.cat([key[bs : bs + 1], main_encoder_hidden_states_key_proj], dim=2)
                    main_value = torch.cat([value[bs : bs + 1], main_encoder_hidden_states_value_proj], dim=2)

                    # GIA branch: mask so each of 4096 query positions only attends main + its group's ref
                    if self.gia_signal.get("on"):
                        num_refs = self.gia_signal.get("num_refs", bs - 1)
                        enc_key_list = list(encoder_hidden_states_key_proj)[bs : bs * 2]
                        # layout (heads, seq_len, head_dim) per element -> seq_len is shape[1]
                        encoder_segment_lengths = [enc_key_list[r].shape[1] for r in range(bs)]
                        group_ids = spatial_group_ids_64x64(num_refs, main_query.device, main_query.dtype)
                        same_region_refs = self.gia_signal.get("same_region_refs") or []
                        gia_bias_4096 = build_gia_mask_main_image(
                            group_ids, num_refs, encoder_segment_lengths, 4096, main_query.device, main_query.dtype,
                            same_region_refs=same_region_refs,
                        )
                        Lq = main_query.size(2)
                        if Lq > 4096:
                            extra = torch.zeros(
                                Lq - 4096, gia_bias_4096.size(1),
                                dtype=gia_bias_4096.dtype, device=gia_bias_4096.device,
                            )
                            gia_bias = torch.cat([gia_bias_4096, extra], dim=0)
                        else:
                            gia_bias = gia_bias_4096[:Lq].contiguous()
                        gia_bias = gia_bias.unsqueeze(0).unsqueeze(0)
                        main_hidden_states = F.scaled_dot_product_attention(
                            main_query, main_key, main_value, attn_mask=gia_bias, dropout_p=0.0, is_causal=False
                        )
                    elif not self.wta_control_signal["on"]:
                        main_hidden_states = F.scaled_dot_product_attention(
                            main_query, main_key, main_value, dropout_p=0.0, is_causal=False
                        )
                    else:
                        self.wta_parameter = self.wta_control_signal["hyper_parameter"]
                        main_hidden_states = WTA_scaled_dot_product_attention(
                            main_query, main_key, main_value, dropout_p=0.0, is_causal=False, wta_parameter=self.wta_parameter
                        )
                        if self.wta_control_signal.get("debug"):
                            if "wta_control" not in self.debug_dict:
                                self.debug_dict["wta_control"] = {}
                            debug_key = f"{self.step}_{self.layer}"
                            weight, score = WTA_scaled_dot_product_attention_debug(
                                main_query, main_key, main_value, dropout_p=0.0, is_causal=False, wta_parameter=self.wta_parameter
                            )
                            self.debug_dict["wta_control"][debug_key] = weight.cpu()
                            self.debug_dict["wta_control"][debug_key + "_score"] = score.cpu()

                    if self.ref_control_signal["on"]:
                        if "control_layers" in self.ref_control_signal and self.layer not in self.ref_control_signal["control_layers"]:
                            pass
                        else:
                            ref_control_idxs = self.ref_control_signal["ref_idxs"]
                            ref_control_hyper_parameter = self.ref_control_signal.get("hyper_parameter", {})
                            ref_control_hidden_states = []
                            for instance_idx, ref_ref_idx in enumerate(ref_control_idxs):
                                ref_query = torch.cat([
                                    query[bs + ref_ref_idx + 1 : bs + ref_ref_idx + 2],
                                    encoder_hidden_states_query_proj[bs + ref_ref_idx + 1 : bs + ref_ref_idx + 2],
                                ], dim=2)
                                ref_key = torch.cat([
                                    key[bs + ref_ref_idx + 1 : bs + ref_ref_idx + 2],
                                    encoder_hidden_states_key_proj[bs + ref_ref_idx + 1 : bs + ref_ref_idx + 2],
                                ], dim=2)
                                ref_value = torch.cat([
                                    value[bs + ref_ref_idx + 1 : bs + ref_ref_idx + 2],
                                    encoder_hidden_states_value_proj[bs + ref_ref_idx + 1 : bs + ref_ref_idx + 2],
                                ], dim=2)
                                attn_map = compute_attn_weight(ref_query, ref_key)[:, :, :4096, 4096:]
                                mean_attn_map = torch.mean(attn_map, dim=[1, 3])[0]
                                base_attn_weight = ref_control_hyper_parameter.get("base_attn_weight", 0)
                                mask_attn_reweight = ref_control_hyper_parameter.get("mask_attn_reweight", 1)
                                process_func = ref_control_hyper_parameter.get("process_func", process_attn_map_otsu)
                                r2s_attn_weight = process_func(mean_attn_map * mask_attn_reweight + base_attn_weight)
                                ref_hidden_states = refer_scaled_dot_product_attention(
                                    ref_query, ref_key, ref_value, attn_reweight=[r2s_attn_weight, 1]
                                )
                                ref_control_hidden_states.append(ref_hidden_states)

                            if self.ref_control_signal.get("debug"):
                                if "ref_control" not in self.debug_dict:
                                    self.debug_dict["ref_control"] = {}
                                if self.ref_control_signal.get("control_type") == "main_context":
                                    for ref_idx in ref_control_idxs:
                                        attn_map = compute_attn_weight(
                                            query[bs + ref_idx + 1 : bs + ref_idx + 2],
                                            torch.cat([key[bs + ref_idx + 1 : bs + ref_idx + 2], encoder_hidden_states_key_proj[bs : bs + 1]], dim=2),
                                        )[:, :, :4096, 4096:]
                                        s2c_attn_weight = torch.mean(attn_map, dim=[1, 3])[0]
                                        debug_key = f"{self.step}_{self.layer}_{ref_idx}"
                                        self.debug_dict["ref_control"][debug_key] = s2c_attn_weight.cpu()
                                        raw_map, bin_map = process_attn_map_otsu_debug(s2c_attn_weight)
                                        self.debug_dict["ref_control"]["raw_" + debug_key] = raw_map.cpu()
                                        self.debug_dict["ref_control"]["bin_" + debug_key] = bin_map.cpu()
                                else:
                                    for ref_idx in ref_control_idxs:
                                        attn_map = compute_attn_weight(
                                            query[bs + ref_idx + 1 : bs + ref_idx + 2],
                                            torch.cat([key[bs + ref_idx + 1 : bs + ref_idx + 2], encoder_hidden_states_key_proj[bs + ref_idx + 1 : bs + ref_idx + 2]], dim=2),
                                        )[:, :, :4096, 4096:]
                                        s2c_attn_weight = torch.mean(attn_map, dim=[1, 3])[0]
                                        debug_key = f"{self.step}_{self.layer}_{ref_idx}"
                                        self.debug_dict["ref_control"][debug_key] = s2c_attn_weight.cpu()
                                        raw_map, bin_map = process_attn_map_otsu_debug(s2c_attn_weight)
                                        self.debug_dict["ref_control"]["raw_" + debug_key] = raw_map.cpu()
                                        self.debug_dict["ref_control"]["bin_" + debug_key] = bin_map.cpu()

            query = torch.cat([query, encoder_hidden_states_query_proj], dim=2)
            key = torch.cat([key, encoder_hidden_states_key_proj], dim=2)
            value = torch.cat([value, encoder_hidden_states_value_proj], dim=2)

        hidden_states = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)
        if encoder_hidden_states is not None and self.contextual_replace and self.operator == "concat":
            hidden_states[bs : bs + 1] = main_hidden_states
            if self.ref_control_signal["on"]:
                if "control_layers" not in self.ref_control_signal or self.layer in self.ref_control_signal["control_layers"]:
                    ref_idxs = self.ref_control_signal["ref_idxs"]
                    for instance_idx, ref_idx in enumerate(ref_idxs):
                        hidden_states[bs + ref_idx + 1 : bs + ref_idx + 2] = ref_control_hidden_states[instance_idx]

        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)

        if encoder_hidden_states is not None:
            hidden_states, encoder_hidden_states = (
                hidden_states[:, : residual.shape[1]],
                hidden_states[:, residual.shape[1] :],
            )
            if not attn.context_pre_only:
                encoder_hidden_states = attn.to_add_out(encoder_hidden_states)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        if encoder_hidden_states is not None:
            return hidden_states, encoder_hidden_states
        return hidden_states
