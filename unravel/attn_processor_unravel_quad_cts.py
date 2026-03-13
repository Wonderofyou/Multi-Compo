"""
Unravel Hướng 1 – Quad CTS: inject ref K/V chỉ khi layer thuộc block set của ref role.
Không sửa file gốc; import từ src.attn_processor và thêm lọc theo block.
"""
import torch
import torch.nn.functional as F
import copy

from unravel.block_config import should_inject_ref
from src.attn_processor import (
    WTA_scaled_dot_product_attention,
    WTA_scaled_dot_product_attention_debug,
    compute_attn_weight,
    process_attn_map_otsu,
    process_attn_map_otsu_debug,
    refer_scaled_dot_product_attention,
)


class TI2I_JointAttnProcessor2_0_multi_unravel:
    """CTS + Unravel block filter: ref encoder K/V chỉ inject khi layer in block_sets[ref_roles[ref_idx]]."""

    def __init__(
        self,
        layer=-1,
        contextual_replace=True,
        replace_start=0,
        replace_end=-1,
        operator="concat",
        wta_control_signal=None,
        ref_control_signal=None,
        ref_roles=None,
        block_sets=None,
        skip_block_filter_ref_idxs=None,
    ):
        from unravel.block_config import BLOCK_SETS_SD35, default_ref_roles
        self.step = -1
        self.layer = layer
        self.wta_control_signal = wta_control_signal or {}
        self.ref_control_signal = ref_control_signal or {
            "on": False,
            "ref_idxs": [],
            "control_tyoe": "main_context",
        }
        self.contextual_replace = contextual_replace
        self.replace_start = replace_start
        self.replace_end = replace_end
        self.operator = operator
        self.debug_dict = {}
        self._block_sets = block_sets if block_sets is not None else BLOCK_SETS_SD35
        self._ref_roles = ref_roles  # set per-layer in __call__ from num_refs if None
        self._skip_block_filter_ref_idxs = set(skip_block_filter_ref_idxs or [])

    def _should_inject_ref(self, ref_idx: int, num_refs: int) -> bool:
        if ref_idx in self._skip_block_filter_ref_idxs:
            return True
        roles = self._ref_roles
        if roles is None or len(roles) != num_refs:
            from unravel.block_config import default_ref_roles
            roles = default_ref_roles(num_refs)
        return should_inject_ref(roles[ref_idx], self.layer, self._block_sets)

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
                num_refs = bs - 1

                if self.operator == "mean":
                    encoder_hidden_states_query_proj[bs, :, self.replace_start:self.replace_end, :] = torch.mean(encoder_hidden_states_query_proj[bs+1:bs*2, :, self.replace_start:self.replace_end, :], dim=0)
                    encoder_hidden_states_key_proj[bs, :, self.replace_start:self.replace_end, :] = torch.mean(encoder_hidden_states_key_proj[bs+1:bs*2, :, self.replace_start:self.replace_end, :], dim=0)
                    encoder_hidden_states_value_proj[bs, :, self.replace_start:self.replace_end, :] = torch.mean(encoder_hidden_states_value_proj[bs+1:bs*2, :, self.replace_start:self.replace_end, :], dim=0)
                elif self.operator == "head_wise":
                    qs, ks, vs = [], [], []
                    for i in range(bs):
                        q_split = torch.chunk(encoder_hidden_states_query_proj[bs+i], bs, dim=0)
                        k_split = torch.chunk(encoder_hidden_states_key_proj[bs+i], bs, dim=0)
                        v_split = torch.chunk(encoder_hidden_states_value_proj[bs+i], bs, dim=0)
                        qs.append(q_split[i])
                        ks.append(k_split[i])
                        vs.append(v_split[i])
                    encoder_hidden_states_query_proj[bs] = torch.cat(qs, dim=0)
                    encoder_hidden_states_key_proj[bs] = torch.cat(ks, dim=0)
                    encoder_hidden_states_value_proj[bs] = torch.cat(vs, dim=0)
                elif self.operator == "concat":
                    # Unravel: chỉ đưa ref vào main branch khi layer in block_sets[ref_role]
                    active_ref_idxs = [i for i in range(num_refs) if self._should_inject_ref(i, num_refs)]
                    key_list = [encoder_hidden_states_key_proj[bs]] + [encoder_hidden_states_key_proj[bs + 1 + i] for i in active_ref_idxs]
                    value_list = [encoder_hidden_states_value_proj[bs]] + [encoder_hidden_states_value_proj[bs + 1 + i] for i in active_ref_idxs]
                    main_encoder_hidden_states_key_proj = torch.cat(key_list, dim=1).unsqueeze(0)
                    main_encoder_hidden_states_value_proj = torch.cat(value_list, dim=1).unsqueeze(0)

                    main_query = torch.cat([query[bs:bs+1], encoder_hidden_states_query_proj[bs:bs+1]], dim=2)
                    main_key = torch.cat([key[bs:bs+1], main_encoder_hidden_states_key_proj], dim=2)
                    main_value = torch.cat([value[bs:bs+1], main_encoder_hidden_states_value_proj], dim=2)

                    # Khi không có ref nào được inject (active_ref_idxs rỗng), WTA không dùng được → dùng SDPA
                    if not self.wta_control_signal.get("on", False) or len(active_ref_idxs) == 0:
                        main_hidden_states = F.scaled_dot_product_attention(main_query, main_key, main_value, dropout_p=0.0, is_causal=False)
                    else:
                        hp = self.wta_control_signal.get("hyper_parameter", {})
                        wta_weight = hp.get("wta_weight", [1.0] * num_refs)
                        wta_shift = hp.get("wta_shift", [0.0] * num_refs)
                        wta_parameter = copy.deepcopy(hp)
                        wta_parameter["wta_weight"] = [wta_weight[i] for i in active_ref_idxs]
                        wta_parameter["wta_shift"] = [wta_shift[i] for i in active_ref_idxs]
                        main_ref_idx = self.wta_control_signal.get("main_ref_idx", None)
                        if main_ref_idx is not None:
                            wta_parameter["wta_ref_idxs"] = [i for i in range(len(active_ref_idxs)) if active_ref_idxs[i] != main_ref_idx]
                        main_hidden_states = WTA_scaled_dot_product_attention(
                            main_query, main_key, main_value, dropout_p=0.0, is_causal=False, wta_parameter=wta_parameter
                        )
                        if self.wta_control_signal.get("debug", False):
                            if "wta_control" not in self.debug_dict:
                                self.debug_dict["wta_control"] = {}
                            debug_key = f"{self.step}_{self.layer}"
                            weight, score = WTA_scaled_dot_product_attention_debug(
                                main_query, main_key, main_value, dropout_p=0.0, is_causal=False, wta_parameter=wta_parameter
                            )
                            self.debug_dict["wta_control"][debug_key] = weight.cpu()
                            self.debug_dict["wta_control"][debug_key + "_score"] = score.cpu()

                    if self.ref_control_signal.get("on", False):
                        if "control_layers" in self.ref_control_signal and self.layer not in self.ref_control_signal["control_layers"]:
                            pass
                        else:
                            ref_control_idxs = self.ref_control_signal["ref_idxs"]
                            ref_control_hyper_parameter = self.ref_control_signal.get("hyper_parameter", {})
                            ref_control_hidden_states = []
                            for ref_ref_idx in ref_control_idxs:
                                ref_query = torch.cat([
                                    query[bs+ref_ref_idx+1:bs+ref_ref_idx+2],
                                    encoder_hidden_states_query_proj[bs+ref_ref_idx+1:bs+ref_ref_idx+2],
                                ], dim=2)
                                ref_key = torch.cat([
                                    key[bs+ref_ref_idx+1:bs+ref_ref_idx+2],
                                    encoder_hidden_states_key_proj[bs+ref_ref_idx+1:bs+ref_ref_idx+2],
                                ], dim=2)
                                ref_value = torch.cat([
                                    value[bs+ref_ref_idx+1:bs+ref_ref_idx+2],
                                    encoder_hidden_states_value_proj[bs+ref_ref_idx+1:bs+ref_ref_idx+2],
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

                            if self.ref_control_signal.get("debug", False):
                                if "ref_control" not in self.debug_dict:
                                    self.debug_dict["ref_control"] = {}
                                if self.ref_control_signal.get("control_type") == "main_context":
                                    for ref_idx in ref_control_idxs:
                                        attn_map = compute_attn_weight(
                                            query[bs+ref_idx+1:bs+ref_idx+2],
                                            torch.cat([key[bs+ref_idx+1:bs+ref_idx+2], encoder_hidden_states_key_proj[bs:bs+1]], dim=2),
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
                                            query[bs+ref_idx+1:bs+ref_idx+2],
                                            torch.cat([key[bs+ref_idx+1:bs+ref_idx+2], encoder_hidden_states_key_proj[bs+ref_idx+1:bs+ref_idx+2]], dim=2),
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
        if self.contextual_replace and self.operator == "concat":
            hidden_states[bs:bs+1] = main_hidden_states
            if self.ref_control_signal.get("on", False):
                if "control_layers" not in self.ref_control_signal or self.layer in self.ref_control_signal["control_layers"]:
                    ref_idxs = self.ref_control_signal["ref_idxs"]
                    for instance_idx, ref_idx in enumerate(ref_idxs):
                        hidden_states[bs+ref_idx+1:bs+ref_idx+2] = ref_control_hidden_states[instance_idx]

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
