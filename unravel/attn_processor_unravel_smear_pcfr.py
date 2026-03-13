"""
Unravel Hướng 1 – VTS Percentile + SMEAR + PCFR: inject ref K/V chỉ khi layer thuộc block set của ref role.
"""
import torch
import torch.nn.functional as F
import math

from unravel.block_config import should_inject_ref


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


def select_top_k_by_importance(key_visual, value_visual, importance, k=1024):
    k = min(k, key_visual.size(2))
    _, top_indices = torch.topk(importance, k=k, dim=-1)
    bs, num_heads, n_visual, head_dim = key_visual.shape
    top_indices_expanded = top_indices.unsqueeze(1).unsqueeze(-1).expand(bs, num_heads, k, head_dim)
    selected_keys = torch.gather(key_visual, 2, top_indices_expanded)
    selected_values = torch.gather(value_visual, 2, top_indices_expanded)
    return selected_keys, selected_values


class TI2I_JointAttnProcessor2_0_visual_percentile_smear_pcfr_unravel:
    """VTS Percentile + SMEAR + PCFR + Unravel: chỉ đưa ref vào main branch khi layer in block_sets[ref_role]."""

    def __init__(
        self,
        layer=-1,
        contextual_replace=True,
        replace_start=0,
        replace_end=-1,
        operator="concat",
        smear_control_signal=None,
        ref_control_signal=None,
        pcfr_control_signal=None,
        ref_roles=None,
        block_sets=None,
        p=0.25,
        k_min=256,
        k_max=2048,
    ):
        from unravel.block_config import BLOCK_SETS_SD35, default_ref_roles
        self.step = -1
        self.layer = layer
        self.smear_control_signal = smear_control_signal or {"on": False}
        self.ref_control_signal = ref_control_signal or {
            "on": False,
            "ref_idxs": [],
            "control_type": "main_context",
        }
        self.pcfr_control_signal = pcfr_control_signal or {"on": False}
        self.contextual_replace = contextual_replace
        self.replace_start = replace_start
        self.replace_end = replace_end
        self.operator = operator
        self.p = p
        self.k_min = k_min
        self.k_max = k_max
        self._block_sets = block_sets if block_sets is not None else BLOCK_SETS_SD35
        self._ref_roles = ref_roles

    def _should_inject_ref(self, ref_idx: int, num_refs: int) -> bool:
        from unravel.block_config import default_ref_roles
        roles = self._ref_roles if self._ref_roles is not None and len(self._ref_roles) == num_refs else default_ref_roles(num_refs)
        return should_inject_ref(roles[ref_idx], self.layer, self._block_sets)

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
            scale = 1.0 / math.sqrt(main_query_full.size(-1))

            pcfr_on = self.pcfr_control_signal.get("on", False)
            pcfr_layers = self.pcfr_control_signal.get("control_layers", None)
            pcfr_active = pcfr_on and (pcfr_layers is None or self.layer in pcfr_layers)
            blend_alpha = float(self.pcfr_control_signal.get("blend_alpha", 0.0))

            importance_list = []
            for ref_idx in range(num_refs):
                k_ir_full = key[bs + ref_idx + 1:bs + ref_idx + 2, :, :n_i, :]
                if pcfr_active:
                    q_text_r = encoder_hidden_states_query_proj[bs + ref_idx + 1:bs + ref_idx + 2]
                    q_text_r_agg = q_text_r.mean(dim=2, keepdim=True)
                    pcfr_scale = 1.0 / math.sqrt(q_text_r_agg.size(-1))
                    attn_pcfr = torch.matmul(q_text_r_agg, k_ir_full.transpose(-2, -1)) * pcfr_scale
                    importance_pcfr = torch.mean(attn_pcfr, dim=[1, 2])
                    if blend_alpha > 0.0:
                        attn_main = torch.matmul(main_query_full, k_ir_full.transpose(-2, -1)) * scale
                        importance_main = torch.mean(attn_main, dim=[1, 2])
                        importance = (1.0 - blend_alpha) * importance_pcfr + blend_alpha * importance_main
                    else:
                        importance = importance_pcfr
                else:
                    attn_scores = torch.matmul(main_query_full, k_ir_full.transpose(-2, -1)) * scale
                    importance = torch.mean(attn_scores, dim=[1, 2])
                importance_list.append(importance)

            k_eff = self.get_k_eff_from_percentile(importance_list, n_i)
            hyper_early = self.smear_control_signal.get("hyper_parameter", {})
            ref_bg_idx = hyper_early.get("ref_background_idx", None)
            k_bg_mult = float(hyper_early.get("k_bg_multiplier", 1.0))

            k_refs_list = []
            v_refs_list = []
            for ref_idx in range(num_refs):
                k_ir_full = key[bs + ref_idx + 1:bs + ref_idx + 2, :, :n_i, :]
                v_ir_full = value[bs + ref_idx + 1:bs + ref_idx + 2, :, :n_i, :]
                k_sel = min(int(k_eff * k_bg_mult), n_i) if (ref_bg_idx is not None and ref_idx == ref_bg_idx) else k_eff
                k_ir_selected, v_ir_selected = select_top_k_by_importance(
                    k_ir_full, v_ir_full, importance=importance_list[ref_idx], k=k_sel,
                )
                k_refs_list.append(k_ir_selected)
                v_refs_list.append(v_ir_selected)

            # Unravel: chỉ ref có layer in block_sets[role] mới vào main branch
            active_ref_idxs = [i for i in range(num_refs) if self._should_inject_ref(i, num_refs)]
            k_refs_list_f = [k_refs_list[i] for i in active_ref_idxs]
            v_refs_list_f = [v_refs_list[i] for i in active_ref_idxs]
            num_refs_eff = len(active_ref_idxs)

            if num_refs_eff == 0:
                main_key = torch.cat([k_main_vision, k_main_text], dim=2)
                main_value = torch.cat([v_main_vision, v_main_text], dim=2)
                main_hidden_states = F.scaled_dot_product_attention(
                    main_query_full, main_key, main_value, dropout_p=0.0, is_causal=False
                )
            elif not self.smear_control_signal.get("on", False):
                main_key = torch.cat([k_main_vision, k_main_text] + k_refs_list_f, dim=2)
                main_value = torch.cat([v_main_vision, v_main_text] + v_refs_list_f, dim=2)
                main_hidden_states = F.scaled_dot_product_attention(
                    main_query_full, main_key, main_value, dropout_p=0.0, is_causal=False
                )
            else:
                hyper = self.smear_control_signal.get("hyper_parameter", {})
                role_weight_full = hyper.get("role_weight", [1.0] * num_refs)
                role_weight_f = [role_weight_full[i] for i in active_ref_idxs]
                temperature = max(1e-5, float(hyper.get("temperature", 1.0)))
                ref_background_idx_orig = hyper.get("ref_background_idx", None)
                ref_background_idx = None
                if ref_background_idx_orig is not None and ref_background_idx_orig in active_ref_idxs:
                    ref_background_idx = active_ref_idxs.index(ref_background_idx_orig)
                scale_bg = float(hyper.get("scale_bg", 1.0))

                refer_score = []
                for i in range(num_refs_eff):
                    w = role_weight_f[i] if i < len(role_weight_f) else 1.0
                    attn_scores = torch.matmul(
                        main_query_full, k_refs_list_f[i].transpose(-2, -1)
                    ) * scale
                    score_r = torch.mean(attn_scores).float() * w
                    refer_score.append(score_r)
                refer_score = torch.stack(refer_score, dim=0)

                if ref_background_idx is not None and 0 <= ref_background_idx < num_refs_eff:
                    fg_mask = torch.ones(num_refs_eff, dtype=torch.bool, device=refer_score.device)
                    fg_mask[ref_background_idx] = False
                    fg_indices = [r for r in range(num_refs_eff) if r != ref_background_idx]
                    refer_score_fg = refer_score[fg_mask]
                    g_fg = F.softmax(refer_score_fg / temperature, dim=0)
                    g_fg = g_fg.to(k_refs_list_f[0].dtype).view(1, 1, 1, -1)
                    K_merged_fg = sum(g_fg[..., i] * k_refs_list_f[fg_indices[i]] for i in range(len(fg_indices)))
                    V_merged_fg = sum(g_fg[..., i] * v_refs_list_f[fg_indices[i]] for i in range(len(fg_indices)))
                    k_bg = scale_bg * k_refs_list_f[ref_background_idx]
                    v_bg = scale_bg * v_refs_list_f[ref_background_idx]
                    main_key = torch.cat([k_main_vision, k_main_text, K_merged_fg, k_bg], dim=2)
                    main_value = torch.cat([v_main_vision, v_main_text, V_merged_fg, v_bg], dim=2)
                else:
                    g = F.softmax(refer_score / temperature, dim=0)
                    g = g.to(k_refs_list_f[0].dtype).view(1, 1, 1, -1)
                    K_merged = sum(g[..., r] * k_refs_list_f[r] for r in range(num_refs_eff))
                    V_merged = sum(g[..., r] * v_refs_list_f[r] for r in range(num_refs_eff))
                    main_key = torch.cat([k_main_vision, k_main_text, K_merged], dim=2)
                    main_value = torch.cat([v_main_vision, v_main_text, V_merged], dim=2)

                main_hidden_states = F.scaled_dot_product_attention(
                    main_query_full, main_key, main_value, dropout_p=0.0, is_causal=False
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
                        mask_attn_reweight = ref_control_hyper.get("mask_attn_reweight", 1.5)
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
