"""
GIA (Group Isolation Attention) utilities.
Query from group i only attends K,V of ref i (+ main).
"""
import torch


def spatial_group_ids_64x64(num_refs: int, device: torch.device, dtype: torch.dtype = torch.long) -> torch.Tensor:
    """
    Assign group_id to each of 4096 spatial positions (64x64) by dividing the grid.
    Simple layout: row-major blocks. E.g. 6 refs -> 2 rows x 3 cols.
    Returns shape (4096,) with values in [0, num_refs-1].
    """
    if num_refs <= 0:
        return torch.zeros(4096, device=device, dtype=dtype)
    h, w = 64, 64
    # Choose grid: prefer sqrt-ish. 6 -> 2x3, 4 -> 2x2, 2 -> 1x2
    if num_refs <= 4:
        nrows = 2 if num_refs > 1 else 1
        ncols = (num_refs + nrows - 1) // nrows
    else:
        nrows = 2
        ncols = (num_refs + 1) // 2
    if nrows * ncols < num_refs:
        ncols = num_refs
        nrows = 1
    bh, bw = max(1, h // nrows), max(1, w // ncols)
    y = torch.arange(4096, device=device, dtype=torch.float32) // 64  # row
    x = torch.arange(4096, device=device, dtype=torch.float32) % 64     # col
    gy = (y.float() / bh).long().clamp(0, nrows - 1)
    gx = (x.float() / bw).long().clamp(0, ncols - 1)
    group_id = (gy * ncols + gx).clamp(0, num_refs - 1)
    return group_id.to(dtype)


def _group_allowed_refs(num_refs: int, same_region_refs: list) -> list:
    """
    Build group_allowed_refs[g] = set of ref indices that query positions with group_id g can attend.
    same_region_refs: e.g. [[0, 1]] -> refs 0 and 1 are merged; positions with group 0 or 1 can attend both.
    """
    group_allowed = [set() for _ in range(num_refs)]
    for g in range(num_refs):
        group_allowed[g].add(g)
    if not same_region_refs:
        return group_allowed
    for merge_set in same_region_refs:
        merge_set = set(merge_set)
        for g in merge_set:
            if g < num_refs:
                group_allowed[g] = set(merge_set)
    return group_allowed


def build_gia_mask_main_image(
    group_ids: torch.Tensor,
    num_refs: int,
    encoder_segment_lengths: list,
    n_main: int = 4096,
    device: torch.device = None,
    dtype: torch.dtype = None,
    same_region_refs: list = None,
) -> torch.Tensor:
    """
    Build attention bias (mask) for main image query positions (first 4096).
    group_ids: (4096,) group_id per position, values in [0, num_refs-1].
    encoder_segment_lengths: list of length (1 + num_refs): [L_main_text, L_ref0, L_ref1, ...].
    Key layout: [0:n_main] main image, [n_main:n_main+L0] main text, [n_main+L0:n_main+L0+L1] ref0, ...
    For query position q with group_id g, allow: main key and ref keys in group_allowed_refs[g].
    same_region_refs: optional list of lists, e.g. [[0, 1]] -> refs 0,1 merged (positions with group 0 or 1 attend both).
    Returns: (4096, S) bias, 0 = allow, -inf = mask. Only for the first 4096 query rows.
    """
    if device is None:
        device = group_ids.device
    if dtype is None:
        dtype = torch.float32
    same_region_refs = same_region_refs or []
    group_allowed_refs = _group_allowed_refs(num_refs, same_region_refs)

    S = n_main + sum(encoder_segment_lengths)
    L_query = 4096
    cumsum = [0]
    for L in encoder_segment_lengths:
        cumsum.append(cumsum[-1] + L)
    attn_bias = torch.zeros(L_query, S, dtype=dtype, device=device)
    for ref_idx in range(num_refs):
        start = n_main + cumsum[ref_idx + 1]
        end = n_main + cumsum[ref_idx + 2] if ref_idx + 2 <= len(cumsum) else S
        if start >= end:
            continue
        # Mask out ref_idx key columns for positions whose group_id is g and ref_idx not in group_allowed_refs[g]
        for g in range(num_refs):
            if ref_idx not in group_allowed_refs[g]:
                not_allowed = (group_ids == g)
                attn_bias[not_allowed, start:end] = float("-inf")
    return attn_bias
