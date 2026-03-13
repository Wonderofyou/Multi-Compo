"""
Unravel Hướng 1: Block sets theo attribute (SD3.5).
Chỉ inject ref K/V khi layer nằm trong block set của role tương ứng.
"""
# Block sets từ paper "Unraveling MMDiT Blocks" (SD3.5-Large, 38 blocks)
N_LAYERS_SD35 = 40
BLOCK_SETS_SD35 = {
    "color": {3, 9, 15, 20},
    "spatial": {3, 10, 17, 22},
    "amount": {26, 29, 33, 36},
    "other": {3, 9, 15, 21},
}
# Hướng 1: background inject mọi block NGOẠI TRỪ color → texture rõ hơn tại color blocks
BLOCK_SETS_SD35["background_exclude_color"] = set(range(N_LAYERS_SD35)) - BLOCK_SETS_SD35["color"]
# Texture = color + vài spatial (10, 17) → vừa màu vừa structure/facet
BLOCK_SETS_SD35["texture"] = BLOCK_SETS_SD35["color"] | {10, 17}


def should_inject_ref(ref_role: str, layer: int, block_sets: dict) -> bool:
    """True nếu ref có role ref_role được inject tại block layer."""
    return layer in block_sets.get(ref_role, set())


def default_ref_roles(num_refs: int) -> list:
    """
    Mặc định: ref0 object → spatial, ref1 texture/action → color, ref2 → spatial, ref3 → color, ...
    Dùng khi user không truyền ref_roles.
    """
    role_cycle = ["spatial", "color", "spatial", "color", "other"]
    return [role_cycle[i % len(role_cycle)] for i in range(num_refs)]
