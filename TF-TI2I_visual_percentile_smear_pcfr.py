"""
VTS Percentile + SMEAR + PCFR (Prompt-Conditioned Feature Routing)
===================================================================

Thay đổi duy nhất so với TF-TI2I_visual_percentile_smear.py:

  VTS importance signal:
    Before: importance = mean(Q_main @ K_ref.T)       [Q_main chung cho mọi ref]
    After:  importance = mean(Q_text_ref @ K_ref.T)   [Q_text_ref = ref's own text query]

  → "Crystal text" hỏi visual token nào của crystal ref quan trọng nhất
  → "Bear text"    hỏi visual token nào của bear ref quan trọng nhất
  → Mỗi ref tự chọn tokens theo semantic role của mình

Mọi param merge (Smear, role_weight, temperature, RCM, etc.) giữ nguyên
để isolated test cho contribution của PCFR.

Output: output_visual_percentile_smear_pcfr/
"""
import os
import torch
from PIL import Image
from diffusers.utils import make_image_grid

hf_token = os.environ.get("HUGGINGFACE_HUB_TOKEN") or os.environ.get("HF_TOKEN")
if hf_token:
    try:
        from huggingface_hub import login
        login(token=hf_token)
        print("✅ Successfully logged in to Hugging Face")
    except Exception as e:
        print(f"⚠️ Warning: Failed to login to Hugging Face: {e}")
else:
    print("⚠️ No HUGGINGFACE_HUB_TOKEN / HF_TOKEN set")

from src.customized_pipe import TI2I_StableDiffusion3Pipeline
from src.attn_processor_visual_percentile_smear_pcfr import TI2I_JointAttnProcessor2_0_visual_percentile_smear_pcfr


pipe = TI2I_StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-large",
    torch_dtype=torch.float16,
    device_map="balanced",
)


def run_visual_ti2i_percentile_smear_pcfr(
    images,
    prompt_a,
    prompt_b,
    num_inference_steps=28,
    guidance_scale=7.5,
    strength=1,
    height=1024,
    width=1024,
    seed=0,
    smear_on=True,
    rcm_on=True,
    rcm_exclude_ref_idxs=None,
    control_layer_start=15,
    p=0.1,
    k_min=256,
    k_max=2048,
    temperature=1.0,
    role_weight=None,
    ref_background_idx=None,
    scale_bg=1.0,
    k_bg_multiplier=2.0,
    # PCFR
    pcfr_on=True,
    pcfr_blend_alpha=0.0,
    pcfr_control_layers=None,
):
    """
    VTS percentile + SMEAR + PCFR.

    pcfr_on: dùng ref's own text query thay main query trong VTS importance.
    pcfr_blend_alpha: 0.0 = pure PCFR, 1.0 = pure Q_main, 0.5 = hybrid.
    pcfr_control_layers: list layer indices áp PCFR (None = tất cả layers).
    """
    num_refer = len(images)
    if ref_background_idx is None and num_refer == 4:
        ref_background_idx = 3
    if role_weight is None:
        role_weight = [1, 1, 1, 2][:num_refer]
    if len(role_weight) < num_refer:
        role_weight = role_weight + [1] * (num_refer - len(role_weight))
    layer_count = 0

    if rcm_exclude_ref_idxs is None and num_refer == 4:
        rcm_exclude_ref_idxs = [3]
    if rcm_exclude_ref_idxs is None:
        rcm_exclude_ref_idxs = []

    print("\n🔧 VTS Percentile + SMEAR + PCFR:")
    print(f"   - p: {p}, k_min: {k_min}, k_max: {k_max}")
    print(f"   - SMEAR: {smear_on}, temperature: {temperature}, role_weight: {role_weight}")
    print(f"   - RCM: {rcm_on}, control layers: {control_layer_start}-34, exclude_ref_idxs: {rcm_exclude_ref_idxs}")
    print(f"   - ref_background_idx: {ref_background_idx}, scale_bg: {scale_bg}, k_bg_multiplier: {k_bg_multiplier}")
    print(f"   - PCFR: {pcfr_on}, blend_alpha: {pcfr_blend_alpha}, control_layers: {pcfr_control_layers}\n")

    def iter_net(net):
        nonlocal layer_count
        for child in net.children():
            if "Attention" in child.__class__.__name__:
                child.processor = TI2I_JointAttnProcessor2_0_visual_percentile_smear_pcfr(
                    layer=layer_count,
                    contextual_replace=True,
                    operator="concat",
                    smear_control_signal={
                        "on": smear_on,
                        "hyper_parameter": {
                            "role_weight": role_weight,
                            "temperature": temperature,
                            "ref_background_idx": ref_background_idx,
                            "scale_bg": scale_bg,
                            "k_bg_multiplier": k_bg_multiplier,
                        },
                    },
                    ref_control_signal={
                        "on": rcm_on,
                        "ref_idxs": list(range(num_refer)),
                        "exclude_ref_idxs": list(rcm_exclude_ref_idxs),
                        "control_type": "main_context",
                        "control_layers": list(range(control_layer_start, 35)),
                        "hyper_parameter": {
                            "mask_attn_reweight": 1,
                            "base_attn_weight": 0,
                        },
                    },
                    pcfr_control_signal={
                        "on": pcfr_on,
                        "blend_alpha": pcfr_blend_alpha,
                        "control_layers": pcfr_control_layers,
                    },
                    p=p,
                    k_min=k_min,
                    k_max=k_max,
                )
                layer_count += 1
            iter_net(child)

    iter_net(pipe.transformer)
    torch.manual_seed(seed)
    pipe.enable_attention_slicing()

    result = pipe.img2img_multi(
        images=images,
        prompt_a=prompt_a,
        prompt_b=prompt_b,
        negative_prompt="",
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        strength=strength,
        height=height,
        width=width,
    )
    return result[0]


if __name__ == "__main__":
    print("=" * 80)
    print("VTS Percentile + SMEAR + PCFR (Prompt-Conditioned Feature Routing)")
    print("=" * 80)

    refer_dir = "refer_data"
    images = [
        Image.open(f"{refer_dir}/robot.jpg").convert("RGB").resize((1024, 1024)),
        Image.open(f"{refer_dir}/eagle wings.jpg").convert("RGB").resize((1024, 1024)),
        Image.open(f"{refer_dir}/breathing fire.png").convert("RGB").resize((1024, 1024)),
        Image.open(f"{refer_dir}/fantasy city.png").convert("RGB").resize((1024, 1024)),
    ]
    prompt_a = "a robot with eagle wings are breathing fire in a fantastic city background"
    prompt_b = ["a robot", "eagle wings", "breathing fire", "fantastic city"]

    print(f"\n📝 Prompt: {prompt_a}")
    print(f"🖼️  References: {len(images)} images (robot, eagle wings, breathing fire, fantastic city)\n")

    out = run_visual_ti2i_percentile_smear_pcfr(
        images=images,
        prompt_a=prompt_a,
        prompt_b=prompt_b,
        guidance_scale=7.5,
        p=0.15,
        k_min=128,
        k_max=512,
        temperature=1.0,
        role_weight=[1, 1, 1, 1, 1, 1],
        ref_background_idx=3,
        scale_bg=1.0,
        k_bg_multiplier=2.0,
        pcfr_on=True,
        pcfr_blend_alpha=0.0,
        pcfr_control_layers=None,
    )

    out_dir = "output_visual_percentile_smear_pcfr"
    os.makedirs(out_dir, exist_ok=True)
    out.save(f"{out_dir}/result.jpg")
    print("\n" + "=" * 80)
    print(f"✅ Saved to {out_dir}/result.jpg")
    print("=" * 80)

    grid_images = images + [out]
    grid = make_image_grid(grid_images, rows=1, cols=len(grid_images))
    grid.save(f"{out_dir}/comparison.jpg")
    print(f"✅ Comparison saved to {out_dir}/comparison.jpg")
