"""
VTS with Percentile-based adaptive token selection - Entry point
===============================================================

Uses (1-p)-quantile of importance as threshold; number of tokens above threshold
is data-driven per ref, clamped to [k_min, k_max]. Simple, fast, no Otsu/histogram.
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
from src.attn_processor_visual_percentile import TI2I_JointAttnProcessor2_0_visual_percentile


pipe = TI2I_StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-large",
    torch_dtype=torch.float16,
    device_map="balanced",
)


def run_visual_ti2i_percentile(
    images,
    prompt_a,
    prompt_b,
    num_inference_steps=28,
    guidance_scale=7.5,
    strength=1,
    height=1024,
    width=1024,
    seed=0,
    wta_on=True,
    rcm_on=True,
    control_layer_start=25,
    p=0.15,
    k_min=256,
    k_max=2048,
):
    """
    Run VTS with percentile-based adaptive token count.

    Args:
        p: Keep tokens with importance >= (1-p)-quantile (top p% by value). e.g. 0.25 = top 25%.
        k_min, k_max: Clamp token count to [k_min, k_max].
    """
    num_refer = len(images)
    layer_count = 0

    print("\n🔧 VTS Percentile Configuration:")
    print(f"   - p (top fraction): {p} (top {p*100:.0f}%)")
    print(f"   - k_min: {k_min}, k_max: {k_max}")
    print(f"   - Guidance scale: {guidance_scale}")
    print(f"   - WTA: {wta_on}, RCM: {rcm_on}")
    print(f"   - main_ref_idx=0 (ảnh đầu luôn ref, WTA chỉ ref còn lại)")
    print(f"   - Control layers: {control_layer_start}-39\n")

    def iter_net(net):
        nonlocal layer_count
        for child in net.children():
            if "Attention" in child.__class__.__name__:
                child.processor = TI2I_JointAttnProcessor2_0_visual_percentile(
                    layer=layer_count,
                    contextual_replace=True,
                    operator="concat",
                    wta_control_signal={
                        "on": wta_on,
                        "hyper_parameter": {
                            "wta_weight": [1,1,1],
                            "cross2ref": True,
                            "wta_shift": [0] * num_refer,
                            "wta_cross": False,
                            "k_winners": 1,
                        },
                    },
                    ref_control_signal={
                        "on": rcm_on,
                        "ref_idxs": list(range(num_refer)),
                        "control_type": "main_context",
                        "control_layers": list(range(control_layer_start, 40)),
                        "hyper_parameter": {
                            "mask_attn_reweight": 1,
                            "base_attn_weight": 0,
                        },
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
        init_latent_from_main=True,
    )
    return result[0]


if __name__ == "__main__":
    print("=" * 80)
    print("VTS with Percentile-based Adaptive Token Selection")
    print("=" * 80)

    # Input: 6 refs = 2 object + 2 action + 1 effect + 1 background (no human)
    refer_dir = "refer_data"
    images = [
        Image.open(f"{refer_dir}/A dinosaur.png").convert("RGB").resize((1024, 1024)),
        Image.open(f"{refer_dir}/breathing fire.png").convert("RGB").resize((1024, 1024)),
        Image.open(f"{refer_dir}/crystal dog.png").convert("RGB").resize((1024, 1024)),
        Image.open(f"{refer_dir}/ood_starry.png").convert("RGB").resize((1024, 1024)),
    ]
    prompt_a = "a dinosaur in texture of crystal doing breathing fire in background of Starry Night"
    prompt_b = ["a dinosaur", "breathing fire", "crystal" ,"Starry Night"]

    print(f"\n📝 Prompt: {prompt_a}")
    print(f"🖼️  References: {len(images)} (2 obj, 2 action, 1 effect, 1 bg)\n")

    out = run_visual_ti2i_percentile(
        images=images,
        prompt_a=prompt_a,
        prompt_b=prompt_b,
        guidance_scale=7.5,
        p=0.15,
        k_min=128,
        k_max=256,
        wta_on=True,
        rcm_on=True,
    )

    os.makedirs("output_visual_percentile_2_action", exist_ok=True)
    out.save("output_visual_percentile_2_action/result.jpg")
    print("\n" + "=" * 80)
    print("✅ Saved to output_visual_percentile_2_action/result.jpg")
    print("=" * 80)

    grid_images = images + [out]
    grid = make_image_grid(grid_images, rows=1, cols=len(grid_images))
    grid.save("output_visual_percentile_2_action/comparison.jpg")
    print("✅ Comparison saved to output_visual_percentile_2_action/comparison.jpg")
