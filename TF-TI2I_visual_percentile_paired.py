"""
Main + auxiliary refs: 1 ảnh là ảnh main (ưu tiên trung thực), các ảnh còn lại là phụ.

- main_ref_idx: index ảnh main trong list images (mặc định 0).
- main_ref_weight: trọng số ưu tiên ảnh main (> 1 = ảnh main ảnh hưởng mạnh hơn, output trung thực với main hơn).
- main_ref_shift: bias thêm cho score ảnh main (≥ 0, tùy chọn).

Thứ tự: images[main_ref_idx] = main, các phần tử khác = ref phụ.
Output: output_visual_percentile_paired/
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
from src.attn_processor_visual_percentile_paired import TI2I_JointAttnProcessor2_0_visual_percentile_paired


pipe = TI2I_StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-large",
    torch_dtype=torch.float16,
    device_map="balanced",
)


def run_visual_ti2i_percentile_paired(
    images,
    prompt_a,
    prompt_b,
    num_inference_steps=28,
    guidance_scale=7.5,
    strength=1,
    height=1024,
    width=1024,
    seed=0,
    main_ref_idx=0,
    main_ref_weight=1.5,
    main_ref_shift=0.0,
    control_layer_start=25,
    p=0.15,
    k_min=256,
    k_max=2048,
):
    num_refer = len(images)
    layer_count = 0

    wta_weight = [main_ref_weight if i == main_ref_idx else 1.0 for i in range(num_refer)]
    wta_shift = [main_ref_shift if i == main_ref_idx else 0.0 for i in range(num_refer)]

    print("\n🔧 Main + auxiliary refs:")
    print(f"   - main_ref_idx: {main_ref_idx} (ảnh main), main_ref_weight: {main_ref_weight}, main_ref_shift: {main_ref_shift}")
    print(f"   - p: {p}, k_min: {k_min}, k_max: {k_max}")
    print(f"   - Control layers: {control_layer_start}-40\n")

    def iter_net(net):
        nonlocal layer_count
        for child in net.children():
            if "Attention" in child.__class__.__name__:
                child.processor = TI2I_JointAttnProcessor2_0_visual_percentile_paired(
                    layer=layer_count,
                    contextual_replace=True,
                    operator="concat",
                    wta_control_signal={
                        "on": True,
                        "hyper_parameter": {
                            "wta_weight": wta_weight,
                            "cross2ref": True,
                            "wta_shift": wta_shift,
                            "wta_cross": False,
                            "k_winners": 1,
                            "wta_score_mode": "both",
                        },
                    },
                    ref_control_signal={
                        "on": False,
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
    )
    return result[0]


if __name__ == "__main__":
    print("=" * 80)
    print("Main + auxiliary refs (ảnh main trung thực hơn)")
    print("=" * 80)

    refer_dir = "refer_data"
    images = [
        Image.open(f"{refer_dir}/bear.jpg").convert("RGB").resize((1024, 1024)),
        Image.open(f"{refer_dir}/crystal.png").convert("RGB").resize((1024, 1024)),
    ]
    prompt_a = "a bear in the texture of crystal"
    prompt_b = ["a bear", "crystal"]

    print(f"\n📝 Prompt: {prompt_a}")
    print(f"🖼️  Refs: {len(images)} (images[0]=main, còn lại phụ)\n")

    out = run_visual_ti2i_percentile_paired(
        images=images,
        prompt_a=prompt_a,
        prompt_b=prompt_b,
        guidance_scale=7.5,
        p=0.15,
        k_min=128,
        k_max=512,
        main_ref_idx=0,
        main_ref_weight=1.5,
    )

    os.makedirs("output_visual_percentile_paired", exist_ok=True)
    out.save("output_visual_percentile_paired/result.jpg")
    print("\n" + "=" * 80)
    print("✅ Saved to output_visual_percentile_paired/result.jpg")
    print("=" * 80)

    grid_images = images + [out]
    grid = make_image_grid(grid_images, rows=1, cols=len(grid_images))
    grid.save("output_visual_percentile_paired/comparison.jpg")
    print("✅ Comparison saved to output_visual_percentile_paired/comparison.jpg")
