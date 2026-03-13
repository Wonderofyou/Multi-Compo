"""
Unravel Hướng 1 – VTS Percentile: ref injection theo block (attribute-aware).
Chạy từ thư mục TF-TI2I: python unravel/unravel_percentile.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
from unravel.attn_processor_unravel_percentile import TI2I_JointAttnProcessor2_0_visual_percentile_unravel
pipe = TI2I_StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-large",
    torch_dtype=torch.float16,
    device_map="balanced",
)

refer_dir = "refer_data"
# 6 ref = 2 object + 2 action + 1 effect + 1 background (no human)
images = [
    Image.open(f"{refer_dir}/bear.jpg").convert("RGB").resize((1024, 1024)),
    Image.open(f"{refer_dir}/A dinosaur.png").convert("RGB").resize((1024, 1024)),
    Image.open(f"{refer_dir}/riding a bike.jpg").convert("RGB").resize((1024, 1024)),
    Image.open(f"{refer_dir}/playing violin.jpg").convert("RGB").resize((1024, 1024)),
    Image.open(f"{refer_dir}/breathing fire.png").convert("RGB").resize((1024, 1024)),
    Image.open(f"{refer_dir}/fantasy city.png").convert("RGB").resize((1024, 1024)),
]
prompt_a = "a bear and a dinosaur riding a bike and playing violin with fire effect, in a fantastic city"
prompt_b = ["a bear", "a dinosaur", "riding a bike", "playing violin", "fire effect", "fantastic city"]

num_refer = len(images)
# 6 ref: 2 obj spatial, 2 action spatial, 1 effect texture, 1 background
ref_roles = ["spatial", "spatial", "spatial", "spatial", "texture", "background_exclude_color"]
skip_block_filter_ref_idxs = []
wta_weight = [1, 2.5, 1, 1, 1, 1]
control_layer_start = 15
wta_on = True
rcm_on = True
p = 0.15
k_min = 128
k_max = 512

print("=" * 80)
print("Unravel Hướng 1 – VTS Percentile (ref injection theo block)")
print("=" * 80)
print(f"\n📝 Prompt: {prompt_a}")
print(f"🖼️  References: {num_refer}, ref_roles: {ref_roles}")
print(f"   skip_block_filter_ref_idxs: {skip_block_filter_ref_idxs}, wta_weight: {wta_weight}")
print(f"   p: {p}, k_min: {k_min}, k_max: {k_max}, WTA: {wta_on}, RCM: {rcm_on}\n")

layer_count = 0
def iter_net(net):
    global layer_count
    for child in net.children():
        if "Attention" in child.__class__.__name__:
            child.processor = TI2I_JointAttnProcessor2_0_visual_percentile_unravel(
                layer=layer_count,
                contextual_replace=True,
                operator="concat",
                ref_roles=ref_roles,
                skip_block_filter_ref_idxs=skip_block_filter_ref_idxs,
                wta_control_signal={
                    "on": wta_on,
                    "hyper_parameter": {
                        "wta_weight": wta_weight,
                        "cross2ref": True,
                        "wta_shift": [0] * num_refer,
                        "k_winners": 1,
                    },
                },
                ref_control_signal={
                    "on": rcm_on,
                    "ref_idxs": list(range(num_refer)),
                    "control_type": "main_context",
                    "control_layers": list(range(control_layer_start, 40)),
                    "hyper_parameter": {"mask_attn_reweight": 1, "base_attn_weight": 0},
                },
                p=p,
                k_min=k_min,
                k_max=k_max,
            )
            layer_count += 1
        iter_net(child)

iter_net(pipe.transformer)
pipe.enable_attention_slicing()
torch.manual_seed(0)

result = pipe.img2img_multi(
    images=images,
    prompt_a=prompt_a,
    prompt_b=prompt_b,
    negative_prompt="",
    num_inference_steps=28,
    guidance_scale=7.5,
    strength=1,
    height=1024,
    width=1024,
)
out = result[0]

output_dir = "unravel/output_unravel_percentile"
os.makedirs(output_dir, exist_ok=True)
out.save(f"{output_dir}/result.jpg")
print("=" * 80)
print(f"✅ Saved to {output_dir}/result.jpg")
print("=" * 80)
grid = make_image_grid(images + [out], rows=1, cols=num_refer + 1)
grid.save(f"{output_dir}/comparison.jpg")
print(f"✅ Comparison saved to {output_dir}/comparison.jpg")
