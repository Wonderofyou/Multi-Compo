"""
CTS (Contextual Token Sharing) - Entry point
============================================
Paper gốc TF-TI2I: contextual tokens, WTA, RCM.
Input: robot (4 refs - robot, mossy stone, playing violin, fantasy city).
"""
import os
import torch
from PIL import Image
from diffusers.utils import make_image_grid

from src.customized_pipe import TI2I_StableDiffusion3Pipeline
from src.attn_processor import TI2I_JointAttnProcessor2_0_multi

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

pipe = TI2I_StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-large",
    torch_dtype=torch.float16,
    device_map="balanced",
)

# Input: 6 refs = 2 object + 2 action + 1 effect + 1 background (no human)
refer_dir = "refer_data"
images = [
    Image.open(f"{refer_dir}/a cat.jpg").convert("RGB").resize((1024, 1024)),
    # Image.open(f"{refer_dir}/crystal.png").convert("RGB").resize((1024, 1024)),
    Image.open(f"{refer_dir}/cho dom.png").convert("RGB").resize((1024, 1024)),
    # Image.open(f"{refer_dir}/singing.png").convert("RGB").resize((1024, 1024)),
    Image.open(f"{refer_dir}/riding a bike.jpg").convert("RGB").resize((1024, 1024)),
    Image.open(f"{refer_dir}/riding a bike 2.png").convert("RGB").resize((1024, 1024)),
]
prompt_a = "a cat in dog fur doing action"
prompt_b = ["a cat","dog fur", "action", "action"]

num_refer = len(images)
control_layer_start = 25

print("=" * 80)
print("CTS (Contextual Token Sharing) - Bản gốc paper TF-TI2I")
print("=" * 80)
print(f"\n📝 Prompt: {prompt_a}")
print(f"🖼️  References: {num_refer} (2 obj, 2 action, 1 effect, 1 bg: bear, dinosaur, bike, violin, fire, fantasy city)\n")
print("🔧 CTS (paper) + Main ref config:")
print(f"   - main_ref_idx=0 (ảnh đầu tiên luôn ref, WTA chỉ cho ref còn lại)")
print(f"   - init_latent_from_main=True (output khởi tạo từ ảnh main)")
print(f"   - control_layers: [{control_layer_start}, ..., 39]")
print(f"   - guidance_scale: 5\n")

layer_count = 0
def iter_net(net):
    global layer_count
    for child in net.children():
        if "Attention" in child.__class__.__name__:
            child.processor = TI2I_JointAttnProcessor2_0_multi(
                layer=layer_count,
                contextual_replace=True,
                wta_control_signal={
                    "on": True,
                    "main_ref_idx": 0,
                    "hyper_parameter": {
                        "wta_weight": [1, 1, 1, 1],
                        "cross2ref": True,
                        "wta_shift": [0, 0, 0, 0],
                        "wta_cross": False,
                    },
                    "debug": False,
                },
                ref_control_signal={
                    "on": True,
                    "ref_idxs": list(range(num_refer)),
                    "control_type": "main_context",
                    "debug": False,
                    "control_layers": list(range(control_layer_start, 40)),
                    "hyper_parameter": {},
                },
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
    guidance_scale=5,
    strength=1,
    height=1024,
    width=1024,
    init_latent_from_main=True,
)
out = result[0]

output_dir = "output_quad_cts_2_action"
os.makedirs(output_dir, exist_ok=True)
out.save(f"{output_dir}/result.jpg")
print("=" * 80)
print(f"✅ Saved to {output_dir}/result.jpg")
print("=" * 80)
grid = make_image_grid(images + [out], rows=1, cols=num_refer + 1)
grid.save(f"{output_dir}/comparison.jpg")
print(f"✅ Comparison saved to {output_dir}/comparison.jpg")
