"""
GIA + Quad CTS entry. Run from TF-TI2I root: python gia/gia_quad_cts.py
Group Isolation Attention: query from group i only attends ref i (+ main). WTA off.
"""
import os
import sys
import torch
from PIL import Image
from diffusers.utils import make_image_grid

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _root)

hf_token = os.environ.get("HUGGINGFACE_HUB_TOKEN") or os.environ.get("HF_TOKEN")
if hf_token:
    try:
        from huggingface_hub import login
        login(token=hf_token)
        print("Successfully logged in to Hugging Face")
    except Exception as e:
        print("Warning: Failed to login to Hugging Face:", e)
else:
    print("No HUGGINGFACE_HUB_TOKEN / HF_TOKEN set")

from src.customized_pipe import TI2I_StableDiffusion3Pipeline
from gia.attn_processor_gia_quad_cts import TI2I_JointAttnProcessor2_0_multi_GIA

pipe = TI2I_StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-large",
    torch_dtype=torch.float16,
    device_map="balanced",
)

refer_dir = "refer_data"
# 4 ref: con gấu, thổi kèn (saxophone), starry night background, crystal texture (surface)
images = [
    Image.open(f"{refer_dir}/bear.jpg").convert("RGB").resize((1024, 1024)),
    Image.open(f"{refer_dir}/saxophone.jpg").convert("RGB").resize((1024, 1024)),
    Image.open(f"{refer_dir}/ood_starry.jpg").convert("RGB").resize((1024, 1024)),
    Image.open(f"{refer_dir}/B1_material_crystal.jpg").convert("RGB").resize((1024, 1024)),
]
prompt_a = "a bear with crystal-textured surface playing saxophone on starry night background"
prompt_b = ["a bear", "playing saxophone", "starry night background", "bear with crystal-textured surface"]

num_refer = len(images)
control_layer_start = 25
# same_region_refs: bear (0) + crystal texture (3) same region so surface texture applies to bear
gia_signal = {"on": True, "num_refs": num_refer, "same_region_refs": [[0, 3]]}

print("=" * 80)
print("GIA + Quad CTS (Group Isolation Attention)")
print("=" * 80)
print("Prompt:", prompt_a)
print("References:", num_refer, "GIA: on, WTA: off")

layer_count = 0
def iter_net(net):
    global layer_count
    for child in net.children():
        if "Attention" in child.__class__.__name__:
            child.processor = TI2I_JointAttnProcessor2_0_multi_GIA(
                layer=layer_count,
                contextual_replace=True,
                wta_control_signal={"on": False, "hyper_parameter": {}},
                ref_control_signal={
                    "on": True,
                    "ref_idxs": list(range(num_refer)),
                    "control_type": "main_context",
                    "control_layers": list(range(control_layer_start, 40)),
                    "hyper_parameter": {},
                },
                gia_signal=gia_signal,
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
)
out = result[0]

output_dir = "gia/output_gia_quad_cts"
os.makedirs(output_dir, exist_ok=True)
out.save(f"{output_dir}/result.jpg")
print("Saved to", f"{output_dir}/result.jpg")
grid = make_image_grid(images + [out], rows=1, cols=num_refer + 1)
grid.save(f"{output_dir}/comparison.jpg")
