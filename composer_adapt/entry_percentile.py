"""
Composer 1 main + N concept, VTS Percentile (Unravel + RCM main + WTA exclude main).
Run: python composer_adapt/entry_percentile.py
Output: composer_adapt/output_percentile/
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
    except Exception:
        pass

from src.customized_pipe import TI2I_StableDiffusion3Pipeline
from src.attn_processor_visual_percentile import TI2I_JointAttnProcessor2_0_visual_percentile

pipe = TI2I_StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-large",
    torch_dtype=torch.float16,
    device_map="balanced",
)

# --- Data: 1 main + 3 ref — bear playing saxophone on starry background, crystal surface (refer_data) ---
data_dir = os.path.join(_root, "refer_data")
size = (1024, 1024)

def load(p):
    return Image.open(p).convert("RGB").resize(size)

# 1 main (bear) + 3 concept (saxophone, starry background, crystal)
base_image = os.path.join(data_dir, "bear.jpg")
concept_paths = [
    (os.path.join(data_dir, "saxophone.jpg"), "playing saxophone"),
    (os.path.join(data_dir, "ood_starry.jpg"), "starry night background"),
    (os.path.join(data_dir, "crystal.png"), "crystal surface"),
]
prompt_a = "a bear with crystal-textured surface playing saxophone on starry night background"

images = [load(base_image)] + [load(p) for p, _ in concept_paths]
prompt_b = ["a bear"] + [t for _, t in concept_paths]
num_refer = len(images)

use_unravel = True
rcm_main_only = True
control_layer_start = 15
p, k_min, k_max = 0.15, 128, 512
wta_on, rcm_on = True, True
rcm_ref_idxs = [0]
out_suffix = "percentile"

if use_unravel:
    from unravel.attn_processor_unravel_percentile import TI2I_JointAttnProcessor2_0_visual_percentile_unravel
    # main=spatial, saxophone=spatial, starry=background, crystal=texture
    ref_roles = ["spatial", "spatial", "background_exclude_color", "texture"]
    skip_block_filter_ref_idxs = [0]  # main (ref 0) inject mọi layer; chỉ concept Unravel
    print("Composer-adapt: Percentile + Unravel (main inject mọi layer, concept=other)")
else:
    print("Composer-adapt: Percentile (baseline)")
if rcm_main_only:
    print("RCM chỉ main (ref_idxs=[0])")
print("Prompt:", prompt_a)
print("References:", num_refer, "| prompt_b:", prompt_b)

layer_count = 0
def iter_net(net):
    global layer_count
    for child in net.children():
        if "Attention" in child.__class__.__name__:
            if use_unravel:
                proc = TI2I_JointAttnProcessor2_0_visual_percentile_unravel(
                    layer=layer_count,
                    contextual_replace=True,
                    operator="concat",
                    ref_roles=ref_roles,
                    skip_block_filter_ref_idxs=skip_block_filter_ref_idxs,
                    wta_control_signal={
                        "on": wta_on,
                        "main_ref_idx": 0,
                        "hyper_parameter": {
                            "wta_weight": [1, 1, 1.2, 1.2],  # boost starry (bg) + crystal (texture)
                            "cross2ref": True,
                            "wta_shift": [0] * num_refer,
                            "k_winners": 1,
                        },
                    },
                    ref_control_signal={
                        "on": rcm_on,
                        "ref_idxs": rcm_ref_idxs,
                        "control_type": "main_context",
                        "control_layers": list(range(control_layer_start, 40)),
                        "hyper_parameter": {"mask_attn_reweight": 1, "base_attn_weight": 0},
                    },
                    p=p,
                    k_min=k_min,
                    k_max=k_max,
                )
            else:
                proc = TI2I_JointAttnProcessor2_0_visual_percentile(
                    layer=layer_count,
                    contextual_replace=True,
                    operator="concat",
                    wta_control_signal={
                        "on": wta_on,
                        "main_ref_idx": 0,
                        "hyper_parameter": {
                            "wta_weight": [1, 1, 1.2, 1.2],  # boost starry (bg) + crystal (texture)
                            "cross2ref": True,
                            "wta_shift": [0] * num_refer,
                            "wta_cross": False,
                            "k_winners": 1,
                        },
                    },
                    ref_control_signal={
                        "on": rcm_on,
                        "ref_idxs": rcm_ref_idxs,
                        "control_type": "main_context",
                        "control_layers": list(range(control_layer_start, 40)),
                        "hyper_parameter": {"mask_attn_reweight": 1, "base_attn_weight": 0},
                    },
                    p=p,
                    k_min=k_min,
                    k_max=k_max,
                )
            child.processor = proc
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
    strength=0.75,
    init_latent_from_main=True,
    height=1024,
    width=1024,
)
out = result[0]

output_dir = os.path.join(_root, "composer_adapt", "output_" + out_suffix)
os.makedirs(output_dir, exist_ok=True)
out.save(os.path.join(output_dir, "result.jpg"))
print("Saved", os.path.join(output_dir, "result.jpg"))
grid = make_image_grid(images + [out], rows=1, cols=num_refer + 1)
grid.save(os.path.join(output_dir, "comparison.jpg"))
