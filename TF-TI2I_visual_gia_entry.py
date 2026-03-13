import os
import torch
from PIL import Image
from diffusers.utils import make_image_grid

huggingface_token = os.environ.get("HUGGINGFACE_HUB_TOKEN") or os.environ.get("HF_TOKEN")
if huggingface_token:
    try:
        from huggingface_hub import login

        login(token=huggingface_token)
        print("✅ Successfully logged in to Hugging Face")
    except Exception as e:
        print(f"⚠️ Warning: Failed to login to Hugging Face: {e}")
else:
    print("⚠️ No HUGGINGFACE_HUB_TOKEN / HF_TOKEN set")

from src.customized_pipe import TI2I_StableDiffusion3Pipeline
from src.attn_processor_gia import TI2I_JointAttnProcessor2_0_gia


pipe = TI2I_StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-large",
    torch_dtype=torch.float16,
    device_map="balanced",
)


def run_visual_ti2i_gia(
    images,
    prompt_a,
    prompt_b,
    num_inference_steps=28,
    guidance_scale=7.5,
    strength=1.0,
    height=1024,
    width=1024,
    seed=0,
    gia_on=True,
    main_can_attend_all=True,
    init_latent_from_main=True,
):
    layer_count = 0

    print("\n🔧 GIA Configuration:")
    print(f"   - GIA: {gia_on} (main attend all: {main_can_attend_all})")
    print(f"   - Guidance scale: {guidance_scale}")
    print(f"   - Steps: {num_inference_steps}\n")

    def iter_net(net):
        nonlocal layer_count
        for child in net.children():
            if "Attention" in child.__class__.__name__:
                child.processor = TI2I_JointAttnProcessor2_0_gia(
                    layer=layer_count,
                    control_layer = [3,10,17,22],
                    weights = [1.0, 1.0, 1.0, 1.0],
                    ref_control_signal={
                        "on": False,
                        "control_layers": list(range(25, 40)),
                        "hyper_parameter": {
                            "mask_attn_reweight": 1,
                            "base_attn_weight": 0,
                        },
                    },
                    wta_control_signal={
                        "on": False,                          # bật WTA
                        "control_layers": [i for i in range(27, 40)],  
                        "main_ref_idx": None,                # None = tất cả refs tham gia WTA
                        "hyper_parameter": {
                            "wta_weight": [1.0, 1.0, 1.0, 1.0],  # weight cho từng ref
                            "wta_shift":  [0.0, 0.0, 0.0, 0.0],
                            "cross2ref":  False,             # Q_text attend K_ref
                        },
                    },
                    control_prompt_weight = {
                        "on": False,
                        "scaling_prompt_weight": 1.2,
                        "control_layers": [i for i in range(25, 40)],
                    }
                )
                layer_count += 1
            iter_net(child)

    iter_net(pipe.transformer)
    pipe.enable_attention_slicing()
    torch.manual_seed(seed)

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
        init_latent_from_main=init_latent_from_main,
    )
    return result[0]


if __name__ == "__main__":
    print("=" * 80)
    print("GIA (Group Isolation Attention)")
    print("=" * 80)

    refer_dir = "refer_data"
    images = [
        Image.open(f"{refer_dir}/A dinosaur.png").convert("RGB").resize((1024, 1024)),
        Image.open(f"{refer_dir}/breathing fire.png").convert("RGB").resize((1024, 1024)),
        Image.open(f"{refer_dir}/crystal dog.png").convert("RGB").resize((1024, 1024)),
        Image.open(f"{refer_dir}/ood_starry.png").convert("RGB").resize((1024, 1024)),
    ]
    prompt_a = "a dinosaur in texture of crystal doing breathing fire in background of Starry Night"
    prompt_b = ["a dinosaur", "breathing fire", "crystal","Starry Night"]

    out = run_visual_ti2i_gia(
        images=images,
        prompt_a=prompt_a,
        prompt_b=prompt_b,
        guidance_scale=7.5,
        gia_on=True,
    )

    os.makedirs("output_visual_gia_control_layers", exist_ok=True)
    out.save("output_visual_gia_control_layers/result.jpg")
    print("\n✅ Saved to output_visual_gia_control_layers/result.jpg")

    grid = make_image_grid(images + [out], rows=1, cols=len(images) + 1)
    grid.save("output_visual_gia_control_layers/comparison.jpg")
    print("✅ Comparison saved to output_visual_gia_control_layers/comparison.jpg")

    # os.makedirs("output_visual_gia", exist_ok=True)
    # out.save("output_visual_gia/result.jpg")
    # print("\n✅ Saved to output_visual_gia/result.jpg")

    # grid = make_image_grid(images + [out], rows=1, cols=len(images) + 1)
    # grid.save("output_visual_gia/comparison.jpg")
    # print("✅ Comparison saved to output_visual_gia/comparison.jpg")

