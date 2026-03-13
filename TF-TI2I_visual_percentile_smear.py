"""
VTS Percentile + SMEAR-style merge (Option 1 thay WTA)
======================================================

Router: g_r = softmax(score_r / τ), score_r = mean(main->ref_r) * role_weight[r].
Merge: K_merged = Σ g_r K_ref_r, V_merged = Σ g_r V_ref_r. Một SDPA với [K_main, K_merged].

Lưu ý:
- Merge: ref score thấp (thường là background) bị phai trong K_merged. Cách xử lý: tăng
  role_weight cho ref background, tăng temperature, hoặc smear_on=False.
- RCM (References Contextual Masking): mask từng ref branch theo attention ref→main_context
  (Otsu). RCM cập nhật output ref từng layer → layer sau ref key/value là bản đã RCM. Nếu
  RCM quá chặt (ref background ít attend vào main context → mask nhỏ), ref background càng
  yếu qua các layer → dễ mất nền. Thử rcm_on=False hoặc control_layer_start cao hơn (vd 25)
  nếu muốn background rõ hơn.
Output: output_visual_percentile_smear/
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
from src.attn_processor_visual_percentile_smear import TI2I_JointAttnProcessor2_0_visual_percentile_smear


pipe = TI2I_StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-large",
    torch_dtype=torch.float16,
    device_map="balanced",
)


def run_visual_ti2i_percentile_smear(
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
):
    """
    VTS percentile + SMEAR-style merge (thay WTA).
    smear_on: bật merge; khi tắt thì concat đủ ref + 1 SDPA (không merge).
    temperature: τ trong softmax(score/τ). Tăng τ → g_r cân bằng hơn → background đỡ mất.
    role_weight: list weight theo ref. Ref background (vd ref cuối) nên có weight >= foreground
                 để không bị phai trong merge (vd [1,1,1,2] cho [dino, crystal, fire, background]).
    ref_background_idx: ref này KHÔNG gộp vào merge; luôn concat riêng vào key → main luôn thấy nền.
                        VD 3 = ref cuối (fantastic city). None = merge tất cả (có thể mất nền nếu g_bg nhỏ).
    scale_bg: scale cho block key/value của ref background. GIỮ <= 1.0 — nếu > 1.0, Q·K có thể tràn fp16 → NaN → output nhiễu.
    k_bg_multiplier: ref background dùng nhiều token hơn = k_eff * k_bg_multiplier (mặc định 2.0).
    rcm_on: RCM mask ref branch theo ref→main_context (Otsu). Ref bị RCM → layer sau key/value
            là bản đã mask → từ layer (control_layer_start+1) trở đi ref đó gần như mất trong merge.
            Nguyên nhân chính mất background: ref background (vd ref 3) bị RCM chặt → từ layer 16+
            k_refs_list[3] gần như zero → K_merged không có nền.
    rcm_exclude_ref_idxs: ref indices không áp RCM (giữ full representation). VD [3] = ref cuối
            (background) không RCM → background có trong merge mọi layer.
    """
    num_refer = len(images)
    if ref_background_idx is None and num_refer == 4:
        ref_background_idx = 3  # mặc định: ref 4 (background) concat riêng → luôn có nền
    if role_weight is None:
        role_weight = [1] * num_refer  # 3 refs: [1,1,1]; 4 refs: [1,1,1,2] nếu muốn boost bg
        if num_refer == 4:
            role_weight = [1, 1, 1, 2]
    if len(role_weight) < num_refer:
        role_weight = role_weight + [1] * (num_refer - len(role_weight))
    layer_count = 0

    if rcm_exclude_ref_idxs is None:
        rcm_exclude_ref_idxs = [3] if num_refer == 4 else []  # 3 refs: không exclude; 4 refs: exclude bg

    print("\n🔧 VTS Percentile + SMEAR-style merge:")
    print(f"   - p: {p}, k_min: {k_min}, k_max: {k_max}")
    print(f"   - SMEAR: {smear_on}, temperature: {temperature}, role_weight: {role_weight}")
    print(f"   - RCM: {rcm_on}, control layers: {control_layer_start}-34, exclude_ref_idxs: {rcm_exclude_ref_idxs}")
    print(f"   - ref_background_idx: {ref_background_idx}, scale_bg: {scale_bg}, k_bg_multiplier: {k_bg_multiplier}\n")

    def iter_net(net):
        nonlocal layer_count
        for child in net.children():
            if "Attention" in child.__class__.__name__:
                child.processor = TI2I_JointAttnProcessor2_0_visual_percentile_smear(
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
    print("VTS Percentile + SMEAR-style merge (Option 1 thay WTA)")
    print("=" * 80)

    # Input: 6 refs = 2 object + 2 action + 1 effect + 1 background (no human)
    refer_dir = "refer_data"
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

    print(f"\n📝 Prompt: {prompt_a}")
    print(f"🖼️  References: {len(images)} (2 obj, 2 action, 1 effect, 1 bg)\n")

    out = run_visual_ti2i_percentile_smear(
        images=images,
        prompt_a=prompt_a,
        prompt_b=prompt_b,
        guidance_scale=7.5,
        p=0.15,
        k_min=128,
        k_max=512,
        temperature=1.0,
        role_weight=[1, 1, 1, 1, 1, 2],
        ref_background_idx=5,
        rcm_exclude_ref_idxs=[5],
        scale_bg=1.0,
        k_bg_multiplier=2.0,
    )

    out_dir = "output_visual_percentile_smear"
    os.makedirs(out_dir, exist_ok=True)
    out.save(f"{out_dir}/result.jpg")
    print("\n" + "=" * 80)
    print(f"✅ Saved to {out_dir}/result.jpg")
    print("=" * 80)

    grid_images = images + [out]
    grid = make_image_grid(grid_images, rows=1, cols=len(grid_images))
    grid.save(f"{out_dir}/comparison.jpg")
    print(f"✅ Comparison saved to {out_dir}/comparison.jpg")
