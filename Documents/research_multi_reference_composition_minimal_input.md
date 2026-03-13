# Research: Giải pháp multi-reference composition với input tối thiểu (ngoài code hiện tại)

Tổng hợp các hướng nghiên cứu **bên ngoài codebase** để: (1) input đơn giản như Composer (ảnh + label/ít prompt), (2) chất lượng composition tốt. Có thể tham khảo để cải tiến pipeline hoặc so sánh.

---

## 1. IP-Composer (CLIP subspace + LLM, training-free)

**Nguồn:** [IP-Composer: Semantic Composition of Visual Concepts](https://arxiv.org/abs/2502.13951) (2025), [ip-composer.github.io](https://ip-composer.github.io/IP-Composer/).

**Input:** N ảnh + **mô tả ngắn concept cần lấy từ mỗi ảnh** (có thể chỉ 1 từ/cụm như "Fur", "Lighting"). Prompt tổng optional.

**Cách làm (không phụ thuộc code của bạn):**
- **Bước 1 – Concept subspace:** Với mỗi concept (label, vd. "fur"), dùng **LLM** sinh nhiều câu mô tả biến thể (vd. 150–500 câu). Encode bằng **CLIP text** → matrix embedding → **SVD** → lấy top-r singular vectors → **projection matrix P_c** cho concept đó.
- **Bước 2 – Composite embedding:** Với ảnh reference và K ảnh concept:  
  `e_comp = e_ref - Σ P_ck(e_ref) + Σ P_ck(e_ck)`  
  Tức: bỏ phần “concept k” trong ref, thay bằng projection ảnh concept k lên subspace k.
- **Bước 3 – Generation:** Đưa **e_comp** vào **IP-Adapter** (SDXL), không sửa DiT/attention trong diffusion.

**Ý nghĩa cho bài của bạn:**
- **Label ngắn ("Fur", "Lighting")** → mở rộng thành **nhiều câu** (LLM) → **CLIP subspace** → concept ổn định, ít đa nghĩa.
- Có thể áp dụng ý tưởng: **offline** build subspace cho từng label (Fur, Lighting, Flowers, Reference); **online** chỉ cần ảnh + label → project ảnh lên subspace tương ứng → composite embedding. Không cần prompt_a, prompt_b dài.
- **Hạn chế:** IP-Composer dùng CLIP + IP-Adapter (SDXL), không phải MMDiT/SD3; muốn dùng cho pipeline SD3 thì cần thiết kế lại (composite embedding đưa vào đâu trong SD3).

---

## 2. LAMIC (Group Isolation Attention + Region-Modulated Attention, MMDiT)

**Nguồn:** [LAMIC: Layout-Aware Multi-Image Composition](https://arxiv.org/abs/2508.00477), [GitHub Suchenl/LAMIC](https://github.com/Suchenl/LAMIC).

**Input:** N ảnh reference; **layout** (bbox hoặc mask từng vùng). Training-free, plug-and-play trên MMDiT (Flux.1 Kontext).

**Cách làm:**
- **Group Isolation Attention (GIA):** Tách entity theo từng ref → giảm nhiễu giữa các subject (entity disentanglement).
- **Region-Modulated Attention (RMA):** Điều khiển attention theo vùng layout → ref nào ảnh hưởng vùng nào (layout-aware).
- Đánh giá: **Inclusion Ratio, Fill Ratio** (layout), **Background Similarity**; SOTA trên multi-reference, giữ identity và background tốt.

**Ý nghĩa cho bài của bạn:**
- **Không cần prompt dài:** Control chủ yếu bằng **ảnh + layout**. Có thể coi “label” (Fur, Lighting, Flowers) như gợi ý role → map vào layout (vd. Fur = vùng object, Lighting = toàn ảnh, Flowers = vùng background).
- **GIA:** Ý tưởng tách ref theo group tương tự Unravel nhưng ở tầng attention (isolation), có thể tham khảo cho cách tách ref trong MMDiT.
- **RMA:** Nếu có layout (mask/bbox), có thể inject ref theo vùng thay vì chỉ theo block set (spatial/color/texture).

---

## 3. Griffin (Reference + layout: bbox / mask)

**Nguồn:** [Griffin: Generative Reference and Layout Guided Image Composition](https://arxiv.org/html/2509.23643v1) (2025).

**Input:** N ảnh (1 ảnh per reference) + **layout**: bounding box hoặc **pixel mask** cho từng phần. Không bắt buộc text prompt dài.

**Cách làm:**
- Content từ **reference images**, vị trí từ **layout** (bbox/mask).
- Training-free; identity preservation, object/part-level composition; một ảnh cho mỗi ref.

**Ý nghĩa cho bài của bạn:**
- Input “chỉ ảnh + gợi ý vị trí” (layout) gần với “ảnh + label”: label có thể map thành **vùng** (Fur = mask object, Lighting = không mask, Flowers = mask background).
- Nếu không có layout thật, có thể **ước lượng layout** từ label (vd. “Reference” = toàn ảnh, “Flowers” = vùng dưới) bằng segmentation hoặc heuristic.

---

## 4. CareCom (Calibrated reference features, multi-foreground)

**Nguồn:** [CareCom: Generative Image Composition with Calibrated Reference Features](https://arxiv.org/html/2511.11060v1).

**Input:** N ảnh foreground + 1 background; có thể kèm text.

**Cách làm:**
- **Global Reference Feature Calibration (GRFC):** Cross-attention để align **global** feature ref với background.
- **Local Reference Feature Calibration (LRFC):** Calibrate **local/patch** feature để giữ chi tiết nhưng tương thích background.
- Feature đã calibrate được inject vào decoder (UNet); có thể dùng thêm Foreground Object Search để tìm ref phù hợp.

**Ý nghĩa cho bài của bạn:**
- **Calibration** thay vì concat đơn giản: ref feature được chỉnh cho **tương thích với context** (background / ref khác). Có thể áp dụng ý tưởng: trước khi inject K,V ref vào attention, calibrate (align/reweight) với main hoặc với từng ref khác.
- Hướng “compatible với background” phù hợp khi input đơn giản: ít prompt → càng cần feature ref “hòa” với nhau.

---

## 5. MultiRef (Benchmark + đánh giá)

**Nguồn:** [MultiRef](https://multiref.github.io/), [arxiv 2508.06905](https://arxiv.org/pdf/2508.06905), ACM Multimedia 2025.

**Nội dung:**
- **MultiRef-Bench:** 990 synthetic + 1k real-world samples; 10 loại reference, 33 combination.
- **Dataset 38k** ảnh chất lượng cao.
- Kết luận: model tốt nhất (OmniGen) ~66.6% (synthetic), 79% (real); composition phức tạp vẫn rất khó; LLM+diffusion chất lượng ảnh tốt nhưng kém consistency với source.

**Ý nghĩa cho bài của bạn:**
- Để **đánh giá** method (kể cả khi input đơn giản): dùng MultiRef-Bench hoặc protocol tương tự; so sánh với OmniGen, LAMIC, IP-Composer.
- Biết **giới hạn** của bài toán: multi-reference với input ít vẫn là open problem → kỳ vọng chất lượng cần đặt hợp lý, và cải tiến (subspace, calibration, layout) là cần thiết.

---

## 6. CompSlider (Attribute sliders, disentangle)

**Nguồn:** [CompSlider: Compositional Slider for Disentangled Multiple-Attribute Image Generation](https://arxiv.org/html/2509.01028v2), ICCV 2025.

**Input:** Ảnh/prior + **slider** cho từng attribute (lighting, texture, …); không cần prompt dài cho từng attribute.

**Cách làm:**
- Disentangle nhiều attribute trong latent; slider = hướng trong không gian latent; không train adapter riêng từng attribute.
- Có thể mở rộng sang video.

**Ý nghĩa cho bài của bạn:**
- **Label (Fur, Lighting, Flowers)** có thể xem như **attribute**; mỗi ref = một “instance” của attribute. Có thể tham khảo: học hoặc định nghĩa **direction** cho từng attribute trong space (CLIP hoặc diffusion), rồi “blend” theo ref (ảnh) thay vì chỉ text.
- Hướng compositional slider gần với “role_weight” nhưng có cơ sở disentangle rõ hơn.

---

## 7. FreeCompose (Zero-shot, boundary / density)

**Nguồn:** [FreeCompose](https://arxiv.org/abs/2407.04947) (2024).

**Cách làm:** Zero-shot composition từ nhiều ảnh; vùng copy-paste boundary = low-density trong denoising → optimize về high-density; có thể dùng mask-guided loss.

**Ý nghĩa:** Gợi ý cách **tách vùng** (boundary, density) khi không có layout rõ; có thể kết hợp với “label” = loại vùng (foreground/background/texture).

---

## 8. CLIP subspace / SVD (nền tảng IP-Composer)

**Nguồn:** IP-Composer; [Gandelsman et al.](https://arxiv.org/abs/2406.06149) – CLIP attention heads span semantic subspaces.

**Ý tưởng chung:**
- Nhiều câu mô tả concept → CLIP encode → **SVD** → subspace (top-r vectors).
- Project ảnh lên subspace → “chỉ thành phần concept”; thay/thêm vào embedding ref → composite.

**Áp dụng cho label ngắn:**
- **Offline:** Với mỗi label (Fur, Lighting, Flowers, Reference), build sẵn **danh sách câu** (từ LLM hoặc template) → SVD → lưu projection matrix hoặc basis.
- **Online:** User chỉ cần ảnh + label; mỗi ảnh encode CLIP → project lên subspace của label tương ứng → composite (công thức IP-Composer). **Không cần** prompt_a, không cần prompt_b dài.

---

## 9. Tổng hợp hướng “input đơn giản + chất lượng tốt”

| Hướng | Cách làm (tóm tắt) | Input | Áp dụng cho pipeline của bạn |
|-------|---------------------|-------|------------------------------|
| **CLIP subspace (IP-Composer)** | LLM sinh nhiều câu → SVD → P_c; e_comp = e_ref - Σ P_ck(e_ref) + Σ P_ck(e_ck) | Ảnh + label/concept ngắn | Build subspace per label; composite embedding; cần tích hợp vào SD3 (CLIP→SD3 hoặc dùng làm conditioning). |
| **Entity/layout isolation (LAMIC)** | GIA + RMA trên MMDiT | Ảnh + layout (bbox/mask) | Tham khảo GIA để tách ref; RMA nếu có layout; có thể map label → role → block hoặc region. |
| **Layout từ label (Griffin-style)** | Content từ ref, placement từ layout | Ảnh + layout | Label → ước lượng layout (heuristic/seg) → control vùng inject. |
| **Feature calibration (CareCom)** | GRFC + LRFC: align ref feature với context | N ref + background | Calibrate K,V ref trước khi inject (cross-attention với main/context). |
| **Attribute direction (CompSlider-style)** | Disentangle attribute; slider = direction | Ảnh + attribute | Label = attribute; ref = instance; có thể định nghĩa direction cho Fur/Lighting/Flowers. |
| **Benchmark (MultiRef)** | Đo consistency, quality, layout | - | Đánh giá method với input tối thiểu (ảnh + label) trên MultiRef-Bench. |

---

## 10. Gợi ý thứ tự thử (không bó trong code hiện tại)

1. **CLIP subspace cho label (IP-Composer-style)**  
   Offline: Fur/Lighting/Flowers/Reference → nhiều câu → SVD → P_c.  
   Online: ảnh + label → project từng ảnh lên subspace → composite. Có thể dùng composite này làm conditioning (text embedding hoặc image embedding) cho SD3, hoặc nghiên cứu IP-Adapter cho SD3.

2. **Calibration ref feature (CareCom-style)**  
   Trước khi inject ref vào attention: cross-attend ref với main (hoặc với “context” gộp) → chỉnh K,V ref cho tương thích. Có thể implement trong processor hiện tại (bước trước WTA/SMEAR).

3. **Layout từ label (Griffin/LAMIC)**  
   Nếu chấp nhận thêm **layout** (mask/bbox): label → vùng (Fur = object mask, Flowers = background mask) → inject ref theo vùng (RMA-style) hoặc reweight attention theo vùng.

4. **Đánh giá trên MultiRef**  
   Chạy pipeline (với input ảnh + label, đã cải tiến) trên MultiRef-Bench hoặc protocol tương tự để so sánh với SOTA và điều chỉnh hướng.

---

## 11. Base model: so sánh & hướng đổi model (có thể đổi base model)

Research thêm với giả định **có thể đổi base model** (không bó SD3.5). Các lựa chọn chính cho multi-reference composition:

---

### 11.1 FLUX.2 (Black Forest Labs, 11/2025)

**Đặc điểm:**
- **Native multi-reference:** Đến **10 ảnh** cùng lúc (playground) / 8 qua API; tham chiếu bằng index (image 1, 2, …) hoặc mô tả trong prompt.
- **Kiến trúc:** Multi-modal transformer, **separate attention pathway** cho từng ảnh → ref không bị trộn thành một embedding trung bình, từng ref được xử lý riêng.
- **Thông số:** 32B (FLUX.2 [dev] open-weight); [pro]/[flex]/[klein] có variant nhẹ hơn.
- **Use case:** Character consistency, product mockup, style/lighting từ nhiều ref, kết hợp element từ nhiều ảnh.

**Ưu điểm cho composition:** Multi-ref là tính năng gốc, không cần hack pipeline; có thể dùng prompt dạng "image 1 (product) like image 2 (pose) with lighting from image 3".  
**Nhược điểm:** 32B (dev), nặng; API/playground có giới hạn; cần kiểm tra license & open weight.

**Nguồn:** [bfl.ai FLUX.2](https://bfl.ai/models/flux-2), [Together AI FLUX.2](https://www.together.ai/blog/flux-2-multi-reference-image-generation-now-available-on-together-ai), [Hugging Face diffusers FLUX2](https://huggingface.co/docs/diffusers/main/api/pipelines/flux2).

---

### 11.2 FLUX.1 Kontext (12B, MMDiT-style)

**Đặc điểm:**
- **In-context multi-image:** Image + text concat thành **một sequence**; transformer flow match trong latent space; hỗ trợ nhiều ảnh context.
- **Kiến trúc:** Double stream (image vs context) + single stream (concat); 38 block single stream; 3D RoPE (t=0 target, t=i context ref).
- **Training:** Rectified flow, p(x|y,c) với y = context image(s), c = language.
- **Open:** [FLUX.1-Kontext-dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) trên Hugging Face.

**Ưu điểm:** Multi-image là **native** (sequence concat); LAMIC dùng Kontext làm base → training-free GIA+RMA plug-and-play; 12B nhẹ hơn FLUX.2.  
**Nhược điểm:** Khác SD3.5 (flow matching vs diffusion, architecture khác) → port pipeline (VTS, Unravel) sang Kontext cần refactor.

**Nguồn:** [FLUX.1 Kontext arxiv](https://arxiv.org/html/2506.15742v2), [emergentmind](https://www.emergentmind.com/topics/flux-1-kontext).

---

### 11.3 SD3.5 (MMDiT, 8.1B) – base hiện tại của bạn

**Đặc điểm:** MMDiT, 3 text encoder (CLIP-L, CLIP-G, T5 XXL); không có native multi-ref; pipeline hiện tại = custom (batch [main, ref1, …], VTS, WTA/SMEAR, Unravel).

**Ưu điểm:** Đã có sẵn pipeline; 8.1B; mạnh stylization, màu sắc.  
**Nhược điểm:** Multi-ref phải tự implement; so với FLUX.2/Kontext thì thiếu native multi-image.

---

### 11.4 SDXL + IP-Adapter (base của IP-Composer)

**Đặc điểm:** IP-Composer dùng **SDXL** + IP-Adapter; CLIP embedding (image) đưa vào IP-Adapter; composite embedding = CLIP subspace (project ảnh lên subspace rồi stitch).

**Ưu điểm:** Ecosystem IP-Adapter chín (SDXL, FLUX, SD3.5); IP-Composer code & idea có sẵn; nếu đổi sang SDXL có thể **dùng lại gần nguyên** pipeline IP-Composer (subspace + composite → IP-Adapter).  
**Nhược điểm:** SDXL cũ hơn SD3/FLUX; chất lượng so với FLUX.2/Kontext tùy benchmark.

---

### 11.5 OmniGen, Show-o (đánh giá trong MultiRef)

**MultiRef benchmark:** OmniGen đạt cao nhất trong unified model (66.6% synthetic, 79% real); Show-o = unified multimodal understanding + generation. Cả hai đều **khó với multi-reference** phức tạp (benchmark 10 ref types, 33 combinations).

**Ý nghĩa:** Có thể thử OmniGen/Show-o nếu cần so sánh hoặc dùng làm base, nhưng không phải thiết kế riêng cho “ảnh + label” composition; đổi sang cần kiểm tra API/weights và cách đưa multi-ref vào.

---

### 11.6 So sánh nhanh & gợi ý đổi base

| Base model       | Multi-ref native | Param | Open weight | Phù hợp "ảnh + label" | Ghi chú |
|------------------|------------------|-------|-------------|------------------------|---------|
| **FLUX.2**       | Có (10 ref)      | 32B   | [dev] có    | Rất cao                | Tốt nhất multi-ref; nặng. |
| **FLUX.1 Kontext** | Có (sequence)  | 12B   | Có          | Cao                    | LAMIC base; port pipeline. |
| **SD3.5**        | Không            | 8.1B  | Có          | Trung bình (custom)    | Base hiện tại. |
| **SDXL + IP-Adapter** | Không (IP-Adapter) | ~6.6B | Có          | Cao (IP-Composer sẵn)  | Đổi sang dễ áp subspace. |
| **OmniGen**      | Tùy model        | -     | Cần kiểm tra| Trung bình              | MultiRef SOTA; chưa rõ multi-ref API. |

**Gợi ý nếu được đổi base:**
1. **Ưu tiên multi-ref + chất lượng:** FLUX.2 (native 10 ref, separate pathway) hoặc FLUX.1 Kontext (native in-context, LAMIC + GIA/RMA).
2. **Ưu tiên “ảnh + label” + CLIP subspace:** SDXL + IP-Adapter + pipeline IP-Composer (ít đổi ý tưởng, đổi base).
3. **Giữ SD3.5:** Cải tiến trên base hiện tại (CLIP subspace, role-aware VTS, calibration); không đổi model thì vẫn có thể tiến bộ đáng kể.

---

*Tài liệu tham khảo research, không mô tả implementation trong codebase hiện tại. Có thể dùng để chọn hướng cải tiến hoặc so sánh với adapter / Composer.*
