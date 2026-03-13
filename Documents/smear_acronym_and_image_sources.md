# SMEAR: viết tắt + nguồn ảnh cho slide

## SMEAR viết tắt của gì?

- **Trong paper gốc (MoE):** **S**oft **M**erging of **E**xperts with **A**daptive **R**outing  
  (Muqeeth et al., arxiv 2306.03745)
- **Trong code của bạn:** Dùng ý “soft merge” (gộp mềm theo weight g_r) thay WTA — không phải MoE nhưng cùng tư tưởng: không chọn 1 winner rồi mask, mà blend theo weight.

Trên slide có thể ghi: **SMEAR = Soft Merging (with) Adaptive Routing** và cước chú “(soft merge nhiều ref, theo tư tưởng SMEAR-MoE)”.

---

## Nguồn ảnh trên mạng để slide đẹp

1. **Figure trong paper SMEAR-MoE (soft merge / routing):**  
   PDF: https://arxiv.org/pdf/2306.03745  
   Mở PDF → phần có figure (mô hình soft merging, router) → chụp màn hình hoặc export ảnh. Dùng cho slide “cơ chế SMEAR” hoặc “soft merge”.

2. **Ảnh minh họa “mixture of experts” hoặc “soft routing”:**  
   Tìm Google Image: `mixture of experts MoE diagram`, `soft routing neural network figure`  
   Một số bài có sơ đồ router + nhiều nhánh gộp lại → gần với ý “blend theo weight”.

3. **Ảnh attention / softmax:**  
   Tìm: `attention mechanism softmax diagram`, `multi-head attention weighted sum`  
   Dùng cho slide “score → softmax → weight” nếu cần minh họa bước softmax.

4. **So sánh hard vs soft (nếu có):**  
   Tìm: `hard attention vs soft attention`, `argmax vs softmax routing`  
   Có thể có figure so sánh 1-winner vs weighted combination.

Lưu ý: Figure từ paper thì ghi nguồn (arxiv 2306.03745) khi đưa vào slide.
