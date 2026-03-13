---
marp: true
theme: default
paginate: true
---

# WTA vs SMEAR
Multi-reference attention: Winner Take All và soft merge

**SMEAR** = Soft Merging (with) Adaptive Routing (gốc: paper MoE, arxiv 2306.03745). Trong code: soft merge (blend theo weight g_r) thay WTA.

---

## Điểm yếu của WTA

- **Hard winner:** Mỗi token chỉ 1 ref (winner), các ref khác bị mask → mất thông tin.
- **Không blend:** Nhiều ref cùng liên quan (object + texture) nhưng WTA chỉ giữ 1 ref.
- **Nhạy score:** winner = argmax(score) → thay đổi nhỏ có thể đổi winner.
- **Không điều chỉnh theo vai trò:** Mọi ref cạnh tranh như nhau.

**Tóm:** WTA = hard mask (mỗi token chỉ 1 ref).

---

## Tại sao cần SMEAR

- **Mọi ref đóng góp:** Soft weight thay vì chọn 1 winner rồi mask hết.
- **Blend nhiều ref:** Token vừa “nhìn” ref 1 vừa “nhìn” ref 2 theo tỉ lệ.
- **Điều chỉnh ưu tiên:** role_weight để tăng/giảm ảnh hưởng từng ref.
- **Ổn định hơn:** Softmax(score/τ) thay argmax.

**Tóm:** Cần soft merge (blend theo weight) → SMEAR.

---

## SMEAR = Soft Merging (Adaptive Routing)

Gốc: **Soft Merging of Experts with Adaptive Routing** (arxiv 2306.03745). Ở đây: soft merge nhiều ref (weight g_r) thay hard winner.

---

## Cơ chế SMEAR (theo code)

- **Score từng ref:** `score_r = mean(Q_main @ K_ref_r^T) × role_weight[r]`
- **Router:** `g = softmax([score_1, score_2, ...] / τ)`
- **Merge:** `K_merged = Σ_r g_r · K_ref_r`, `V_merged = Σ_r g_r · V_ref_r`
- **Một SDPA:** Main dùng `[K_main, K_merged]`, không attn_mask.

---

## Diagram

![WTA vs SMEAR](../../assets/wta_vs_smear_diagram.png)

---

## So sánh

| | WTA | SMEAR |
|---|-----|-------|
| Chọn ref | argmax → 1 winner | softmax → weight g_r |
| Mask | Có (chỉ 1 ref) | Không (blend) |
| Output | K,V của winner | K_merged, V_merged |
