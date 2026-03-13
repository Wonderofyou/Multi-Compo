# Nội dung slide SMEAR (theo code, đối chiếu với slide WTA)

Cấu trúc: **Điểm yếu của WTA → Tại sao cần SMEAR → Cơ chế SMEAR thực (theo code)**.

---

## Phần 1 — Điểm yếu của WTA

- **Chọn cứng (hard winner):** Mỗi token i chỉ được chọn **một** ref (winner). Các ref khác bị **mask hẳn** → mất hết thông tin từ ref không thắng.
- **Không blend:** Nhiều ref có thể **cùng liên quan** đến token i (vd vừa object vừa texture), nhưng WTA chỉ giữ 1 ref → dễ mất chi tiết, méo hoặc không hài hòa.
- **Nhạy score:** winner(i) = argmax(score(i,j)); nếu score gần nhau thì thay đổi nhỏ có thể đổi winner → không ổn định.
- **Không điều chỉnh theo vai trò:** Mọi ref cạnh tranh bình đẳng; không có cách “ưu tiên” ref background hay ref texture (trừ khi hack qua wta_weight riêng).

**Tóm 1 câu:** WTA = **hard attention mask** (mỗi token chỉ 1 ref) → mất thông tin từ ref không thắng, không blend được nhiều ref.

---

## Phần 2 — Tại sao cần SMEAR

- **Cho phép mọi ref đóng góp:** Thay vì chọn 1 winner rồi mask hết, cần cơ chế **soft**: mỗi ref đóng góp theo một **trọng số** (weight), tổng = 1.
- **Blend nhiều ref:** Token i có thể vừa “nhìn” ref 1 (object), vừa “nhìn” ref 2 (texture) theo tỉ lệ → ảnh hài hòa hơn, ít mất chi tiết.
- **Điều chỉnh được ưu tiên:** Dùng **role_weight** để tăng/giảm ảnh hưởng từng ref (vd ref background, ref texture) mà không cần hard mask.
- **Ổn định hơn:** Softmax(score/τ) → weight thay đổi mượt theo score, không nhảy cóc như argmax.

**Tóm 1 câu:** Cần **soft merge** (blend theo weight) thay vì hard winner → SMEAR.

---

## Phần 3 — Cơ chế SMEAR (theo code paper)

### 3.1 Q, K, V (giống WTA đến bước có nhiều ref)

- **Q (Query):** `Q = [Qi_main, Qp_main]` (main branch).
- **K (Key):** Main + từng ref: `K = [Ki_main, Kp_main || Ki_ref_1, Kp_ref_1 || Ki_ref_2, Kp_ref_2 || ...]`.
- **V (Value):** Tương ứng: `V = [Vi_main, Vp_main || Vi_ref_1, Vp_ref_1 || Vi_ref_2, Vp_ref_2 || ...]`.

(Sau bước VTS/percentile, mỗi ref đã có bộ K_ref_r, V_ref_r đã chọn top-k token.)

### 3.2 Tính score cho từng ref (theo code)

- Với mỗi ref j:
  - `attn_scores_j = Q_main @ K_ref_j^T` (ma trận attention main_query → ref j).
  - `score_j = mean(attn_scores_j) * role_weight[j]`.
- Gom: `refer_score = [score_1, score_2, ...]` (một số scalar cho mỗi ref).

**Ý nghĩa:** score_j = độ “liên quan” trung bình giữa main query và ref j, nhân thêm role_weight để ưu tiên ref nào cần mạnh hơn.

### 3.3 Tính weight (router) và merge (theo code)

- **Router (weight mỗi ref):**  
  `g = softmax(refer_score / τ)`  
  với τ = temperature (hyperparameter).  
  → `g = [g_1, g_2, ...]`, tổng g_1 + g_2 + ... = 1.

- **Merge (gộp K, V của các ref):**  
  `K_merged = Σ_r g_r * K_ref_r`  
  `V_merged = Σ_r g_r * V_ref_r`

- **Main branch dùng 1 SDPA:**  
  `K_main = [Ki_main, Kp_main || K_merged]`  
  `V_main = [Vi_main, Vp_main || V_merged]`  
  → **Một** attention, **không** tạo attn_mask loại bỏ ref (khác WTA).

### 3.4 (Tuỳ chọn) Ref background tách riêng

- Trong code: nếu đặt `ref_background_idx = r_bg`, ref r_bg **không** gộp vào K_merged mà **concat riêng** vào cuối:  
  `K_main = [..., K_merged_fg, K_ref_bg]`,  
  để main luôn “thấy” nền dù g_bg trong softmax nhỏ.

### 3.5 Bảng minh họa (đối chiếu với slide WTA)

|        | ref 1   | ref 2   | ... |
|--------|---------|---------|-----|
| token 1 | score(t1,r1) | score(t1,r2) | ... |
| token 2 | score(t2,r1) | score(t2,r2) | ... |

- **WTA:** với mỗi hàng i, chọn winner(i) = argmax_j score(ti, rj) → **mask**: token i chỉ attend ref winner(i).
- **SMEAR:**  
  - Bước 1: `score_r = mean(attn_scores over tokens & ref_r) * role_weight[r]` → **một số** cho mỗi ref (không theo từng token).  
  - Bước 2: `g = softmax([score_1, score_2, ...] / τ)`.  
  - Bước 3: `K_merged = g_1*K_ref_1 + g_2*K_ref_2 + ...`, rồi main attend vào `[K_main, K_merged]` (và nếu có ref_background_idx thì concat thêm K_ref_bg).  
  → **Không mask**: mỗi token đều thấy **tổ hợp** tất cả ref qua K_merged, V_merged.

---

## Gợi ý bố cục slide (3 phần)

1. **Slide “Điểm yếu WTA”**  
   - Hard winner → mất thông tin ref không thắng.  
   - Không blend, nhạy argmax, không role_weight.  
   - 1–2 câu tóm + có thể hình minh họa mask (mỗi token chỉ 1 ô).

2. **Slide “Tại sao cần SMEAR”**  
   - Soft merge để mọi ref đóng góp.  
   - Blend nhiều ref, role_weight, ổn định hơn.  
   - 1 câu: “Cần soft merge (blend theo weight) → SMEAR”.

3. **Slide “Cơ chế SMEAR (theo code)”**  
   - Q, K, V (giống WTA, nhắc K_merged thay vì concat từng K_ref).  
   - Công thức: `score_r = mean(Q_main @ K_ref_r^T) * role_weight[r]`; `g = softmax(refer_score/τ)`; `K_merged = Σ g_r K_ref_r`, `V_merged = Σ g_r V_ref_r`.  
   - Một SDPA với `[K_main, K_merged]`, không attn_mask.  
   - (Tuỳ) ref_background_idx concat riêng.  
   - Bảng so sánh: cùng bảng score(ti, rj), nhưng bên WTA là argmax + mask, bên SMEAR là mean → g → merge.

Nếu bạn gửi thêm slide WTA (ảnh hoặc text), có thể chỉnh lại cho sát từng dòng chữ / ký hiệu trong slide đó.
