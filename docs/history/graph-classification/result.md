> **History note (added 1 Dec 2026).** This folder records the first design of the account graph (E7), written in
> Vietnamese while it was built. It is kept as a record, not as a description of the product. The product uses the
> one-step rule in `e7/one_step.py` (M4); the personalised PageRank (PPR) flow described here only orders the staff
> view. A review found that the one-step rule, given the same rarity weight and threshold as PPR, warns about as many
> sessions (EXPERIMENTS.md, E7). The generator and the benchmark are in the archive (`e7/README.md`, steps 1 and 5);
> with scikit-learn 1.5.1 and networkx 3.3, 252 of the 253 table cells of `result.md` come out again; with the
> versions the archive pins (scikit-learn 1.9.1, networkx 3.7) the customer-flow tables are equal and the rows that
> use scikit-learn models or Louvain communities differ (217 of 253; EXPERIMENTS.md, E7). The paths these files name
> (`data/E7_ver2/`, `experiments/E7_ver2/`) are the first design's own; the commands in `e7/README.md` write to
> `data/E7/` and `data/E7_eval/`.

# Kết quả thí nghiệm E7 (`E7_ver2`) & Chốt phương pháp

Báo cáo tổng hợp từ **11 kịch bản** `e7-synth-v2` (8.000 tài khoản / kịch bản, 90 ngày, hiệu chuẩn hoàn toàn bằng nhãn nhân viên D56–70 — **không chạm `gt_*`**). Số liệu đầy đủ từng kịch bản nằm tại `experiments/E7_ver2/report.md` và `experiments/E7_ver2/results.json`.

> **Ranh giới trung thực:** Toàn bộ số liệu dưới đây đo trên **bộ dữ liệu giả lập 90 ngày có kiểm soát (`data/E7_ver2/`)**, nhằm kiểm chứng cơ chế vận hành, khả năng lọc siêu nút/hub ẩn, sức chống chịu trước nhiễu AI và sai sót nhân viên — **không phải** độ chính xác trên giao dịch ngân hàng thật.

---

## 1. Chốt nhanh: Phương pháp tốt nhất cho từng luồng

1. **Luồng tự động chuyển tài khoản mới sang VÀNG (bật cảnh báo + mở chat ngay cho khách) → Chốt `Fading-Ink PPR` chỉ lan từ tem đỏ (`flow_ppr_balanced` / `flow_ppr_strict`):**
   - Trên trung bình 10 kịch bản (`base, s1–s9`): **`flow_ppr_balanced`** chặn **93,1%** phiên lừa đảo (tăng **+30,4 điểm %** so với không có M4 là **62,7%**), gần sát quy tắc 1 bước (`95,1%`) nhưng **giảm cảnh báo nhầm phiên thường hơn 3,4 lần** (từ **9,15%** xuống **2,66%**).
   - Đặc biệt ở kịch bản rò nhiều SĐT nạn nhân (`s2_high_heterophily`), luật 1 bước báo nhầm tới **22,8%** (521 phiên khách vô tội), còn **`flow_ppr_balanced`** kéo xuống chỉ còn **1,9%** (giảm **12 lần**) mà vẫn chặn **94,5%** phiên lừa!
   - Trên tập giữ kín **`holdout_mixed`**: **`flow_ppr_balanced`** chặn **93,0%** / báo nhầm **1,94%**; **`flow_ppr_strict`** chặn **85,9%** / báo nhầm chỉ **0,90%**.
   - **Tích hợp thực tế:** đã triển khai trực tiếp trong [`e7/service.py`](../../e7/service.py) và [`app/main.py`](../../app/main.py) (cấu hình chuẩn `hub_degree_cap=45`, `rarity_power=2.0`, `ppr_alpha=0.70`, `flag_threshold=0.20`).
2. **Luồng chấm điểm rủi ro tài khoản hỗ trợ nhân viên → Chốt `g3_hybrid_cs`:**
   - Đứng đầu trên toàn bộ 11 kịch bản: trung bình 10 kịch bản đạt **PR-AUC = `0.988`** *(thấp nhất vẫn `0.979` ở `s9_staff_errors` dù nhân viên gán sai đỏ 15% & gỡ nhầm 20%!)*, **Recall@FPR≤1% = `97,1%`**, **Bắt oan Shop = `0,11%`**.
   - Trên **`holdout_mixed`**: **PR-AUC = `0.996`**, **P@20 & P@50 = `100%`**, **Recall@FPR≤1% = `96,4%`**, **Bắt oan Shop = `0,00%`**.
3. **Luồng gom & phân loại cụm cho `/staff/clusters` → Chốt `g4_louvain_wl`:**
   - Giải quyết triệt để lỗi Union-Find dính khối khổng lồ (~3.666 TK ở `g4_naive_uf_count` và vẫn ~2.726 TK dù đã lọc hub ở `g4_hubcut_uf_ppr`) → **Louvain** đưa cụm lớn nhất về ~**103 TK**, độ tinh khiết **98,4%**.
   - Đạt **Cluster PR-AUC = `0.976`** trên `base`, trung bình 10 kịch bản **`0.746`**, và **`1.000`** (P@10 = 100%, bắt cụm mới = 100%) trên **`holdout_mixed`**.
4. **Luồng sắp xếp hàng đợi nhân viên (Ngày 56–90):**
   - Mọi mô hình (`g1b_ppr`, `g3_tabular`, `g3_hybrid_cs`, `g4_louvain_wl`) đều đẩy **độ chính xác mỗi ca duyệt lên `99,4%–99,6%`** (so với `97,2%` mặc định) và tăng **cảnh báo ĐỎ trực tiếp khi khách nhập STK gấp 5–8 lần** (`4,1%–7,4%` vs `0,9%`).
   - Để không bị dồn ca duyệt vào cùng một băng đã có tem đỏ (làm giảm độ phủ sang băng mới), **`queue_g4_louvain_wl`** và **`queue_g3_tabular`** cân bằng tốt nhất (trên `holdout_mixed`: `queue_g4_louvain_wl` đạt **100% độ chính xác duyệt**, **16 băng có tem đỏ**, chặn PPR **86,3% / 0,7%** — nhỉnh hơn cả hàng đợi mặc định **85,9% / 0,9%**).

---

## 2. Kết quả tổng hợp: Trung bình 10 kịch bản (`base, s1–s9`) vs `holdout_mixed`

### A. Chấm điểm từng tài khoản (Node-level)

| Phương pháp | TB 10 kịch bản: PR-AUC (min) | Recall@FPR≤1% | Bắt oan Shop | `holdout_mixed`: PR-AUC | Recall@FPR≤1% | Bắt oan Shop |
|---|---:|---:|---:|---:|---:|---:|
| `g0a_lookup` *(tra bảng cũ)* | 0.105 (0.049) | 0.0% | 0.00% | 0.121 | 0.0% | 0.00% |
| `g0b_union_find` *(gom cụm cũ)* | 0.148 (0.073) | 0.0% | **89.27%** | 0.163 | 0.0% | **92.93%** |
| `g0c_neighbor_count` *(1 bước thô)* | 0.295 (0.209) | 8.6% | 1.12% | 0.331 | 12.1% | 1.63% |
| `g1a_weighted_lp` | 0.489 (0.349) | 35.0% | 0.22% | 0.467 | 35.1% | 0.00% |
| `g1b_ppr` *(chỉ tem đỏ, không chat)* | 0.676 (0.538) | 56.3% | 0.17% | 0.587 | 46.7% | 0.18% |
| `g2b_linbp` | 0.960 (0.916) | 86.8% | 2.46% | 0.982 | 90.3% | 0.54% |
| `g3_tabular_only` *(bỏ đồ thị)* | 0.966 (0.941) | 93.5% | 0.06% | 0.976 | 95.2% | 0.00% |
| `g2a_label_spreading` | 0.981 (0.959) | 90.0% | 1.91% | 0.993 | 92.7% | 0.00% |
| **`g3_hybrid_cs`** *(Chat + Đồ thị + C&S)* | **0.988 (0.979)** | **97.1%** | **0.11%** | **0.996** | **96.4%** | **0.00%** |

### B. Phân loại cụm vụ việc (`/staff/clusters` — `G4`)

| Phương pháp | TB 10 kịch bản: PR-AUC | Bắt cụm mới | Độ tinh khiết | Cụm lớn nhất | `holdout_mixed`: PR-AUC | Bắt cụm mới | Cụm lớn nhất |
|---|---:|---:|---:|---:|---:|---:|---:|
| `g4_naive_uf_count` | 0.053 | 0.0% | 99.9% | **3.666 TK** | 0.000 | 0.0% | **3.838 TK** |
| `g4_hubcut_uf_ppr` | 0.002 | 0.0% | 100.0% | **2.726 TK** | 0.000 | 0.0% | **2.803 TK** |
| `g4_louvain_max_ppr` | 0.308 | 0.0% | 98.4% | **103 TK** | 0.718 | 0.0% | **95 TK** |
| **`g4_louvain_wl`** | **0.746** *(base: 0.976)* | **71.7%** | **98.4%** | **103 TK** | **1.000** | **100.0%** | **95 TK** |

### C. Luồng cảnh báo trực tiếp phiên khách hàng Ngày 71–90 *(chỉ lan từ tem ĐỎ)*

| Chính sách cảnh báo khách | TB 10 kịch bản: Chặn lừa | Băng cũ / Băng mới | Cảnh báo nhầm | `holdout_mixed`: Chặn lừa | Cảnh báo nhầm |
|---|---:|---:|---:|---:|---:|
| `flow_no_m4` *(nhãn có sẵn)* | 62.7% | 59.5% / 66.7% | 0.65% | 62.0% | 0.41% |
| `flow_onestep_cap60` *(1 bước, cap 60)* | 95.1% | 97.4% / 91.8% | **9.15%** | 94.7% | **7.53%** |
| `flow_onestep_cap25` *(1 bước, cap 25)* | 94.8% | 97.1% / 91.4% | 8.02% | 94.1% | 6.40% |
| **`flow_ppr_strict`** *(PPR chỉ tem đỏ)* | **85.7%** | 90.2% / 79.7% | **1.01%** | **85.9%** | **0.90%** |
| **`flow_ppr_balanced`** *(PPR chỉ tem đỏ)* | **93.1%** | 96.5% / 88.1% | **2.66%** | **93.0%** | **1.94%** |

### D. Mô phỏng sắp xếp hàng đợi nhân viên (Ngày 56–90 → Phiên khách Ngày 71–90)

| Thứ tự hàng đợi | TB 10 kịch bản: Chính xác duyệt | Cảnh báo ĐỎ khi nhập STK | Sau ảnh (PPR strict: Lừa / Nhầm) | `holdout_mixed`: Chính xác duyệt | Cảnh báo ĐỎ | Sau ảnh (PPR strict) |
|---|---:|---:|---:|---:|---:|---:|
| `queue_default` | 97.2% | 0.9% | 85.7% / 1.0% | 100.0% | 0.6% | 85.9% / 0.9% |
| `queue_g1b_ppr` | 99.4% | **7.4%** | 79.2% / 0.9% | 100.0% | 4.9% | 76.2% / 0.6% |
| `queue_g3_hybrid_cs` | **99.6%** | 4.8% | 80.1% / 1.0% | 100.0% | 4.2% | 77.0% / 0.9% |
| **`queue_g3_tabular`** | 99.5% | 4.5% | 84.6% / 1.0% | 97.8% | **5.3%** | 86.1% / 0.8% |
| **`queue_g4_louvain_wl`** | 99.4% | 4.1% | 83.6% / 1.0% | **100.0%** | 3.6% | **86.3% / 0.7%** |
| `queue_hybrid_ring_first` *(thử nghiệm)* | 67.3% | 2.9% | 83.0% / 0.8% | 32.6% | 2.1% | 77.8% / 0.3% |

---

## 3. So sánh chi tiết trên toàn bộ 11 kịch bản

### Node-level PR-AUC
| Phương pháp | `base` | `s1` | `s2` | `s3` | `s4` | `s5` | `s6` | `s7` | `s8` | `s9` | `holdout_mixed` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `g0a_lookup` | 0.109 | 0.112 | 0.109 | 0.113 | 0.049 | 0.112 | 0.120 | 0.109 | 0.109 | 0.109 | 0.121 |
| `g0b_union_find` | 0.156 | 0.142 | 0.144 | 0.161 | 0.073 | 0.163 | 0.172 | 0.156 | 0.156 | 0.156 | 0.163 |
| `g1b_ppr` | 0.701 | 0.699 | 0.768 | 0.694 | 0.745 | 0.657 | 0.571 | 0.538 | 0.704 | 0.683 | 0.587 |
| `g2a_label_spreading` | 0.987 | 0.987 | 0.983 | 0.959 | 0.987 | 0.990 | 0.984 | **0.996** | 0.968 | 0.971 | 0.993 |
| `g3_tabular_only` | 0.980 | 0.984 | 0.943 | 0.942 | 0.973 | 0.981 | 0.976 | 0.941 | 0.969 | 0.972 | 0.976 |
| **`g3_hybrid_cs`** | **0.998** | **0.991** | **0.981** | **0.982** | **0.997** | **0.989** | **0.997** | 0.981 | **0.990** | **0.979** | **0.996** |

### Luồng cảnh báo khách hàng D71–90 (Chặn lừa / Báo nhầm phiên thường)
| Chính sách | `base` | `s1` | `s2` | `s3` | `s4` | `s5` | `s6` | `s7` | `s8` | `s9` | `holdout_mixed` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `flow_no_m4` | 65.3 / 0.3 | 61.4 / 0.4 | 58.6 / 0.7 | 60.7 / 2.0 | 57.9 / 0.4 | 62.9 / 0.3 | 63.9 / 0.4 | 65.3 / 0.3 | 65.8 / 1.6 | 65.1 / 0.3 | 62.0 / 0.4 |
| `flow_onestep_cap60` | 95.6 / 7.0 | 97.9 / 9.1 | 96.7 / **22.8** | 95.2 / **14.7** | 95.6 / 2.6 | 96.0 / 8.0 | 91.7 / 7.0 | 90.3 / 4.0 | 95.8 / 8.5 | 96.2 / 7.9 | 94.7 / 7.5 |
| `flow_ppr_strict` | 85.9 / **0.4** | 78.8 / **0.7** | 91.7 / **0.8** | 75.7 / **2.1** | 95.6 / **1.3** | 85.0 / **0.4** | 86.9 / **0.9** | 83.0 / **1.2** | 87.6 / **1.8** | 86.8 / **0.5** | 85.9 / **0.9** |
| **`flow_ppr_balanced`** | **94.7 / 2.3** | **92.6 / 1.7** | **94.5 / 1.9** | **85.5 / 2.9** | **95.6 / 3.9** | **94.7 / 2.7** | **91.5 / 2.6** | **90.1 / 2.8** | **95.6 / 3.9** | **95.8 / 2.1** | **93.0 / 1.9** |

---

## 4. 4 phát hiện kỹ thuật quan trọng nhất trên `E7_ver2`

- **Phát hiện 1 — PPR chỉ lan từ tem đỏ vượt trội hoàn toàn luật 1 bước:**
  - Luật 1 bước bị SĐT nạn nhân lọt ảnh và hub ẩn (`chotot.com`, `tiktok.com`...) làm nổ cảnh báo nhầm lên **7%–22,8%**.
  - Trọng số phạt độ hiếm `1 / log(1 + deg)^2.0` + phân rã bước nhảy của PPR giúp hạ cảnh báo nhầm **3,4–12 lần** mà vẫn giữ tỷ lệ chặn lừa **93%** — đủ an toàn để bật chế độ **tự động chuyển tài khoản mới sang VÀNG**.
- **Phát hiện 2 — Xử lý đúng nhãn gỡ nhầm (`verified_normal`) & hàng đợi vàng là bắt buộc:**
  - Trong `E7_ver2`, vì hàng đợi vàng chứa đa số ca lừa đảo nên **58%–100%** nhãn `verified_normal` thực chất là lừa đảo bị nhân viên gỡ nhầm. Dùng `verified_normal` làm rào chắn hấp thụ `0` (thay vì lan `-1.0` sang hàng xóm) và loại nhóm chờ duyệt vàng khỏi lớp âm khi train là lý do `g3_hybrid_cs` giữ PR-AUC **0.979–0.998** kể cả ở `s9_staff_errors`.
- **Phát hiện 3 — Điểm yếu trung thực của phân loại cụm khi thiếu nhãn sạch (`s7`, `s9`):**
  - `g4_louvain_wl` đạt `0.976` (`base`) và `1.000` (`holdout_mixed`), nhưng giảm mạnh khi chỉ có 20 tem đỏ (`s7_slow_staff`: `0.314`) hoặc nhân viên gán sai đỏ 15% (`s9_staff_errors`: `0.249`).
- **Phát hiện 4 — Đánh đổi giữa độ chính xác duyệt và độ phủ băng mới ở hàng đợi nhân viên:**
  - Xếp hàng đợi thuần theo điểm rủi ro cao nhất (`queue_g1b_ppr`, `queue_g3_hybrid_cs`) nâng độ chính xác duyệt lên **~100%** và tăng cảnh báo ĐỎ trực tiếp 5–8 lần, nhưng dồn nhân viên vào các băng đã có tem đỏ. Ngược lại ép ưu tiên cụm lạ (`queue_hybrid_ring_first`) làm tụt độ chính xác duyệt trên chat nhiễu (`s3`: 22,7%). Xếp theo **`queue_g4_louvain_wl`** hoặc **`queue_g3_tabular`** giữ được cân bằng tốt nhất.

---

## 5. Ví dụ đầu ra thực tế: Tài khoản mới tự chuyển VÀNG & mở chat ngay

Khi gọi `POST /transfer/check` cho một tài khoản **mới tinh** (`999000111222`, chưa từng có trong `account_labels`) nhưng liên kết qua SĐT hiếm `0987654321` với tài khoản đã xác nhận đỏ `000123450010`:

```json
{
  "so_tk": "999000111222",
  "nhan": "dang_bi_bao_cao",
  "canh_bao": "vang",
  "tro_chuyen": "bat_luon",
  "loi_moi": null,
  "do_thi": {
    "tu_dong_chuyen_vang": true,
    "diem": 0.7,
    "trang_thai": "can_nhan_vien_xem",
    "bang_chung": [
      "Lien he 1 buoc toi STK xac nhan 000123450010 qua phone 098***321 (2 STK dung chung, bao cao [0, 1])"
    ]
  }
}
```

- Giao diện khách hàng lập tức hiện cảnh báo **VÀNG** và mở thẳng khung chat kiểm tra (dù là tài khoản mới tạo).
- Trạng thái tài khoản trong `account_labels` là `dang_bi_bao_cao` (`dat_boi="do_thi_tu_dong"`). Để chuyển sang **ĐỎ (`da_xac_nhan`)**, nhân viên vẫn cần xem cụm & bằng chứng tại `/web/staff.html` rồi bấm **Duyệt nhãn lừa đảo (Đỏ)**.
