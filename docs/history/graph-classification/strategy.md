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

# Chiến lược, Mô hình & Luồng tự động gắn nhãn vàng theo Đồ thị (E7 — bản v2)

Tài liệu này giải thích **kiến trúc 2 luồng vận hành** (bao gồm **luồng tự động chuyển tài khoản mới sang VÀNG để cảnh báo và bật chat ngay**), **các mô hình thử nghiệm**, **đầu vào/đầu ra**, và **quy trình đánh giá không chạm `gt_*`**.

---

## 1. Luồng vận hành thực tế: Tự động chuyển VÀNG, giữ quyền duyệt ĐỎ cho nhân viên

Hệ thống tách bạch ranh giới giữa **tự động hóa bảo vệ khách hàng ngay lập tức** và **quyết định xác nhận cuối của con người**:

```mermaid
flowchart LR
    A["Khách nhập STK mới / Gửi ảnh chat"] --> B["Đồ thị rủi ro (Red-only PPR + lọc hub)"]
    B -->|"Vượt ngưỡng & có đường bằng chứng tới tem ĐỎ"| C["Tự chuyển nhãn -> VÀNG (dang_bi_bao_cao, do_thi_tu_dong)"]
    C --> D["Lập tức hiện cảnh báo VÀNG + tự mở khung chat kiểm tra"]
    B -->|"Chưa đủ căn cứ / chỉ dính hub công cộng"| E["Giữ nguyên 'moi' (mời kiểm tra nhanh)"]
    D --> F["Ghi báo cáo + Gom cụm Louvain vào /staff/clusters"]
    F --> G{"Nhân viên review"}
    G -->|"Bấm Duyệt"| H["Chuyển ĐỎ (da_xac_nhan) + lan tự gắn VÀNG cho đồng bọn"]
    G -->|"Bấm Gỡ"| I["Về 'moi' (nhan_vien_go) — chặn đồ thị lan qua"]
```

### Quy tắc chi tiết đã tích hợp vào [`app/main.py`](../../app/main.py) & [`e7/service.py`](../../e7/service.py)
- **Tự động chuyển sang VÀNG (`dang_bi_bao_cao`, `dat_boi="do_thi_tu_dong"`) ở 4 thời điểm:**
  1. **`POST /transfer/check`:** ngay khi kiểm tra một tài khoản mới tạo / nhãn `moi` (dựa trên báo cáo đã có hoặc `sdt`/`link` gửi kèm). Khi chuyển sang vàng, API lưu chứng cứ vào `graph_alerts`, trả ngay `canh_bao: "vang"` và `tro_chuyen: "bat_luon"` → giao diện [`web/index.html`](../../web/index.html) **lập tức hiện banner cảnh báo vàng và mở thẳng khung chat**, không bỏ qua như tài khoản `moi` thường. Với khách hàng kiểm tra tiếp theo sau đó, `do_thi` vẫn trả đầy đủ điểm & bằng chứng đã lưu.
  2. **`POST /sessions` & `POST /sessions/{sid}/messages`:** tự động trích SĐT/link từ **cả tin nhắn chữ (`extract_clues_from_text`) lẫn ảnh chụp chat**. Nếu tin nhắn chữ chứa đầu mối trùng băng đỏ, đồ thị nâng nhãn lên vàng **trước khi chạy suy luận Bayes** (`posterior`) để câu hỏi và kết luận cập nhật tức thì; nếu ảnh chụp kích hoạt vàng, hậu nghiệm `phan_phoi` và kết luận cũng được đồng bộ lại ngay cùng banner vàng trong chat.
  3. **`POST /sessions/{sid}/decision`:** ngay khi lưu báo cáo mới, các tài khoản `moi` khác vừa liên thông với tem đỏ cũng được tự động chuyển sang vàng.
  4. **`POST /staff/accounts/{so_tk}/label` (`duyet` / `go`):** khi nhân viên duyệt 1 tài khoản lên **ĐỎ**, đồ thị tự gắn **VÀNG** cho đồng bọn `moi` liên quan. Ngược lại, khi nhân viên bấm **Gỡ (`go`)**, hệ thống tự chạy `reconcile_auto_yellow_accounts` để **thu hồi tự động** các tài khoản `do_thi_tu_dong` chỉ bám duy nhất vào tem đỏ vừa bị gỡ (tránh oan dây chuyền).
- **5 chốt an toàn thực tiễn bắt buộc:**
  1. **Chỉ lan từ tem ĐỎ (`da_xac_nhan`):** không bao giờ tự lan từ tem vàng sang vàng để tránh hiệu ứng domino báo nhầm.
  2. **Lọc hub công cộng cả tên miền phụ (`subdomain`) + lọc số rác:** tự loại bỏ danh sách nền tảng/tổng đài Việt Nam (`DEFAULT_PUBLIC_ENTITIES`, khớp cả `m.shopee.vn`, `chat.zalo.me`...) + bỏ các số ngắn < 8 chữ số (`113`, `2026`) + cắt hub bậc > `45` + phạt độ hiếm `1 / log(1 + deg)^2.0`.
  3. **Không để lọt tài khoản 0-report khỏi tầm mắt nhân viên:** mọi tài khoản mới bị đồ thị tự chuyển vàng nhưng khách thoát sớm (chưa bấm nút kết thúc phiên) đều hiện rõ ở mục **`cho_duyet_tu_do_thi`** trên [`web/staff.html`](../../web/staff.html) để nhân viên duyệt đỏ hoặc gỡ.
  4. **Tôn trọng `nhan_vien_go` và `quen`:** tài khoản nhân viên đã gỡ (`dat_boi == "nhan_vien_go"`) làm nút chặn hấp thụ `0`; tài khoản `quen` không bao giờ bị đụng vào.
  5. **Lên ĐỎ (`da_xac_nhan`) vẫn bắt buộc nhân viên duyệt:** đồ thị không bao giờ tự gán `da_xac_nhan`.

---

## 2. Các phương pháp đã thử nghiệm trên `E7_ver2`

### A. Luồng cảnh báo trực tiếp cho khách hàng (chỉ lan từ tem ĐỎ, Ngày 71–90)
- `flow_no_m4`: chỉ dựa vào nhãn hiện có trong `label_events.jsonl` khi khách nhập STK (không có M4).
- `flow_onestep_cap60` / `flow_onestep_cap25`: luật 1 bước đơn giản — dùng chung bất kỳ SĐT/link ngoài danh sách công cộng (bậc ≤ 60 hoặc ≤ 25) với tem đỏ là báo vàng.
- **`flow_ppr_strict` & `flow_ppr_balanced` *(đề xuất cho tự chuyển vàng)*:** Fading-Ink PPR chỉ lan từ tem đỏ, lọc `public_entities.json`, chặn `verified_normal`, cắt bậc 45 + phạt `rarity_power = 2.0`, chọn ngưỡng bằng phân vị phiên thường D56–70 (`strict`: mục tiêu FPR ≤ 0,8%, `balanced`: ≤ 2,0%).

### B. Chấm điểm từng tài khoản cho nhân viên (Node-level Ranking — 9 phương pháp)
- **Nhóm 0 (mốc cũ):** `g0a_lookup` (tra bảng cũ), `g0b_union_find` (gom chùm không lọc hub), `g0c_neighbor_count` (đếm hàng xóm đỏ 1 bước).
- **Nhóm 1 (lan truyền chỉ tem đỏ, đã lọc hub):** `g1a_weighted_lp` (Hard LP cổ điển), **`g1b_ppr`** (Fading-Ink PPR — giữ `verified_normal` làm nút chặn `0`).
- **Nhóm 2 (lan truyền chịu nhiễu, dùng thêm tem vàng):** `g2a_label_spreading`, `g2b_linbp` (4 loại dây riêng biệt; tự điều chỉnh trọng số âm của `verified_normal` trong `{0.0, -0.3, -1.0}` để tránh bị gỡ nhầm làm hỏng băng lừa đảo).
- **Nhóm 3 (Machine Learning trên CPU kết hợp Chat + Đồ thị):**
  - `g3_tabular_only`: đối chứng chỉ dùng đặc trưng báo cáo chat của riêng tài khoản.
  - **`g3_hybrid_cs` *(tốt nhất cho chấm điểm TK)*:** tổ hợp **`LogisticRegression` + `HistGradientBoostingClassifier`** trên hồ sơ báo cáo + 10 đặc trưng vùng lân cận Louvain (không dùng nhãn gốc), sau đó hậu xử lý **Correct & Smooth + PPR**.

### C. Gom & phân loại cụm cho `/staff/clusters` (Graph/Subgraph Classification — 4 phương pháp)
- `g4_naive_uf_count`: Union-Find cũ không lọc hub.
- `g4_hubcut_uf_ppr`: có lọc hub nhưng vẫn dùng Union-Find *(vẫn bị SĐT nạn nhân nối thành khối >2.600 TK)*.
- `g4_louvain_max_ppr`: lọc hub + tách cụm **Weighted Louvain** (`resolution=1.75`), xếp theo PPR cao nhất.
- **`g4_louvain_wl` *(tốt nhất cho phân loại cụm)*:** lọc hub + tách cụm **Weighted Louvain** + **`LogisticRegression`** trên vector **1-WL Subtree Kernel (2 vòng, TF-IDF)** kết hợp 18 chỉ số cấu trúc cụm (mật độ **FRAUDAR**, độ dồn dập thời gian, entropy kịch bản...).

### D. Mô phỏng sắp xếp hàng đợi nhân viên (`e7/flow_eval.py`)
So sánh 6 thứ tự duyệt hàng đợi vàng trên Ngày 56–90 (chạy đúng lịch & công suất `staff_calendar.jsonl`, cùng quy luật sai sót xác định cho từng tài khoản): `queue_default` (nhiều báo cáo lừa nhất → cũ nhất), `queue_g1b_ppr`, `queue_g3_tabular`, `queue_g3_hybrid_cs`, `queue_g4_louvain_wl`, và `queue_hybrid_ring_first` (ưu tiên cụm chưa có tem đỏ).

---

## 3. Đầu vào, Đầu ra & Nguồn dữ liệu của các mô hình chính

- **Luồng tự gắn VÀNG khách hàng (`e7/service.py` — Red-only PPR):**
  - **Đầu vào:** bảng `account_labels` (tem đỏ `da_xac_nhan`, nút chặn `nhan_vien_go`), bảng `reports` (`so_tk`, `sdt`, `link`, `tao_luc`), chuỗi live trích từ ảnh chụp/request, và `DEFAULT_PUBLIC_ENTITIES`.
  - **Đầu ra:** `tu_dong_chuyen_vang` (`bool`), `diem` (`[0, 1]`), `trang_thai` (`can_nhan_vien_xem` / `chua_du_can_cu`), và top 2 đường dẫn bằng chứng đã che SĐT (`098***321`).
- **Model chấm điểm tài khoản `g3_hybrid_cs` (`48` đặc trưng + `W` + tem đỏ):**
  - 13 đặc trưng hồ sơ tài khoản & báo cáo chat (`loai`, số báo cáo, tỷ lệ `giong_chieu_lua`/`chua_du_can_cu`/`dung_lai`/`kiem_tra_them`, lệch `ten_khop_tu_xung`, **tổng xác suất nhóm `lua_dao` từ `phan_phoi`** thay cho `m3_scam_prob` đã bỏ, số tiền, số SĐT/link).
  - 25 xác suất kịch bản trung bình từ `phan_phoi`.
  - 10 đặc trưng vùng lân cận trên đồ thị đã lọc hub & tách cụm Louvain (độ hiếm SĐT/link, điểm lừa đảo trung bình của hàng xóm, cỡ cụm & tỷ lệ lừa đảo cụm).
  - *100% lấy trực tiếp từ 2 bảng `account_labels` và `reports` hiện có của app.*
- **Model phân loại cụm `g4_louvain_wl`:** 18 chỉ số cấu trúc cụm (FRAUDAR, mật độ hai phía, độ dồn dập, entropy kịch bản, xác suất lừa đảo từ `phan_phoi`) + vector 2 vòng 1-WL Subtree → xuất điểm `[0, 1]` xếp hạng cụm trên `/staff/clusters`.

---

## 4. Quy trình train & đánh giá chặt chẽ (Không chạm `gt_*`)

Tuân thủ đúng quy chuẩn `e7-synth-v2`:
- **Chia 3 cửa sổ thời gian:** Train **Ngày 1–55**, Validation **Ngày 56–70**, Test mù **Ngày 71–90**.
- **Không dùng `gt_*` khi train hay chọn ngưỡng:**
  - Trên Train D1–55: `y = 1` là `da_xac_nhan` (dù có lỗi nhân viên), `y = 0` là `verified_normal` + TK chưa bị gắn cờ; **loại bỏ nhóm đang chờ duyệt vàng (`dang_bi_bao_cao`) khỏi lớp âm** để tránh nhiễm bẩn nhãn.
  - Trên Validation D56–70: chọn toàn bộ siêu tham số và ngưỡng Neyman-Pearson (`FPR ≤ 1%`) chỉ bằng các ca **nhân viên mới duyệt trong Ngày 56–70** (loại nhóm đang chờ duyệt vàng ở D70 khỏi lớp âm) — **0% sử dụng `gt_*`**.
- **Chốt cấu hình trên `base` trước, chấm `holdout_mixed` sau cùng:** mọi điều chỉnh thiết kế chỉ kiểm chứng trên `base` + unit test; tập `holdout_mixed` (seed `20261203`) chỉ mở ở lượt chạy cuối.
