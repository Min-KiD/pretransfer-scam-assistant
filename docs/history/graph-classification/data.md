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

# Dữ liệu cho thí nghiệm Đồ thị rủi ro tài khoản (E7 — bản `e7-synth-v2`)

Tài liệu này giải thích ngắn gọn về **dữ liệu hiện có của app**, **cấu trúc thư mục thí nghiệm E7**, **format 8 file trong bộ `E7_ver2` (`e7-synth-v2`)**, và **11 kịch bản kiểm thử**.

---

## 1. Hiện trạng dữ liệu của app (4 bảng SQLite)

File SQLite của app nằm mặc định ở `data/app/app.sqlite` (xem [`app/db.py`](../../app/db.py)), gồm **5 bảng** (4 bảng gốc + 1 bảng cảnh báo đồ thị):

- **`account_labels`** — trạng thái hiện tại của từng số tài khoản nhận (`so_tk` là khóa chính, sửa là ghi đè):
  - `so_tk`, `ngan_hang`, `chu_tk`, `loai` (`ca_nhan` hoặc `to_chuc`).
  - `nhan`: 4 trạng thái — `quen`, `moi`, `dang_bi_bao_cao` (cảnh báo vàng), `da_xac_nhan` (cảnh báo đỏ).
  - `dat_boi`: nguồn đặt nhãn lần cuối — `du_lieu_mau`, `bao_cao_tu_dong` (chat kết luận giống chiêu lừa), **`do_thi_tu_dong`** (đồ thị tự động chuyển tài khoản mới sang vàng), **`do_thi_go_tu_dong`** (đồ thị tự thu hồi vàng khi tem đỏ gốc bị nhân viên gỡ), `nhan_vien` (duyệt lên đỏ), `nhan_vien_go` (nhân viên xác nhận không phải lừa đảo → đưa về `moi` và làm rào chắn không cho đồ thị lan qua).
  - `cap_nhat`: mốc thời gian cập nhật gần nhất.
- **`sessions`** — trạng thái từng phiên chat (`id`, `so_tk`, `so_tien`, JSON `state`, `tao_luc`).
- **`messages`** — từng dòng tin nhắn người dùng và trợ lý (`session_id`, `role`, `text`, `co_anh`, `ts`).
- **`reports`** *(bảng cốt lõi để dựng đồ thị)* — lưu 1 dòng sau khi phiên chat kết luận và người dùng bấm nút quyết định:
  - `id`, `session_id`, `so_tk`, `tao_luc`.
  - `muc`: `giong_chieu_lua`, `giong_binh_thuong`, hoặc `chua_du_can_cu`.
  - `kich_ban`: mã kịch bản cao điểm nhất trong 25 kịch bản (`scenarios/*.yaml`).
  - `nut`: lựa chọn của người dùng (`dung_lai`, `kiem_tra_them`, `van_chuyen`).
  - `sdt`, `link`: mảng JSON các số điện thoại và tên miền trích từ ảnh chat **hoặc tin nhắn chữ**.
  - `noi_dung`: JSON chứa `bang_cau_chuyen`, `phan_phoi` (xác suất 25 kịch bản), `so_tien`, `hoi_thoai`.
- **`graph_alerts`** *(mới bổ sung cho luồng tự gắn vàng)* — lưu `so_tk`, `diem`, `sdt`, `link`, `bang_chung`, `tao_luc` của các tài khoản vừa được đồ thị chuyển sang vàng để dù khách thoát sớm (chưa tạo dòng trong `reports`), nhân viên vẫn thấy ở `/staff/clusters` (`cho_duyet_tu_do_thi`) và khách sau vẫn thấy đủ lý do cảnh báo.

### 5 thách thức thực tế khi dựng đồ thị từ dữ liệu app
- **Không biết SĐT/link trong ảnh là của ai:** máy đọc ảnh bốc mọi chuỗi trên màn hình, lẫn cả SIM rác kẻ gian, SĐT nạn nhân, và tổng đài/nền tảng công cộng.
- **Trùng bậc giữa đường dây lớn và đầu mối công cộng ẩn:** ngoài 16 nền tảng/tổng đài công cộng đã biết (`shopee.vn`, `19001221`...), vẫn có hub công cộng chưa kịp đưa vào danh sách (`chotot.com`, `tiktok.com`, `19002345`, `18006789` — độ 15–45) trùng đúng khoảng độ với SĐT tổng của đường dây lớn (độ 23–36) và shop lớn (tới độ 36–40).
- **Cầu nối SĐT nạn nhân (`victim_phone`):** một SĐT nạn nhân lọt ảnh chỉ dính 1–12 tài khoản nhưng nối bắc cầu giữa băng lừa đảo và người thường, làm thuật toán gom cụm Union-Find cũ phình thành khối >2.600 tài khoản.
- **Nhân viên có giới hạn công suất & có tỷ lệ duyệt nhầm:** nhân viên nghỉ cuối tuần, giới hạn ca/ngày khiến hàng đợi vàng tồn đọng; ngoài ra nhân viên có thể gỡ nhầm tài khoản lừa đảo sang `verified_normal` (thực tế chiếm **58%–100%** số ca `verified_normal` vì hàng đợi chứa đa số ca lừa đảo) hoặc gán nhầm tem đỏ.
- **Chưa có dữ liệu đồ thị tài khoản ngân hàng thật:** toàn bộ thí nghiệm dùng bộ giả lập có kiểm soát **`E7_ver2` (`e7-synth-v2`)** để kiểm chứng cơ chế và sức chống chịu.

---

## 2. Cấu trúc thư mục của thí nghiệm E7

- **`e7/`** *(mã nguồn E7 trên nhánh `e7`)*:
  - [`e7/graph_engine.py`](../../e7/graph_engine.py): dựng đồ thị `Tài khoản ↔ SĐT / Tên miền`, lọc `public_entities`, cắt siêu nút, chặn lan qua `verified_normal`, chạy 4 bộ lan truyền (`PPR`, `Hard LP`, `Label Spreading`, `LinBP`), tách cụm Louvain và tìm đường dẫn bằng chứng (Dijkstra).
  - [`e7/service.py`](../../e7/service.py): cầu nối tích hợp vào FastAPI ([`app/main.py`](../../app/main.py)) — tự động chuyển tài khoản mới sang **VÀNG (`dang_bi_bao_cao`)** khi đồ thị phát hiện rủi ro, giữ quyền duyệt **ĐỎ (`da_xac_nhan`)** cho nhân viên, và nâng cấp `/staff/clusters` sang Louvain + PPR.
  - [`e7/models.py`](../../e7/models.py): 9 phương pháp chấm điểm tài khoản (`G0` → `G3`) và 4 phương pháp phân loại cụm (`G4`).
  - [`e7/flow_eval.py`](../../e7/flow_eval.py): đánh giá luồng phiên khách hàng Ngày 71–90 (cảnh báo khi nhập STK & sau đọc ảnh) và mô phỏng sắp xếp hàng đợi nhân viên Ngày 56–90.
  - [`e7/eval.py`](../../e7/eval.py), [`e7/report.py`](../../e7/report.py), [`e7/gen_graph.py`](../../e7/gen_graph.py): bộ chạy đánh giá (`--data-dir data/E7_ver2`), tổng hợp báo cáo và công cụ hỗ trợ tải/mô phỏng kết quả nhân viên.
- **`tests/test_e7.py`** ([`tests/test_e7.py`](../../tests/test_e7.py)): 6 bài test tự động kiểm tra đồ thị, v2 schema và luồng API tự chuyển vàng + bật chat.
- **`data/E7_ver2/`** *(dữ liệu local từ Drive, `.gitignore` bỏ qua)*: 11 thư mục kịch bản (`base`, `s1`–`s9`, `holdout_mixed`) + `README.md`.
- **`experiments/E7_ver2/`** *(kết quả chạy local, `.gitignore` bỏ qua)*: `report.md` và `results.json`.

---

## 3. Format 8 file trong mỗi kịch bản `data/E7_ver2/` (`e7-synth-v2`)

Mọi trường bắt đầu bằng **`gt_`** (và toàn bộ `entities.jsonl`) là **đáp án bí mật chỉ dùng lúc chấm điểm cuối** — tuyệt đối không đưa vào huấn luyện, chọn siêu tham số hay chọn ngưỡng.

1. **`accounts.jsonl`** *(8.000 dòng — tăng từ 3.000 của v1)*:
   - Quan sát: `so_tk` (tiền tố giả `0009`), `loai` (`ca_nhan`/`to_chuc`), `created_day` (1–90).
   - Đáp án: `gt_is_scam`, `gt_role` (`scam_organizer`, `scam_mule`, `hijacked_account`, `normal_merchant`, `normal_personal`), `gt_ring_id`, `gt_is_heldout_ring`, **`gt_hijack_day`** *(đổi tên từ `hijack_day` của v1)*.
2. **`reports.jsonl`** *(~9.000 dòng, sắp theo thời gian tăng dần, `id` tăng dần)*:
   - Khớp bảng `reports` của app: `id`, `session_id`, `so_tk`, `day` (1–90), `tao_luc` (`day - 1 ≤ tao_luc < day`), `muc`, `kich_ban`, `phan_phoi` (25 kịch bản), `nut`, `sdt`, `link`, `so_tien`, `ten_khop_tu_xung`.
   - Đáp án: `gt_is_scam`, `gt_kich_ban`.
   - *Khác biệt lớn so với v1:* **đã xóa `m3_scam_prob`** (vì app không có M3); kết luận chat được lấy mẫu từ bảng nhầm lẫn đo thực tế trên 475 ca test (`flash_lite`, `qwen_untrained`, `qwen_lora`).
3. **`label_events.jsonl`** *(lịch sử đổi nhãn đủ 90 ngày)*:
   - `bao_cao_tu_dong` → `dang_bi_bao_cao` (tem vàng, kèm `report_id`).
   - `nhan_vien` → `da_xac_nhan` (tem đỏ) hoặc `verified_normal` (đã kiểm tra bình thường), kèm `flagged_day` và đáp án `gt_staff_correct`.
   - *Quy tắc thời gian:* nhân viên duyệt vào cuối ngày `d` → khách hàng thấy từ ngày `d + 1`. Một tài khoản bị gỡ nhầm có thể bị gắn vàng và duyệt lại thành đỏ về sau, nên trạng thái hiện hành là **sự kiện mới nhất**.
4. **`public_entities.json`** *(mới ở v2 — 16 thực thể công cộng đã biết)*:
   - 8 tên miền (`shopee.vn`, `facebook.com`, `zalo.me`, `tiki.vn`, `lazada.vn`, `ghn.vn`, `viettelpost.vn`, `momo.vn`) + 8 tổng đài (`19001221`, `1900636677`, `19008095`, `19001088`, `1900545413`, `1800588822`, `1900545415`, `19006035`).
   - Ngoài ra còn 2 tên miền (`tiktok.com`, `chotot.com`) và 2 tổng đài (`19002345`, `18006789`) **không nằm trong danh sách này** để kiểm tra khả năng chống hub ẩn.
5. **`staff_calendar.jsonl`** *(mới ở v2 — 90 dòng)*: lịch làm việc từng ngày (`day`, `working`, `capacity`, `reviewed`), nghỉ thứ 7 & chủ nhật, có xác suất nghỉ đột xuất → dùng để mô phỏng lại hàng đợi nhân viên.
6. **`entities.jsonl`**: đáp án vai trò thật của từng SĐT/tên miền (`gt_entity_role`, chỉ dùng kiểm toán).
7. **`graph_manifest.json`**: cấu hình preset, seed, thống kê phân bố và SHA-256 của từng file.
8. **`sample_preview.json`**: vài mẫu đại diện in đẹp để kiểm tra nhanh bằng mắt.

---

## 4. 11 kịch bản trong `data/E7_ver2/`

Mỗi kịch bản có **8.000 tài khoản**, 90 ngày (Train D1–55, Val D56–70, Test D71–90). Seed `20261127`, riêng `holdout_mixed` dùng seed `20261203` và **giữ kín cho đến lần chấm cuối cùng**.

| Kịch bản | Điểm khác biệt so với `base` | TK lừa đảo | Số băng (lớn / mới sau D55) | Báo cáo | Tem đỏ / Gỡ nhầm đến D90 |
|---|---|---:|---|---:|---|
| `base` | Chuẩn: chat `flash_lite`, 3 ca/ngày, sai đỏ 3%, gỡ nhầm 8% | 360 | 26 (3 / 6) | 9.051 | 141 (0 sai) / 24 (14 sai) |
| `s1_hub_explosion` | Link/tổng đài công cộng xuất hiện dày đặc hơn | 360 | 26 (3 / 6) | 8.953 | 143 (0 sai) / 21 (14 sai) |
| `s2_high_heterophily` | Rò nhiều SĐT nạn nhân hơn + nhiều TK bị chiếm đoạt hơn (72) | 360 | 23 (3 / 6) | 9.057 | 149 (0 sai) / 13 (11 sai) |
| `s3_heavy_noise` | Đọc ảnh rớt chuỗi mạnh + chat `qwen_untrained` nhiễu cao | 360 | 26 (3 / 6) | 9.053 | 139 (2 sai) / 26 (12 sai) |
| `s4_sparse_imbalance` | Lừa đảo hiếm 2% + nhân viên chỉ duyệt 1 ca/ngày | 160 | 11 (2 / 3) | 8.696 | 52 (0 sai) / 5 (2 sai) |
| `s5_camouflage_drift` | Kẻ gian ngụy trang nhiều chuỗi công cộng + nhiều băng muộn | 360 | 26 (3 / 9) | 9.074 | 138 (0 sai) / 25 (14 sai) |
| `s6_cold_start_heavy` | 50% (13/26) đường dây lần đầu xuất hiện sau ngày 55 | 360 | 26 (3 / 13) | 9.047 | 126 (0 sai) / 35 (13 sai) |
| `s7_slow_staff` | Cùng báo cáo `base`, nhân viên 1 ca/ngày, nghỉ 35%, trễ ≥3 ngày | 360 | 26 (3 / 6) | 9.051 | 39 (0 sai) / 2 (2 sai) |
| `s8_chat_qwen_lora` | Cùng TK `base`, chat đổi sang `qwen_lora` (Run B) | 360 | 26 (3 / 6) | 9.051 | 141 (1 sai) / 27 (14 sai) |
| `s9_staff_errors` | Cùng báo cáo `base`, 5 ca/ngày, sai đỏ **15%**, gỡ nhầm **20%** | 360 | 26 (3 / 6) | 9.051 | 185 (11 sai) / 78 (48 sai) |
| `holdout_mixed` | **Tập giữ kín**: seed `20261203`, đổi nhiều tham số cùng lúc | 360 | 20 (4 / 7) | 8.991 | 98 (0 sai) / 15 (15 sai) |
