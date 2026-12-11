# Guide folder để vấn đáp code (predictiveDA)

Bổ sung cho `Huong_dan_doc_hieu_code.md` có sẵn (chi tiết từng file). Tài liệu này nhắm tới một việc: **bị hỏi gì thì mở file nào, chỉ dòng nào, nói gì**.

## 1. Bản đồ 1 phút (vẽ ra giấy trước khi vào phòng)

```
Dữ liệu  datasets/PEMS08/data.pkl (17856 x 170 x 3)
   |  utils/datasets.py  -> cắt cửa sổ: short_x (12 bước), long_x (4032 bước), y (12 bước)
   v
models/lsttn.py  (LSTTN)
   |-- models/transformer.py   : 4032 -> 336 đoạn -> biểu diễn 96 chiều (đóng băng)
   |-- nhánh dài  : StackedDilatedConv  -> 32 chiều
   |-- nhánh chu kỳ: đoạn -25 (ngày), -169 (tuần) -> DynamicGraphConv -> 32 + 32
   |-- models/graph_wavenet.py : 12 bước gần nhất -> 128 chiều
   |-- MLP gom (dài, tuần, ngày) -> 128, ghép với ngắn -> Linear -> 12 bước
   v
runners/lsttn.py : train / validation / test, loss MAE   <- chạy bởi main.py + configs/PEMS08/forecasting.py
   v
Phần em thêm: scripts/extension/*, extension_C0_C8/*  (đối chứng, phân tích, head, gate, XAI)
```

Ranh giới cần nói rõ nếu bị hỏi "cái nào là của em": **lõi `models/`, `runners/`, `configs/` là mã của tác giả (GeoX-Lab/LSTTN)**; phần em làm là `scripts/extension/`, `extension_C0_C8/`, `utils/prediction_export.py`, `results/`, kiểm chứng, và báo cáo.

## 2. Mở theo slide: 12 điểm dừng

| Slide | Mở file | Dòng/hàm | Nói gì |
|---|---|---|---|
| 4 | `utils/datasets.py` | `__getitem__` (dòng 39–55) | `y = data[t:t+12]`, `short_x` 12 bước, `long_x` 4032 bước; nếu `t < 4032` thì trả toàn 0 (4.020/10.700 cửa sổ train) |
| 6 | `models/transformer.py` | `MaskGenerator` (75), `_forward_pretrain` (116), `_forward_backend` (148) | pretrain: che 252/336 đoạn, giữ 84; dự báo: không che. Em không pretrain, nạp trọng số tác giả |
| 6 | `models/lsttn.py` | dòng 154 `requires_grad=False` | chỗ đóng băng Transformer |
| 7 | `models/lsttn.py` | `forward` (168–209); dòng 188–189 | `-169` = tuần, `-25` = ngày; 336 đoạn nên "−1" là giờ vừa quan sát |
| 7 | `models/lsttn.py` | dòng 128–136 | MLP gom ba khối lịch sử rồi `self.mlp` ghép với nhánh ngắn, ra 12 |
| 8 | `configs/PEMS08/forecasting.py` | optimizer, `MultiStepLR` | Adam lr 0,005, batch 32, 100 epoch; lr giảm còn 0,0025 sau epoch 1 |
| 9 | `utils/metrics.py` | hàm MAE/RMSE/MAPE | MAE giữ nhãn 0; RMSE bỏ nhãn 0; MAPE bỏ nhãn < 0,01 |
| 10 | `results/experiment_metrics.csv`, `results/extension/baselines_pems08.csv` | | số trong bảng; HA fit trên nhãn train |
| 11 | `scripts/extension/analyze_pems08_errors.py` | | MAE theo giờ, theo mức lưu lượng, bootstrap |
| 12 | `scripts/extension/run_perturbation_pems08.py`, `measure_inference_cost.py` | | 15,07 → 17,45 (hồ sơ lịch), 69,10 (thay lịch sử ngắn); 118,10 ms |
| 13 | `models/lsttn.py` | dòng 59–60 | `bmh` (bản sửa) và `bnh` (tác giả); chạy `verify_graph_conv.py` để cho xem ví dụ [1,10] |
| 14 | `extension_C0_C8/pipeline.py` | `Head` (186), `features` (111), `train_one` (298) | 28 đặc trưng, `Linear(28,32)→ReLU→Linear(32,12)`, lớp cuối khởi tạo 0, 1.324 tham số |
| 15 | `scripts/extension/run_gated_fusion_pems08.py` | | `G·H_short + (1−G)·H_long`, đầu dự báo mới, 51.468 tham số |
| 16–17 | `pipeline.py` `xai` (411); `ig_head.py` | | occlusion 6 nhóm; IG trapezoid 64 và 256 bước |

## 3. Đường đi của tensor (phải tự vẽ lại được)

B = batch.

| Bước | Kích thước |
|---|---|
| short_x | (B, 12, 170, 3) |
| long_x, lấy Flow | (B, 170, 1, 4032) |
| Patch embedding (conv kernel = stride = 12) | (B, 170, 96, 336) |
| Transformer 4 lớp | (B, 170, 336, 96) |
| Nhánh dài (conv giãn + pool) | (B, 170, 32) |
| Nhánh tuần, ngày (đoạn −169, −25 qua đồ thị) | 2 x (B, 170, 32) |
| Ghép 96 → MLP | (B, 170, 128) |
| Graph WaveNet nhánh ngắn | (B, 170, 128) |
| Ghép 256 → Linear 128 → ReLU → Linear 12 | (B, 170, 12) |

Tham số: tổng 1.834.012, đóng băng 667.020 (Transformer).

## 4. Câu hỏi về code thường gặp

| Hỏi | Chỉ vào | Trả lời ngắn |
|---|---|---|
| Transformer đóng băng ở đâu? | `lsttn.py:154` | `requires_grad=False`; nhưng ở chế độ `baseline` dropout vẫn bật khi `model.train()` |
| 336 đến từ đâu? | `transformer.py` `InputEmbedding` | 4032 / 12 |
| Vì sao −25 và −169? | `lsttn.py:188–189` | đoạn cách đoạn cuối 24 giờ và 168 giờ |
| Loss ở đâu? | `runners/lsttn.py` `train_iters` | MAE sau khi đổi về đơn vị xe |
| Chọn checkpoint thế nào? | `utils/reproduction.py` `on_validating_end` | val MAE nhỏ nhất, epoch 68 |
| Head sao lúc đầu không làm hỏng dự báo? | `pipeline.py` `Head.__init__` | lớp cuối bằng 0, đầu ra = baseline |
| Chống rò rỉ nhãn? | `fit_ha`, `valid_mask` | HA chỉ fit trên train; chọn head bỏ nhãn chồng validation |
| Cache Transformer ở online? | `utils/transformer_cache.py` | chỉ cache khi đầu vào trùng hệt và Transformer ở `fixed_eval`; không bật mặc định |
| Curriculum có dùng không? | config | warm-up 100 epoch bằng tổng số epoch nên chưa bao giờ kích hoạt |

## 5. Demo trực tiếp (chuẩn bị 5 phút)

Chạy ở thư mục gốc dự án, PowerShell:

```powershell
.\venv\Scripts\python.exe -B scripts\extension\verify_graph_conv.py
.\venv\Scripts\python.exe -B extension_C0_C8\pipeline.py demo
.\venv\Scripts\python.exe -B extension_C0_C8\test_pipeline.py
```

Lưu ý:
- Em (Claude) **chưa chạy** các lệnh này, hãy tự chạy thử một lần trước ngày vấn đáp.
- `demo` chỉ dùng 2 cửa sổ đã cache; MAE in ra không phải MAE toàn test.
- Cần giữ `.local_checks/` và `extension_C0_C8/run_v2/cache` trên máy demo vì chúng không nằm trong Git.
- Một số script ghi đè kết quả; commit trước khi chạy. Nếu sửa `models/*.py` hay config PEMS08 thì `demo` sẽ báo lỗi kiểm hash.
- Nếu máy không chạy được: mở `results/extension/graph_conv_check.json`, `extension_C0_C8/run_v2/ig_results.json`, `results/extension/inference_cost_v2.csv` để chỉ số liệu thay cho demo.

## 6. Những điểm yếu nên tự nói trước (đỡ bị hỏi dồn)

1. Chỉ một lần chạy backbone; chưa có seed khác. Gate và head có 3 seed nhưng trên cùng một backbone.
2. 4.020/10.700 cửa sổ train có lịch sử dài toàn 0.
3. 11 nhãn trùng ở mỗi ranh giới train/validation và validation/test.
4. Cấu hình width 96 và hidden 32/32 khác bài báo (64 và 4/4) để khớp trọng số công bố.
5. Chưa train lại bản sửa `bmh`, nên chưa biết nó có làm tốt hơn không.
6. Không biết checkpoint pretrain của tác giả đã thấy khoảng test hay chưa.
7. Kiểm tra chạy lại forward không khớp từng bit với export gốc (trạng thái `C1_CONDITIONAL_PASS`, vẫn ghi `NUMERIC_MISMATCH`): nói rõ đã tái tính metric từ export và chạy lại forward là hai việc khác nhau.

## 7. Lộ trình ôn 2 tiếng

1. 20′ `datasets.py`: in thử một mẫu, xem kích thước.
2. 40′ `lsttn.py`: tự vẽ lại bảng mục 3 không nhìn tài liệu.
3. 20′ `transformer.py`, `graph_wavenet.py` (đọc lướt: patch, mask, dilation).
4. 20′ `pipeline.py` (`features`, `Head`, `train_one`) và gate.
5. 20′ đọc to 10 câu trong `Tra_loi_10_cau_hoi_cuoi_ki.md` và 20 câu trong `20_cau_hoi_phan_bien.md`.
