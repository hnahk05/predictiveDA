# Hướng dẫn đọc hiểu code để vấn đáp

## 1. Hình dung trong 30 giây

Đầu vào: 14 ngày lịch sử và 1 giờ gần nhất của 170 trạm. Đầu ra: lưu lượng 12 bước (60 phút) tiếp theo của từng trạm.

```
main.py -> EasyTorch -> configs/ (thông số) -> runners/lsttn.py (train/val/test)
                                                |-> utils/datasets.py   (cắt cửa sổ)
                                                |-> models/lsttn.py     (mô hình)
                                                |     |-> transformer.py    (lịch sử dài)
                                                |     |-> graph_wavenet.py  (1 giờ gần nhất)
                                                |-> utils/metrics.py, prediction_export.py
```

## 2. Cấu trúc thư mục

| Đường dẫn | Vai trò | Mức cần thuộc |
|---|---|---|
| `models/` | Kiến trúc | Rất kĩ |
| `runners/lsttn.py` | Vòng train, validation, test | Rất kĩ |
| `utils/datasets.py`, `load_data.py`, `adj_mx.py`, `metrics.py` | Dữ liệu, scale, đồ thị, độ đo | Rất kĩ |
| `configs/PEMS08/forecasting.py` | Thông số run chính | Rất kĩ |
| `configs/actual/` | Bọc config gốc, đặt epoch/batch thực chạy | Hiểu |
| `config_paper/` | Biến thể ablation, width, hidden. Chưa chạy ablation có kiểm soát | Biết |
| `scripts/run_experiments.py`, `run_training.py` | Điều phối lần chạy, resume, kiểm tra trọng số | Hiểu |
| `scripts/extension/` | Đối chứng, phân tích lỗi, độ nhạy, chi phí, kiểm tra đồ thị, gate | Rất kĩ |
| `extension_C0_C8/` | Residual head + XAI (occlusion, IG) | Rất kĩ |
| `results/` | Số liệu, hình | Biết số nào ở đâu |
| `verification_B_C1/`, `tests/` | Kiểm tra chạy lại | Biết |
| `datasets/`, `checkpoints/`, `.local_checks/`, `artifacts/`, `venv/` | Dữ liệu, trọng số, nháp; không đưa lên Git | Biết vì sao |
| `pretrained_transformers/PEMS08.pt` | Trọng số Transformer của tác giả | Biết |
| `preprocessing/`, `configs/split721/` | Chia 7:2:1 không trùng đích cho dữ liệu tốc độ, không dùng cho số PEMS08 | Biết |

**Mã của tác giả** (GeoX-Lab/LSTTN): phần lõi `models/`, runner, config. **Phần bạn bổ sung:** đối chứng, phân tích, XAI, head, gate, tiện ích export/resume. Nói rõ ranh giới này khi bị hỏi.

## 3. Dữ liệu

`datasets/PEMS08/data.pkl` kích thước `(17856, 170, 3)`: thời gian × trạm × kênh.

| Kênh | Nội dung | Miền |
|---|---|---|
| 0 | Flow đã scale min-max | khoảng [-1; 1,13] |
| 1 | Thời điểm trong ngày | [0; 1) |
| 2 | Thứ trong tuần | 0–6 (mô hình không dùng) |

Đổi về số xe: `x_thật = (x + 1)/2 × (max − min) + min` (`max_min_scale`).

`train_index.pkl` chứa bộ ba `(bắt đầu ngắn, mốc dự báo t, kết thúc đích)`, mẫu đầu là `(0, 12, 24)`. Số mẫu: 10.700 / 3.567 / 3.566.

`MTSDataset.__getitem__` trả về:
- `y = data[t : t+12]`
- `short_x = data[t-12 : t]`
- `long_x = data[t-4032 : t]`; nếu `t < 4032` thì trả **tensor toàn 0** (`self.mask`). Có **4.020/10.700 cửa sổ train** như vậy (37,6%). Đây là hạn chế nên chủ động biết. Lưu ý 0 sau scale không có nghĩa là 0 xe.

## 4. Đường đi của tensor (thuộc lòng)

`B` = batch.

| Bước | Kích thước |
|---|---|
| short_x | (B, 12, 170, 3) |
| long_x, lấy kênh 0, permute | (B, 170, 1, 4032) |
| Patch embedding: Conv2d kernel = stride = (12,1) | (B, 170, 96, 336) |
| Đổi trục, cộng positional encoding, 4 lớp encoder (4 head, FFN 384) | S: (B, 170, 336, 96) |
| Long trend: 4 × (Conv1d stride 2 → GELU → MaxPool stride 2); độ dài 336→84→21→6→2, lấy vị trí cuối | (B, 170, 32) |
| Tuần: `S[:, :, -169]`; ngày: `S[:, :, -25]`; mỗi cái qua DynamicGraphConv | 2 × (B, 170, 32) |
| Ghép 96 → MLP → 128 | (B, 170, 128) |
| Ngắn: transpose (B,3,170,12), đệm thành 13 bước, lấy 2 kênh đầu → GWNet | (B, 170, 128) |
| Ghép [ngắn, dài] = 256 → Linear 128 → ReLU → Linear 12 | (B, 170, 12) |
| Runner transpose | (B, 12, 170) |

Tham số: tổng 1.834.012; đóng băng 667.020 (Transformer inference).

## 5. Đọc từng file

### `models/transformer.py`
- `InputEmbedding`: chia 4032 bước thành 336 đoạn, mỗi đoạn thành vectơ 96 chiều.
- `LearnableTemporalPositionalEncoding`: vị trí **học được**, không phải sin/cos.
- `MaskGenerator`: xáo chỉ số, che 75% (252 đoạn), giữ 84.
- `_forward_pretrain`: encoder chỉ thấy đoạn không che → thêm mask token → decoder 1 lớp → khôi phục; loss tính trên đoạn bị che.
- `_forward_backend`: dùng khi dự báo, **không che**, chỉ encoder.

### `models/lsttn.py`
- `StackedDilatedConv`: dilation 1, 2, 4, 8.
- `DynamicGraphConv`: ma trận thích nghi `softmax(relu(E1·E2))`; với 3 ma trận (2 chiều đồ thị + thích nghi), bậc 2, ghép `1 + 3×2 = 7` đặc trưng → `Linear(672, 32)`.
- Dòng quan trọng: `einsum("bnh,nm->bnh")`. `m` bị cộng dồn, nên mỗi nút chỉ nhân với **tổng hàng**. Vì vậy không có trộn thông tin giữa trạm, chỉ co giãn theo trạm. Với PEMS08, support đã transpose có tổng hàng khoảng 0,25 đến 2,08. Hàng của ma trận thích nghi luôn tổng 1, nên embedding của nó trong nhánh chu kỳ gần như không ảnh hưởng đầu ra. Bản `corrected` dùng `->bmh`, **chưa train lại**.
- `load_pretrained_transformer`: nạp trọng số và đặt `requires_grad=False`.
- `transformer1` được khai báo nhưng `forward` không dùng.
- `transformer_policy='baseline'`: Transformer đóng băng trọng số nhưng khi `model.train()` dropout vẫn bật; `fixed_eval` mới giữ eval.
- Các cờ `ablation`, `ablation_mode`: che đầu ra nhánh; muốn kết luận ablation phải train lại.

### `models/graph_wavenet.py`
- 4 block × 2 lớp, kernel 2, dilation 1, 2; receptive field = 13.
- Cổng `tanh(filter) × sigmoid(gate)`; skip và residual; BatchNorm.
- `nconv`: `ncvl,vw->ncwl`, có trộn giữa các trạm (khác nhánh chu kỳ).

### `utils/adj_mx.py` + `load_data.py`
`doubletransition`: hai ma trận chuyển tiếp chuẩn hóa theo hàng (xuôi, ngược), đã transpose.

### `runners/lsttn.py`
- `__init__`: PEMS04/08 dùng min-max; METR-LA/BAY dùng z-score.
- `train_iters`: forward → đổi về đơn vị xe → MAE → easytorch backward.
- Loss train PEMS08 không mask nhãn 0; loss validation mask nhãn 0.
- Curriculum: `WARMUP_EPOCHS=100` bằng tổng 100 epoch, nên **curriculum chưa bao giờ kích hoạt** trong run chính.
- `on_validating_end` (trong `utils/reproduction.py`): lưu checkpoint theo `val_loss` nhỏ nhất → epoch 68.
- `on_training_end`: nạp checkpoint tốt nhất rồi test.

### `configs/PEMS08/forecasting.py`
Adam lr 0,005, weight decay 1e-5; MultiStepLR mốc [1,18,36,54,72], gamma 0,5 (sau epoch 1 lr đã còn 0,0025); batch 32; seed 0; hidden 96; GWNet in_dim 2, out_dim 128. `GPU_NUM=2` trong file, lần chạy thực ép về 1 (`run_training.py`).

### `utils/metrics.py`, `prediction_export.py`
- MAE PEMS08: mọi nhãn. RMSE: bỏ nhãn 0. MAPE: bỏ nhãn < 0,01.
- Export lưu `prediction, target, mask, index` rồi tính lại độ đo trên CPU.
- Horizon 3, 6, 12 = 15, 30, 60 phút.

## 6. Phần mở rộng

### `scripts/extension/`
| File | Làm gì | Số cần nhớ |
|---|---|---|
| `run_baselines_pems08.py` | Persistence, HA; HA chỉ fit trên nhãn train | 34,59 và 23,23 MAE ở 60′ |
| `analyze_pems08_errors.py` | Lỗi theo giờ, trạm, mức lưu lượng, bootstrap | 7,05 (2h), 21,21 (7h); Q4 22,20, Q1 8,27 |
| `run_perturbation_pems08.py` | Thay đầu vào, không train lại; IG nhánh ngắn | 15,07 → 17,45 / 45,24 / 69,10 / 15,13 |
| `verify_graph_conv.py` | Ví dụ x=[1,10], A hoán đổi | tác giả [1,10], đúng nghĩa trộn [10,1] |
| `measure_inference_cost.py` | Thời gian, bộ nhớ | 118,10 ms; 0,71 GiB |
| `run_gated_fusion_pems08.py` | Gate | 51.468 tham số |

### `extension_C0_C8/pipeline.py` (residual head)
Thứ tự lệnh: `verify → pilot → cache → train → evaluate → xai`, rồi `ig_head.py`.

- `Context.backbone`: nạp epoch 68, đóng băng, eval.
- `Context.features`: 28 chiều = 12 dự báo gốc + 12 Flow ngắn + sin/cos giờ + sin/cos ngày. Không đưa nhãn tương lai.
- `Head`: `Linear(28,32) → ReLU → Linear(32,12)`, lớp cuối khởi tạo 0; đầu ra `baseline + 538,5 × head`. Tham số: 928 + 396 = 1.324.
- `valid_mask`: bỏ nhãn chồng khi chọn head.
- `train_one`: Adam, batch 64, ≤12 epoch, patience 3.
- `xai`: occlusion 6 nhóm, 2 cách che, 16 cửa sổ.
- `ig_head.py`: hình thang 64 và 256 bước.
- `verify` (C1): chạy lại không khớp từng bit với export; trạng thái `C1_CONDITIONAL_PASS`, vẫn ghi `NUMERIC_MISMATCH`.

### Gate
`G = sigmoid(Linear(128+128+4 → 128))`, `H = G·H_short + (1−G)·H_long`, đầu dự báo `128→128→12` **train mới**. Đặc trưng hai nhánh lấy bằng forward hook ở `model.mlp[0]`, cache FP16.

## 7. Demo

Chạy tại gốc repo, PowerShell:

```powershell
.\venv\Scripts\python.exe -B extension_C0_C8\pipeline.py demo
.\venv\Scripts\python.exe -B extension_C0_C8\test_pipeline.py
.\venv\Scripts\python.exe -B scripts\extension\verify_graph_conv.py
.\venv\Scripts\python.exe -B -m utils.prediction_export artifacts\report-inputs\PEMS08
```

- Tôi **chưa chạy** các lệnh này trên máy bạn. Hãy chạy thử trước ngày demo.
- Tôi đã đối chiếu hash dữ liệu, checkpoint và code mà `demo` kiểm tra: hiện khớp. Nếu sửa `models/*.py`, `utils/datasets.py`, config PEMS08 hoặc `protocol_v2.json`, `demo` sẽ báo lỗi gate.
- `demo` chỉ dùng 2 cửa sổ đã cache; MAE in ra **không** phải MAE toàn test.
- Một số script ghi đè hoặc từ chối ghi đè file kết quả; commit trước khi chạy.
- Cần giữ `.local_checks/` và `extension_C0_C8/run_v2/cache` trên máy demo vì Git không chứa.

## 8. Câu hỏi code hay gặp

| Hỏi | Chỉ vào | Trả lời ngắn |
|---|---|---|
| Đóng băng Transformer ở đâu? | `load_pretrained_transformer` | `requires_grad=False` |
| 336 từ đâu ra? | `InputEmbedding` | 4032 / 12 |
| Sao `-169`, `-25`? | `_forward_legacy` | Đoạn cách đoạn cuối 168 và 24 giờ |
| Loss ở đâu? | `train_iters` | MAE sau khi đổi về đơn vị xe |
| Chọn checkpoint thế nào? | `on_validating_end` | val MAE nhỏ nhất |
| Chống rò rỉ nhãn? | `fit_ha`, `valid_mask` | HA fit trên train; head bỏ nhãn chồng |
| Head sao không làm hỏng lúc đầu? | `Head.__init__` | lớp cuối bằng 0 nên đầu ra = baseline |
| IG tính sao? | `ig_head.py` vòng `steps` | gradient dọc đường nội suy × (x − tham chiếu) |

## 9. Lộ trình học 3 giờ

1. 30′: `datasets.py`, in thử một mẫu.
2. 60′: `lsttn.py` + bảng mục 4, tự vẽ lại.
3. 30′: `transformer.py`, `graph_wavenet.py`.
4. 20′: `runners/lsttn.py`, config.
5. 30′: `pipeline.py` (`features`, `Head`, `train_one`, `xai`), gate.
6. 10′: chạy demo, đọc to câu trả lời mục 8.
