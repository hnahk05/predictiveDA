# LSTTN+ trên PEMS08: lưu đệm biểu diễn dài hạn, embedding không gian–thời gian, sửa graph conv và ensemble

## Tóm tắt

| Mô hình | MAE 15′ | RMSE 15′ | MAPE 15′ | MAE 30′ | RMSE 30′ | MAPE 30′ | MAE 60′ | RMSE 60′ | MAPE 60′ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LSTTN tái hiện (epoch 68) | 13,40 | 21,64 | 8,99% | 14,19 | 23,49 | 9,93% | 15,39 | 25,57 | 11,38% |
| Huấn luyện tiếp LSTTN, không thêm thành phần (seed 0) | 13,35 | 21,62 | 8,78% | 14,17 | 23,46 | 9,51% | 15,34 | 25,55 | 10,73% |
| **LSTTN+** (TB 3 seed ± độ lệch chuẩn) | **13,24 ± 0,01** | 21,58 | 8,79% | **14,13 ± 0,02** | 23,49 | 9,60% | **15,29 ± 0,03** | 25,52 | 10,75% |
| **Ensemble A** (tái hiện + 3 LSTTN+) | 13,16 | 21,46 | 8,72% | 14,01 | 23,34 | 9,57% | 15,12 | 25,32 | 10,70% |
| **Ensemble B** (A + LSTTN+ huấn luyện từ đầu) | **13,12** | **21,37** | 8,77% | **13,97** | **23,28** | 9,62% | **15,07** | **25,27** | **10,70%** |
| LSTTN do tác giả công bố | 13,17 | 20,78 | 8,63% | 13,71 | 21,89 | 9,09% | 14,54 | 23,47 | 9,77% |

- So với LSTTN tái hiện, Ensemble B giảm MAE 2,1% / 1,6% / 2,1% ở 15 / 30 / 60 phút và thấp hơn tại cả 24 khung giờ đích. MAE 15 phút (13,12) thấp hơn số liệu tác giả công bố (13,17). Ở 30 và 60 phút, kết quả vẫn kém số liệu công bố.
- Bootstrap ghép cặp theo khối 12 cửa sổ (2.000 lần), mức giảm MAE so với bản tái hiện, kèm khoảng tin cậy 95%:
  - LSTTN+ seed 0: 0,146 [0,122; 0,170] / 0,050 [0,015; 0,081] / 0,093 [0,044; 0,140].
  - Ensemble B: 0,281 [0,258; 0,305] / 0,225 [0,199; 0,249] / 0,320 [0,282; 0,353].
  - Đối chứng "chỉ huấn luyện tiếp": 0,052 [0,034; 0,069] / 0,027 [−0,004; 0,055] / 0,046 [−0,004; 0,093]. Ở 30 và 60 phút khoảng tin cậy chứa 0.
- Huấn luyện: với cùng GPU RTX 3050 Laptop, một epoch của pipeline gốc ước tính mất khoảng 2.104 s, còn LSTTN+ mất khoảng 35–37 s, tức nhanh hơn khoảng 57 lần. Bộ đệm được tính một lần trong 2.346 s. Run gốc trên RTX A6000 mất 596 s/epoch, khoảng 16,5 giờ cho 100 epoch. Mỗi run fine-tune LSTTN+ 30 epoch mất khoảng 18–19 phút trên RTX 3050.
- Suy luận: không đổi. Với batch 1, LSTTN gốc mất 128,5 ms và LSTTN+ đầy đủ mất 121,2 ms; riêng phần dự báo sau Transformer mất 10,3 ms.

## Thiết kế

1. **Lưu đệm (cache) biểu diễn dài hạn.** Mỗi cửa sổ chạy Transformer đóng băng đúng một lần. Lưu `lt` (170×32, đầu ra khối dilated conv của epoch 68, giữ cố định), token tuần trước (vị trí −169) và token hôm qua (vị trí −25), mỗi token 170×96. Khi nạp trọng số epoch 68, pipeline dùng cache tái tạo dự báo gốc với sai khác tối đa 0,00046 xe trên 512 cửa sổ ([cache_fidelity.json](cache_fidelity.json)).
2. **Embedding định danh** trạm (170×32), khung 5 phút (288×32) và thứ trong tuần (7×32), ghép vào đầu vào MLP cuối. Phần này thêm 27.168 tham số.
3. **Sửa phép co chỉ số** của `DynamicGraphConv`: `bnh,nm->bmh` thay cho `bnh,nm->bnh`.
4. **Khởi tạo từ checkpoint epoch 68.** Các cột trọng số ứng với embedding bắt đầu bằng 0. Huấn luyện thêm 30 epoch với lr 5e-4, giảm một nửa ở epoch 10 và 20, batch 32, dropout 0,1 trên đặc trưng cache và AMP. Epoch được chọn theo MAE validation, có xét cả epoch 0. Tập test chỉ được đánh giá một lần.
5. **Ensemble trọng số đều**, thành phần cố định trước khi xem test.

Huấn luyện LSTTN+ từ đầu theo đúng công thức của tác giả (100 epoch) cho MAE 13,50/14,41/15,69, kém bản tái hiện. Validation tốt nhất là 14,84, so với 14,67 của run gốc. Train loss giảm nhanh hơn, phù hợp giả thuyết rằng cache ở chế độ eval làm mất dropout của Transformer, vốn vẫn bật trong vòng huấn luyện gốc. Vì vậy phương án chính khởi tạo từ checkpoint epoch 68.

## Ablation (seed 0, cùng quy trình fine-tune)

| Biến thể | Val MAE | MAE 15′ | MAE 30′ | MAE 60′ | MAPE 60′ |
|---|---:|---:|---:|---:|---:|
| Chỉ huấn luyện tiếp | 14,593 | 13,348 | 14,167 | 15,342 | 10,73% |
| + sửa graph conv | 14,565 | 13,320 | 14,112 | 15,249 | 10,88% |
| + embedding | 14,549 | 13,256 | 14,122 | 15,307 | 10,90% |
| + cả hai (LSTTN+) | 14,547 | 13,254 | 14,144 | 15,295 | 10,84% |

Mỗi thành phần cải thiện thêm khoảng 0,03–0,09 xe so với đối chứng. Biên độ này cùng cỡ với độ lệch chuẩn giữa các seed (0,01–0,03), nên ablation một seed chưa xếp hạng được hai thành phần. Phần lớn mức giảm của kết quả cuối đến từ ensemble.

## XAI trên toàn bộ phần dự báo của LSTTN+ (permutation importance)

Mỗi nhóm đặc trưng được hoán vị giữa các cửa sổ test; riêng embedding trạm được hoán vị giữa các trạm. Phép thử dùng toàn bộ 3.566 cửa sổ, lặp 3 lần. Bảng dưới là mức tăng MAE (xe) ([permutation_importance.csv](permutation_importance.csv)).

| Nhóm | 15′ | 30′ | 60′ |
|---|---:|---:|---:|
| Nhánh ngắn hạn (Graph WaveNet) | +89,2 | +79,9 | +70,0 |
| Xu hướng dài hạn `lt` | +6,9 | +13,7 | +20,7 |
| Embedding trạm | +1,37 | +1,95 | +3,00 |
| Embedding giờ | +0,96 | +0,71 | +0,55 |
| Embedding thứ | +0,27 | +0,34 | +0,52 |
| Token tuần trước | +0,06 | +0,05 | +0,09 |
| Token hôm qua | +0,05 | +0,06 | +0,08 |

- Nhánh chu kỳ (token tuần trước và hôm qua) gần như không được mô hình sử dụng. Hoán vị nhóm này làm MAE tăng dưới 0,1 xe ở mọi mốc. Cột lịch sử dài có tác dụng chủ yếu qua `lt`, và mức đóng góp của `lt` tăng theo horizon.
- Embedding trạm có thành phần chính thứ nhất tương quan −0,92 với lưu lượng trung bình của trạm. Mô hình đã học một "mức lưu lượng riêng" cho từng trạm ([figures/embeddings_pca.png](figures/embeddings_pca.png)).

## Tệp

- Mã: [`scripts/extension/lsttn_plus/`](../../../scripts/extension/lsttn_plus/), gồm `extract_long_cache.py`, `train_lsttn_plus.py`, `verify_cache.py`, `analyze_lsttn_plus.py` và `measure_cost.py`.
- Số liệu: `summary.csv/json`, `test_metrics_by_run.csv`, `bootstrap.json`, `hourly_mae.csv`, `node_gain.json`, `cost.json`.
- Cache, checkpoint và dự báo của từng run nằm trong `.local_checks/lsttn_plus_v1/`; thư mục này không được đưa lên Git.

## Hạn chế

- Dùng một checkpoint backbone duy nhất (epoch 68). Các seed chỉ phản ánh biến thiên của phần fine-tune.
- Cache được tính ở chế độ eval nên không có dropout của Transformer. Khối dilated conv dài hạn được giữ cố định.
- Huấn luyện dùng AMP; bản tái hiện gốc dùng FP32.
- Ensemble làm tăng chi phí suy luận phần head. Ước tính khoảng 111 ms cho Transformer cộng 10 ms cho mỗi thành viên; con số này chưa được đo trực tiếp.
- Giao thức chia dữ liệu giữ nguyên bản gốc, có 11 nhãn chồng ở mỗi ranh giới.
