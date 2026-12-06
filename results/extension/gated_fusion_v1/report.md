# Gated Time-Aware Fusion trên PEMS08

## Tóm tắt

Đã chạy đối chứng trên 3.566 cửa sổ test. Biến thể Gated Time-Aware Fusion **không cải thiện MAE đồng đều theo horizon**: MAE trung bình ba seed xấu hơn ở 15 và 30 phút, tốt hơn nhẹ ở 60 phút. Vì vậy kết quả ủng hộ một đánh đổi theo horizon, không chứng minh fusion mới tốt hơn LSTTN nói chung.

## Phạm vi biến thể

- Checkpoint LSTTN tái hiện epoch 68 được giữ cố định; các biểu diễn nhánh ngắn và dài được trích xuất một lần.
- Nhánh `H_short` và `H_long` được cache riêng ở FP16 rồi chuyển về FP32 khi huấn luyện gate.
- Chỉ gate và đầu dự báo mới được huấn luyện. Backbone/branch encoder không fine-tune; đây không phải huấn luyện lại LSTTN end-to-end.
- Gate dùng `[H_short, H_long, E_time]`, với 4 đặc trưng sin/cos của pha ngày/tuần tương đối từ index; gate sigmoid theo kênh, chia sẻ giữa các nút.
- Fusion: `G*H_short + (1-G)*H_long`; đầu dự báo `Linear(128,128) → ReLU → Linear(128,12)`.
- 51.468 tham số trainable mới; Adam, learning rate 0,001, weight decay 0,0001, batch 64, tối đa 50 epoch, patience 6; seed 0, 1, 2.
- Chọn epoch bằng MAE validation nội vùng trên toàn 12 bước. Seed 0 được khai báo trước là seed chính; không chọn seed theo test.

## Kết quả test

MAE/RMSE tính theo Flow (xe/trạm/5 phút); MAPE theo %. So sánh baseline và trung bình ba lần huấn luyện gate:

| Horizon | LSTTN baseline MAE / RMSE / MAPE | Gated mean 3 seed MAE / RMSE / MAPE | Δ MAE tương đối |
|---:|---:|---:|---:|
| 15 phút | 13,400 / 21,645 / 8,992% | 13,466 / 21,606 / 9,193% | +0,49% (xấu hơn) |
| 30 phút | 14,193 / 23,489 / 9,928% | 14,249 / 23,403 / 10,140% | +0,39% (xấu hơn) |
| 60 phút | 15,388 / 25,569 / 11,378% | 15,347 / 25,332 / 11,267% | −0,26% (tốt hơn nhẹ) |

Seed 0 (đã khóa trước test) có MAE 13,429 / 14,269 / 15,350 ở 15 / 30 / 60 phút. Cả ba seed đều có MAE cao hơn baseline tại 15 và 30 phút, và thấp hơn baseline một lượng nhỏ tại 60 phút. Seed-to-seed variability chỉ phản ánh việc khởi tạo/huấn luyện gate và đầu dự báo; backbone chỉ có một checkpoint.

Bootstrap ghép cặp theo block 12 cửa sổ, 2.000 lần, trên seed 0 cho mức giảm MAE `baseline − gate`: 15 phút −0,030 [−0,050; −0,009], 30 phút −0,076 [−0,102; −0,050], 60 phút +0,038 [0,0005; 0,073]. Khoảng này mô tả biến thiên theo block cửa sổ của seed 0; không bao gồm bất định giữa các lần huấn luyện và mức tăng ở 60 phút rất nhỏ.

RMSE trung bình gate thấp hơn baseline ở cả ba horizon; MAPE lại cao hơn ở 15/30 phút và thấp hơn nhẹ ở 60 phút. Do đó không nên chỉ chọn một metric hoặc một horizon để tuyên bố chiến thắng.

## Kết luận để trình bày

Kết luận phù hợp: **“Gated fusion đã được triển khai và đánh giá trên biểu diễn hai nhánh đóng băng. Kết quả cho thấy đánh đổi theo horizon: 15/30 phút không cải thiện MAE, 60 phút cải thiện nhẹ. Thí nghiệm chưa chứng minh lợi ích tổng thể; cần fine-tune end-to-end, ablation bỏ mã thời gian và lặp nhiều checkpoint/backbone seed.”**

Đề xuất 1% giảm MAE tương đối xuất hiện trong bản kế hoạch ban đầu nhưng không được ghi thành tiêu chí khóa trong `protocol.json`; không gọi đó là ngưỡng preregistered. Kết quả giảm 0,26% ở 60 phút dù sao cũng nhỏ hơn 1%, còn 15/30 phút không đạt hướng cải thiện.

## Hạn chế

1. Backbone và hai nhánh đặc trưng bị đóng băng; chưa đo tác động khi fine-tune LSTTN cùng gate.
2. Checkpoint gốc duy nhất được dùng, nên ba seed không phải ba lần huấn luyện LSTTN độc lập.
3. Cache biểu diễn lưu FP16 rồi chuyển FP32; đây là lựa chọn giảm I/O/dung lượng, có thể tạo sai số lượng tử hóa nhỏ.
4. Mã thời gian biểu diễn pha ngày/tuần tương đối theo index, chưa xác minh là giờ địa phương/lịch thực.
5. Test kế thừa giao thức PEMS08 của dự án; checkpoint gốc được chọn theo protocol validation có nhãn chồng trước đó. So sánh gate/baseline trong lần chạy này dùng cùng cửa sổ và nhãn.
6. Gate trung bình khoảng 0,506–0,511 trên toàn tensor; giá trị trung bình toàn cục không chứng minh cơ chế học được chuyên gia thời gian có ý nghĩa. Cần phân tích theo nút, horizon và tình huống trên validation.

## Tệp bằng chứng

- Lệnh chạy: `python scripts/extension/run_gated_fusion_pems08.py --batch-size 1`
- Giao thức: `protocol.json`; lựa chọn trước test: `selection_locked.json` (cache/checkpoint tại `.local_checks/gated_fusion_v1/`).
- Metric theo seed: `test_metrics_by_seed.csv`; bảng seed chính: `test_primary_seed0.csv`.
- Tổng hợp và bootstrap: `test_summary.json`; epoch/validation theo seed: `validation_summary.json`.
- Cache, checkpoint seed và hash lưu dưới `.local_checks/gated_fusion_v1/`, thư mục local bị loại khỏi Git.
