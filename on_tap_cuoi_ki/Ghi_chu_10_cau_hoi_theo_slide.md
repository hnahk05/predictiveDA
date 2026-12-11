# Ghi chú 10 câu hỏi: câu trả lời, slide, file dẫn chứng

Đường dẫn tính từ thư mục gốc dự án. Bản giải thích dài: on_tap_cuoi_ki/Tra_loi_10_cau_hoi_cuoi_ki.md

## 1. Vì sao ghép H_long, H_week, H_day trước rồi mới ghép H_short? (Slide 7)
**Trả lời:** Ba đặc trưng đầu cùng lấy từ lịch sử dài qua Transformer, H_short đến từ Graph WaveNet. Gộp nhóm lịch sử trước (32+32+32=96 lên 128 chiều) để cân với H_short 128 chiều. Đây là cách em hiểu thiết kế; em chưa chạy đối chứng ghép một lần.
**File:** models/lsttn.py (dòng 128-139 khai báo hai MLP, dòng 241 và 257 chạy); configs/PEMS08/forecasting.py (kích thước)

## 2. Che 75% khi pretrain, không che khi dự báo, sao vẫn dùng được? (Slide 6)
**Trả lời:** Encoder chỉ nhận các đoạn thật (84 đoạn khi pretrain, 336 khi dự báo); mask token chỉ vào decoder. Self-attention chạy được với số đoạn khác nhau, và các nhánh phía sau được train trên biểu diễn không che. Vẫn có thể có lệch phân bố, em chưa đo riêng.
**File:** models/transformer.py (_forward_pretrain dòng 116, _forward_backend dòng 148)

## 3. Giờ 7 lỗi cao hơn giờ 15, "đông xe thì lỗi lớn" còn đúng không? (Slide 11)
**Trả lời:** Đúng như một xu hướng chung, không phải quy tắc tuyệt đối. Ở 60 phút, MAE nhóm lưu lượng cao nhất là 22,20, thấp nhất là 8,27. Nhưng 7h (khoảng 274 xe trên test) có MAE 21,21, còn 15h (khoảng 333 xe) là 19,08. Có thể do 7h giao thông đổi nhanh; đây là giả thuyết chưa kiểm định.
**File:** results/extension/error_analysis/flow_quantile_metrics.csv; hourly_metrics.csv

## 4. Online mỗi 5 phút có cần tính lại 336 đoạn không? (Slide 12)
**Trả lời:** Muốn đúng như mô hình hiện tại thì phải tính lại: cửa sổ trượt 1 bước làm ranh giới đoạn dịch đi, và attention phụ thuộc cả cửa sổ. Một lần mất 118 ms so với chu kỳ 300 giây nên chưa cần tối ưu. Có thể cache theo từng vị trí lệch hoặc cập nhật mỗi giờ, nhưng em chưa đo.
**File:** results/extension/inference_cost_v2.csv; utils/transformer_cache.py; models/transformer.py

## 5. Residual head sửa được lỗi nào, không sửa được lỗi nào? (Slide 14)
**Trả lời:** Có thể sửa lệch có quy luật theo dự báo gốc, flow 1 giờ gần nhất và thời điểm. Khó sửa lỗi cần thông tin nó không nhận: trạm lân cận, lịch sử nhiều ngày, nguyên nhân sự cố. Trọng số dùng chung cho 170 trạm. Mã ngày là ngày tương đối theo chỉ số.
**File:** extension_C0_C8/pipeline.py (features dòng 111, Head dòng 186); extension_C0_C8/README.md

## 6. Sao biết cải thiện 0,1 xe không do may mắn hay nhìn test nhiều lần? (Slide 14)
**Trả lời:** Em chưa khẳng định được. Cấu hình head chọn bằng validation, 3 seed đều giảm MAE. Nhưng 3 seed chỉ của head, backbone có một lần chạy, test còn dùng cho thí nghiệm khác, và head chưa có kiểm định thống kê.
**File:** extension_C0_C8/run_v2/test_metrics.csv; test_seed_summary.csv; extension_C0_C8/protocol_v2.json

## 7. Khác biệt đến từ gate hay từ train lại đầu dự báo? (Slide 15)
**Trả lời:** Không tách được vì đổi hai thứ cùng lúc. Cần thêm đối chứng: cùng đầu dự báo mới nhưng G cố định 0,5; và gate bỏ mã thời gian. Em chưa chạy.
**File:** results/extension/gated_fusion_v1/report.md; scripts/extension/run_gated_fusion_pems08.py

## 8. Che bằng 0 hay bằng trung bình train, tin cái nào? (Slide 16)
**Trả lời:** Ưu tiên trung bình train vì gần dữ liệu thật hơn, nhưng cả hai đều là giá trị nhân tạo. Chỉ kết luận phần giống nhau: ở 60 phút, che dự báo gốc làm MAE tăng nhiều nhất (+1,095 khi che bằng 0; +0,258 khi che bằng trung bình).
**File:** extension_C0_C8/run_v2/xai_summary.csv

## 9. Vì sao dùng 2 phương pháp XAI? (Slide 16, 17)
**Trả lời:** Occlusion đo thay đổi khi che một nhóm; IG chia thay đổi đầu ra so với mốc cho từng đầu vào. Hai cách cùng cho thấy dự báo gốc là nhóm lớn nhất nên kết luận chắc hơn. Cả hai phụ thuộc giá trị mốc, chỉ xét head trên 16 cửa sổ, không chứng minh nhân quả.
**File:** extension_C0_C8/ig_head.py; pipeline.py (xai dòng 411); run_v2/ig_results.json; run_v2/xai_summary.csv

## 10. Dự báo trực tiếp 12 bước khác đệ quy chỗ nào? (Slide 4)
**Trả lời:** Trực tiếp: một lần chạy ra cả 12 bước, không lấy dự báo bước trước làm đầu vào. Đệ quy: dự báo từng bước rồi đưa lại vào, nên sai số có thể cộng dồn và phải chạy nhiều lần. Trực tiếp không ép 12 bước nhất quán theo kiểu bước sau dựa vào bước trước, dù chúng dùng chung các lớp ẩn.
**File:** models/lsttn.py (self.mlp dòng 133-139, đầu ra pre_len=12); configs/PEMS08/forecasting.py
