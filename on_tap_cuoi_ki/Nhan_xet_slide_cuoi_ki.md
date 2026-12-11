# Nhận xét slide cuối kì LSTTN

## Kết luận chung

Khung bài tốt: đi từ bối cảnh, phương pháp, thực nghiệm đến mở rộng; số liệu chính (bảng PEMS08, residual head, gate) khớp với file kết quả trong repo. **Chưa nên đem trình bày ngay** vì có vài chỗ sai sự thật và thiếu hai yêu cầu của môn: *giải thích lí do đề xuất và ngưỡng thực nghiệm*, *phân tích tài liệu liên quan*.

## A. Phải sửa (sai hoặc dễ bị bắt lỗi)

| Mã | Slide | Vấn đề (đã đối chiếu) | Sửa thành |
|---|---|---|---|
| A1 | 4 | Ghi đầu vào là Flow, Occupancy, Speed. `datasets/PEMS08/data.pkl` có 3 kênh: **Flow, thời điểm trong ngày, thứ trong tuần**. | "Mỗi 5 phút, mỗi trạm có Flow kèm 2 mã thời gian. Nhánh ngắn dùng Flow + giờ trong ngày; nhánh dài chỉ dùng Flow." Sửa cả `protocol.md`. |
| A2 | 8 | "471 giây/epoch" không khớp tổng 16 giờ 35 phút. Log: train ≈ 468 s, validation ≈ 127 s; cả run 59.704 s. | "≈ 468 s train + 127 s validation mỗi epoch; tổng ≈ 16 giờ 35 phút". |
| A3 | 11 | Biểu đồ cột **không khớp** `hourly_metrics.csv`. Ví dụ số thật: 8h = 19,40 cao hơn 12h = 16,70, hình đang vẽ ngược lại. Thiếu trục y và mốc dự báo. | Thay bằng `results/extension/error_analysis/03_hourly_errors.png`, hoặc vẽ lại từ số ở cuối file này. Ghi "mốc 60 phút". Câu "người dân đổ ra đường" ghi là *giả thuyết*. |
| A4 | 12 | "Xáo trộn thứ tự lịch sử dài" sai: code lấy lịch sử dài của **cửa sổ khác**. "+15,8% thông tin" sai: đó là **MAE tăng 15,8%**. | "Ghép nhầm lịch sử dài của cửa sổ khác"; "Thay lịch sử dài bằng hồ sơ lịch: MAE tăng 15,8%". Ghi 256 cửa sổ; chi phí đo trên RTX 3050, batch 1. |
| A5 | 15 | "Vài nghìn tham số": thật ra **1.324**. "An toàn, không làm hỏng kết quả cũ": khởi tạo 0 chỉ bảo đảm **điểm xuất phát**; MAPE 30 phút trung bình 3 seed còn xấu đi (9,93% → 10,00%). | "Head 1.324 tham số, train 9–25 giây trên đặc trưng đã cache. Khởi đầu đúng bằng baseline; MAE giảm nhẹ 0,26–0,65%, chưa kiểm định thống kê." |
| A6 | 17 | **STAEformer không nằm trong 56 tài liệu tham khảo của LSTTN.** | Đưa sang nhóm "công trình tham khảo thêm" hoặc thay bằng DSTET [52] hay Informer [33]. |
| A7 | 17 | Bài trích dẫn LSTTN: tôi xác nhận được Zhang 2025 (tham khảo [13]) và Liu 2025 (tham khảo [18]). Li 2026 có tồn tại nhưng tôi chưa xác nhận nó trích LSTTN. Wei 2026 tôi không mở được trang bài. | Tự mở danh mục tham khảo của Li và Wei; không xác nhận được thì bỏ. |
| A8 | 2 | Biểu đồ dưới không có tên, không rõ nguồn. "Cả 2 thông tin" nhưng liệt kê 3. | Ghi tên và nguồn từng hình (hình dưới nếu chỉ minh họa thì ghi "minh họa"). Sửa thành "đồng thời cả ba". |
| A9 | 3 | "Kalma Filter"; "RNN/Transformer chậm bậc hai". | "Kalman Filter"; "RNN phải xử lý tuần tự; self-attention tốn bộ nhớ bậc hai". |
| A10 | 13 | "Phát hiện lỗi / Bản sửa" mạnh quá vì chưa train lại. | "Điểm cần kiểm chứng: phép co chỉ số"; thêm dòng "Ảnh hưởng đến MAE: chưa đo". |
| A11 | 19 | "Đánh giá đa seed": chỉ đa seed cho head và gate, backbone 1 seed. Không có con số kết luận. | Ghi MAE 13,40 / 14,19 / 15,39; head giảm nhẹ; gate đánh đổi theo mốc; "đa seed cho phần mở rộng". |

## B. Còn thiếu so với yêu cầu

| Mã | Thiếu | Đề xuất |
|---|---|---|
| B1 | **Lí do đề xuất và ngưỡng chọn thực nghiệm** | Thêm 1 slide trước Residual Head (nội dung ở mục C). |
| B2 | Đóng góp chính của bài báo, bố cục | Thêm 1 slide sau "Khoảng trống". |
| B3 | Slide 17 chỉ liệt kê tên bài | Đổi thành bảng "bài đó làm gì / hơn gì LSTTN / hạn chế". |
| B4 | PEMS08: chính bài gốc **thua** Graph WaveNet và DSTET về MAE | Ghi 1 dòng ở slide 10: GWNet 13,03/13,55/14,34; DSTET 12,25/13,21/14,11; LSTTN gốc 13,17/13,71/14,54 (cả ba mốc GWNet đều thấp hơn). |
| B5 | Gate không có kết luận | "Xấu hơn ở 15′ (+0,49%) và 30′ (+0,39%), tốt hơn nhẹ ở 60′ (−0,26%): chưa tốt hơn tổng thể." |
| B6 | XAI (slide 14) đứng trước Residual Head (slide 15) nên người nghe chưa biết đang giải thích cái gì | Đảo thứ tự: Head → Gate → XAI. |
| B7 | Repo đã có IG trên **nhánh ngắn của toàn LSTTN** nhưng slide chưa dùng | Thêm vào slide XAI: tỉ trọng \|IG\| của Flow 83,7% / 80,6% / 74,7% (15/30/60′), còn lại là giờ trong ngày; riêng bước gần nhất chiếm 33,7% / 26,6% / 32,6%. 32 cửa sổ, 20 bước; sai số completeness trung bình 0,148, lớn nhất 1,26. |
| B8 | Công cụ, link GitHub | Slide thiết lập: Python 3.9, PyTorch 1.8.1, EasyTorch 1.3.2, github.com/hnahk05/predictiveDA. |
| B9 | Liên hệ nghiên cứu của sinh viên, liên hệ thực tế | Slide hạn chế: thêm "Em rút ra / em sẽ làm tiếp gì" và 1 ví dụ ứng dụng ở Việt Nam. |

## C. Nội dung gợi ý cho slide "Vì sao đề xuất, chọn ngưỡng thế nào"

**Vì sao:** backbone train mất khoảng 16 giờ 35 phút, nên thử cải thiện bằng phần nhỏ gắn sau mô hình đã đóng băng. Residual head sửa phần sai còn lại. Gate thử thay cách ghép cố định bằng cách trộn theo bối cảnh.

| Lựa chọn | Giá trị | Lí do trình bày được |
|---|---|---|
| Độ rộng head | thử 16 và 32, chọn 32 | MAE validation nội vùng thấp hơn (14,6685 so với 14,6746), chênh rất nhỏ |
| Head: Adam | lr 0,001; weight decay 0,0001; batch 64; ≤12 epoch; patience 3 | mạng nhỏ; dừng sớm tránh học quá; khóa trước khi mở test |
| Gate | ≤50 epoch; patience 6; 51.468 tham số | nhiều tham số hơn head nên cho nhiều epoch hơn |
| Seed | 0, 1, 2; seed 0 khai báo trước | đo dao động, không chọn seed theo test |
| Chọn mô hình | bỏ nhãn chồng khỏi validation | giảm rò rỉ giữa các tập |
| XAI | 16 cửa sổ cách đều | chọn trước khi xem lỗi test; giới hạn chi phí |
| IG | 64 và 256 bước; sai số ≤ 0,05 xe + 1%; lệch L1 ≤ 5% | đặt trước khi xem kết quả; đây là ngưỡng quy ước, không phải chuẩn lý thuyết |

Ngưỡng của LSTTN: 4032 bước = 14 ngày (đủ lấy mốc cách 1 tuần); đoạn 12 bước = 1 giờ; che 75% (dữ liệu dư thừa, theo ý tưởng MAE); d = 96 (để khớp trọng số công bố, bài báo ghi 64).

## D. Bảng tài liệu liên quan (cho slide 17)

| Công trình | Ý chính | So với LSTTN |
|---|---|---|
| STEP (KDD 2022), được LSTTN trích | Tiền huấn luyện che đoạn, học thêm cấu trúc đồ thị | Hơn: học đồ thị từ lịch sử dài. LSTTN thêm nhánh xu hướng và chu kỳ riêng |
| Graph WaveNet (IJCAI 2019), được trích | Tích chập giãn cách + đồ thị thích nghi | Nhẹ hơn (0,99M so với 2,19M tham số trên METR-LA); chỉ nhìn 1 giờ |
| DSTET (Applied Intelligence 2023), được trích | Transformer tách nhúng không gian, thời gian | Tốt nhất trên PEMS08 trong bảng bài báo |
| MAE (CVPR 2022), được trích | Che 75% ảnh rồi khôi phục | Nguồn ý tưởng che 75% |
| ImPreSTDG (Sci. Reports 2025), trích LSTTN | Tiền huấn luyện với Mamba + giải mã khuếch tán | Hướng giảm chi phí chuỗi dài; bộ dữ liệu khác nên không so số trực tiếp |
| MSAGAFormer (J. Zhejiang Univ. 2025), trích LSTTN | Attention đồ thị + attention thời gian đa thang | Quan hệ không gian động; đánh giá trên PEMS04/08 |

## E. Bố cục đề xuất (20 slide nội dung, không tính bìa và cảm ơn)

| # mới | Nội dung | Slide cũ | Phút |
|---|---|---|---|
| 1 | Bìa | 1 | 0:15 |
| 2 | Bối cảnh | 2 | 0:45 |
| 3 | Khoảng trống | 3 | 0:40 |
| 4 | **Mới:** đóng góp + bố cục | | 0:30 |
| 5 | Phát biểu bài toán, dữ liệu | 4 | 0:45 |
| 6 | Kiến trúc | 5 | 0:45 |
| 7 | Masked Subseries Transformer | 6 | 0:50 |
| 8 | Ba nhánh | 7 | 0:55 |
| 9 | Tài liệu liên quan (bảng) | 17 | 0:45 |
| 10 | Thiết lập, công cụ | 8 | 0:35 |
| 11 | Độ đo, đối chứng | 9 | 0:35 |
| 12 | Kết quả | 10 | 0:55 |
| 13 | Sai số theo giờ | 11 | 0:35 |
| 14 | Độ nhạy, chi phí | 12 | 0:40 |
| 15 | Phép tích chập đồ thị | 13 | 0:40 |
| 16 | **Mới:** lí do, ngưỡng | | 0:40 |
| 17 | Residual Head | 15 | 0:45 |
| 18 | Gate | 16 | 0:40 |
| 19 | XAI | 14 | 0:45 |
| 20 | Hạn chế, Việt Nam, liên hệ bản thân | 18 | 0:30 |
| 21 | Kết luận | 19 | 0:25 |
| 22 | Cảm ơn | 20 | 0:05 |

Tổng khoảng 14 phút. Nhớ đánh lại số trang.

## F. Số MAE theo giờ, mốc 60 phút (giờ 0 đến 23)

9,52; 7,51; 7,05; 7,69; 11,47; 14,70; 18,06; 21,21; 19,40; 16,78; 16,86; 16,86; 16,70; 17,51; 19,09; 19,08; 18,92; 18,75; 18,40; 16,41; 15,48; 15,46; 13,97; 11,59.

## G. Ngoài slide: việc gấp trước khi nộp

1. Báo cáo còn chỗ trống: mục 4.2 `[NÊU CÁCH XỬ LÝ THEO MÃ...]`, `[ĐỘ ĐO XÁC THỰC: NÊU RÕ]`; mục 4.5 `[XÁC NHẬN MỐC]`. Thông tin để bạn tự viết: cửa sổ thiếu lịch sử được thay bằng tensor 0 (4.020/10.700 cửa sổ train); checkpoint chọn theo MAE validation có mask nhãn 0; mốc là 60 phút.
2. Báo cáo còn trích dẫn lỗi `[? ]` (mục 2.2 và 2.7).
3. Tài liệu [1] ghi sai tên tác giả. Đúng: Qinyao Luo, Silu He, Xing Han, Yuhan Wang, Haifeng Li.
4. Lời cam đoan của bản cuối kì vẫn ghi "báo cáo giữa kỳ".
5. Báo cáo **chưa có bảng kết quả Residual Head và Gated Fusion**, trong khi đây là phần "đề xuất cải thiện".
6. GitHub: `results/extension/gated_fusion_v1/` và `scripts/extension/run_gated_fusion_pems08.py` **chưa commit**; còn thay đổi chưa commit ở README, `.gitignore`, `extension_C0_C8/README.md`, `questions.md`.
