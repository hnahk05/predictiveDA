# 20 câu hỏi phản biện và gợi ý trả lời

**1. LSTTN giải quyết vấn đề gì?**
Mô hình đồ thị thường chỉ nhìn 1 giờ nên khó thấy xu hướng và chu kỳ. LSTTN thêm 14 ngày lịch sử, nén thành 336 đoạn, rồi kết hợp với nhánh 1 giờ gần nhất.

**2. Vì sao chia đoạn 12 bước, không đưa thẳng 4032 bước?**
Self-attention tốn bộ nhớ theo bình phương độ dài. 4032 → 336 token giảm số cặp attention 144 lần. Một đoạn 1 giờ cũng mang nghĩa hơn một điểm 5 phút.

**3. Vì sao che 75%?**
Dữ liệu giao thông liên tục, dư thừa; che ít thì chỉ cần nội suy. Che nhiều buộc mô hình học ngữ cảnh. Ngưỡng này theo bài báo, em không khảo sát lại.

**4. Lúc dự báo có che không? Em có tự pretrain không?**
Không che. Em không pretrain lại, dùng trọng số tác giả và đóng băng. Vì vậy kết quả là tái hiện **giai đoạn dự báo**. Phạm vi dữ liệu tác giả dùng để pretrain em chưa kiểm chứng được.

**5. Lấy chu kỳ ngày và tuần thế nào?**
Lấy biểu diễn đoạn cách đoạn cuối 24 giờ (chỉ số −25) và 168 giờ (−169), đưa qua mô-đun đồ thị.

**6. `bnh,nm->bnh` sai ở đâu?**
Chỉ số m bị cộng dồn nhưng đầu ra vẫn theo n, nên đặc trưng trạm n chỉ nhân tổng hàng n, không lấy từ trạm khác. Muốn lan truyền n→m cần `->bmh`. Nhánh Graph WaveNet vẫn trộn đúng.

**7. Sao không sửa rồi train lại?**
Mục tiêu chính là tái hiện đúng mã công bố; train lại tốn khoảng 16 giờ 35 phút. Vì chưa train đối chứng, em không kết luận bản sửa tốt hơn hay xấu hơn.

**8. Vì sao kết quả kém bài gốc (15,39 so với 14,54)?**
Có khác biệt cấu hình (width 96, hidden 32/32 so với 64, 4/4), môi trường, và chỉ một lần chạy. Em chưa có thí nghiệm tách riêng nên chưa khẳng định nguyên nhân.

**9. Trên PEMS08, LSTTN có tốt nhất không?**
Không. Theo chính bảng bài báo, DSTET (12,25/13,21/14,11) và Graph WaveNet (13,03/13,55/14,34) đều có MAE thấp hơn LSTTN gốc (13,17/13,71/14,54) ở cả ba mốc. Bản tái hiện (15,39 ở 60′) cũng cao hơn. Vì vậy em không nói LSTTN tốt nhất trên PEMS08.

**10. Vì sao chỉ tự chạy Persistence và HA?**
Đó là hai mốc sàn đại diện cho "trạng thái hiện tại" và "quy luật lịch". Chúng không đủ để chứng minh hơn các mô hình sâu; số mô hình sâu em chỉ trích từ bài báo, không tự tái hiện.

**11. Vì sao HA gần như không đổi theo mốc, còn Persistence xấu nhanh?**
HA chỉ phụ thuộc lịch của thời điểm đích. Persistence giữ giá trị cũ, càng xa càng lệch.

**12. MAE, RMSE, MAPE khác gì? Sao 2 giờ MAE thấp mà MAPE cao?**
MAE là sai lệch trung bình; RMSE phạt nặng lỗi lớn; MAPE là sai lệch tương đối. 2 giờ ít xe nên sai ít xe nhưng chiếm tỉ lệ lớn (MAPE khoảng 15,9% ở mốc 60 phút).

**13. Chia dữ liệu có rò rỉ không?**
Có 11 thời điểm nhãn chung ở mỗi ranh giới, do cửa sổ trượt giữ theo repo. Ảnh hưởng dự kiến nhỏ nhưng chưa đo. Khi chọn head và gate em đã bỏ nhãn chồng khỏi validation.

**14. Những mẫu đầu không đủ 14 ngày thì sao?**
Code thay toàn bộ lịch sử dài bằng 0. Có 4.020/10.700 cửa sổ train như vậy; validation và test đủ lịch sử. Đây là hạn chế, nên thử bỏ các mẫu này hoặc thêm cờ đánh dấu.

**15. Residual head cải thiện rất ít, có ý nghĩa không?**
MAE trung bình 3 seed giảm 0,048 / 0,036 / 0,100 xe (0,26–0,65%). Ba seed ổn định nhưng chỉ đo dao động của head trên một backbone; chưa kiểm định thống kê cho head. Em coi là cải thiện nhỏ với chi phí thấp, không phải đột phá. MAPE 30 phút còn xấu đi.

**16. Head học trên dự báo in-sample thì có vấn đề gì?**
Sai số của backbone trên train nhỏ và có phân bố khác lúc test, nên head học phần sửa chưa sát. Cách chuẩn hơn là out-of-fold, nhưng phải train backbone nhiều lần.

**17. Gate có tốt hơn không?**
Không đồng đều: MAE xấu hơn 0,49% và 0,39% ở 15, 30 phút; tốt hơn 0,26% ở 60 phút. Gate trung bình khoảng 0,5, chưa chứng minh nó học được chuyên biệt theo thời gian. Chỉ train gate và đầu dự báo, không train end-to-end.

**18. Integrated Gradients là gì, completeness nghĩa là gì?**
IG đi từ đầu vào tham chiếu đến đầu vào thật, cộng dồn gradient rồi nhân độ chênh. Completeness: tổng đóng góp phải gần bằng chênh lệch đầu ra. Em kiểm bằng ngưỡng 0,05 xe + 1% và so 64 với 256 bước.

**19. XAI cho thấy gì và không cho thấy gì?**
Head nhạy nhất với dự báo gốc (che bằng 0 ở 60 phút: MAE +1,10 trên 16 cửa sổ). IG nhánh ngắn của toàn LSTTN cho thấy Flow chiếm phần lớn, bước gần nhất nổi bật. Không chứng minh nhân quả; phụ thuộc giá trị tham chiếu; nhánh dài chưa được quy gán.

**20. Triển khai thực tế, nhất là ở Việt Nam, được không?**
Suy luận khoảng 0,12 giây cho 170 trạm trên GPU laptop, nhanh hơn chu kỳ 5 phút. Rào cản: cần cảm biến ổn định đủ 14 ngày, nhiều xe máy, đồ thị đường khác. Phải thu dữ liệu (camera, GPS), huấn luyện lại, xử lý thiếu dữ liệu; biểu diễn của đoạn cũ có thể cache để giảm chi phí.
