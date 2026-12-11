# Câu hỏi phản biện nâng cao (theo slide)

Mỗi câu gồm: gợi ý trả lời và **câu vặn thêm**. Chỗ nào chưa có thí nghiệm, hãy nói thẳng "em chưa đo".

## I. Bài toán và kiến trúc

**1. (Slide 3–5) LSTTN dùng 14 ngày, nhưng Historical Average dùng toàn bộ lịch train theo lịch. Vậy mạng sâu hơn HA ở thông tin nào?**
HA chỉ lấy trung bình theo trạm và thời điểm lịch, không biết hôm nay đang lệch ra sao. LSTTN thấy trạng thái 1 giờ gần nhất, diễn biến 14 ngày và quan hệ giữa trạm. Số liệu: MAE 60′ 15,39 so với 23,23.
*Vặn:* Phần nào tạo ra chênh lệch? → Chưa tách được vì em không train ablation.

**2. (Slide 7) Nhánh chu kỳ lấy đoạn −25 và −169. Chúng có đúng là "cùng giờ với thời điểm cần dự báo" không?**
Không hẳn. Đoạn −1 là giờ `[t−1h, t)`. Đoạn −25 là `[t−25h, t−24h)`, tức cùng giờ hôm qua của **giờ vừa quan sát**. Cùng giờ hôm qua của **giờ cần dự báo** `[t, t+1h)` là đoạn −24. Tương tự với −169 và −168. Đây là cách mã công bố chọn.
*Vặn:* Đổi sang −24, −168 có tốt hơn không? → Em chưa thử; phải train lại phần dự báo và chọn trên validation.

**3. (Slide 6) Che 75% khi pretrain nhưng không che khi dự báo. Phân bố đầu vào của encoder thay đổi, sao biểu diễn vẫn dùng được?**
Khi pretrain encoder chỉ nhận 84/336 đoạn nhưng giữ vị trí gốc; khi dự báo nhận đủ 336. Attention xử lý được độ dài khác nhau, và các lớp phía sau được train trên đúng biểu diễn không che. Đó là cách làm theo MAE; em chưa đo riêng ảnh hưởng của chênh lệch này.
*Vặn:* Vì sao loss chỉ tính trên đoạn bị che? → Đoạn đã thấy thì chép lại được, không buộc học ngữ cảnh.

**4. (Slide 6–8) Đóng băng Transformer: biểu diễn có chắc cố định trong lúc train không?**
Trọng số cố định, nhưng ở chế độ `baseline` dropout trong Transformer vẫn bật khi `model.train()`, nên biểu diễn khi train có nhiễu, khi test thì không.
*Vặn:* Vậy cache được không? → Chỉ cache đúng nếu để Transformer ở eval (`fixed_eval`), khi đó khác hành vi mã gốc.

**5. (Slide 7) Ghép H_long, H_week, H_day qua MLP rồi mới ghép H_short. Vì sao không ghép một lần?**
Ghép hai tầng nén 96 chiều dài hạn thành 128 chiều trước, rồi cân với 128 chiều ngắn hạn. Đây là thiết kế của bài báo; không có thí nghiệm của em chứng minh tốt hơn ghép một lần.
*Vặn:* Cân bằng số chiều có bảo đảm cân bằng đóng góp không? → Không; trọng số tuyến tính quyết định.

## II. Dữ liệu và huấn luyện

**6. (Slide 8) 37,6% cửa sổ train có lịch sử dài toàn 0, còn validation và test thì đủ. Hệ quả?**
4.020/10.700 cửa sổ. Mô hình học trên một phân bố khác lúc test; nhánh dài ở các mẫu đó không mang tín hiệu. Giá trị 0 sau min-max còn không phải 0 xe. Nên thử loại mẫu hoặc thêm cờ thiếu; em chưa đo mức ảnh hưởng.

**7. (Slide 8) Learning rate ghi 0,005. Thực tế phần lớn thời gian train ở lr bao nhiêu?**
Milestone [1,18,36,54,72], gamma 0,5: lr giảm còn 0,0025 ngay sau epoch đầu, và cuối cùng khoảng 0,000156 sau mốc 72.
*Vặn:* Config có curriculum learning, em có dùng không? → Warm-up 100 epoch bằng tổng số epoch nên curriculum không kích hoạt.

**8. (Slide 9) Loss train, tiêu chí chọn checkpoint và MAE test dùng mask giống nhau không?**
Không hoàn toàn: loss train PEMS08 và MAE test tính cả nhãn 0; val_loss chọn checkpoint thì bỏ nhãn 0. RMSE bỏ 0, MAPE bỏ nhãn dưới 0,01. Cần nói rõ khi so sánh.
*Vặn:* So với số trong bài báo có công bằng không? → Chỉ khi cùng quy ước; em theo mã công bố, không kiểm chứng được quy ước của mọi baseline trích dẫn.

**9. (Slide 10) Em chỉ chạy một seed, chênh 15,39 và 14,54. Có kết luận "không tái lập được" không?**
Chưa. Chênh 0,85 xe (khoảng 5,8%), nhưng cấu hình khác (width 96, hidden 32/32 so với 64, 4/4) và chưa biết dao động giữa các seed. Kết luận đúng: đã tái hiện quy trình dự báo, chưa tái lập được con số.
*Vặn:* Cần thí nghiệm gì? → Nhiều seed, đúng cấu hình bài báo, tự pretrain.

**10. (Slide 8, 10) Checkpoint pretrain của tác giả có thể đã thấy dữ liệu test không?**
Em chưa kiểm chứng được tác giả pretrain trên khoảng nào. Trọng số nạp khớp kiến trúc không chứng minh điều đó. Muốn chắc chắn phải tự pretrain chỉ trên train.

## III. Phân tích kết quả

**11. (Slide 11) MAE giờ 7 cao nhất dù lưu lượng thấp hơn giờ 15. Vậy "đông xe thì lỗi lớn" còn đúng không?**
Mức lưu lượng ảnh hưởng mạnh (MAE 60′: nhóm Q4 22,20 so với Q1 8,27) nhưng không đủ giải thích. Giờ 7: 21,21 với flow trung bình khoảng 275; giờ 15 flow khoảng 329 mà lỗi thấp hơn. Khả năng do tốc độ thay đổi nhanh, đó là giả thuyết chưa kiểm định.
*Vặn:* Kiểm thế nào? → Chia theo độ biến thiên |y(t+12) − y(t)| và so MAE khi cố định mức lưu lượng.

**12. (Slide 12) Thay lịch sử dài bằng hồ sơ lịch chỉ làm MAE tăng 15,8%, nhưng ghép nhầm cửa sổ khác làm tăng 200%. Mâu thuẫn?**
Không. Hồ sơ lịch vẫn đúng giờ, đúng thứ, nên còn hợp lý. Cửa sổ khác mang thông tin **sai** và mâu thuẫn với nhánh ngắn. Hai phép đo trả lời hai câu hỏi khác nhau; cả hai đều có thể tạo đầu vào ngoài phân phối.
*Vặn:* Vậy nhánh dài đóng góp bao nhiêu phần trăm? → Không phép nào cho ra tỉ lệ đóng góp. Phải train lại khi bỏ nhánh.

**13. (Slide 12) Transformer chiếm 90% thời gian suy luận. Online mỗi 5 phút có cần tính lại cả 336 đoạn không?**
Patch embedding của đoạn cũ có thể tái dùng, nhưng cửa sổ trượt 1 bước làm ranh giới 12 bước dịch đi, và attention cùng vị trí thay đổi theo toàn chuỗi. Cache chỉ đúng hoàn toàn khi đầu vào dài trùng hệt; cache gần đúng cần đo sai lệch.
*Vặn:* Cách khác? → Lưu sẵn theo 12 pha lệch, cập nhật mỗi giờ (xấp xỉ), hoặc thay encoder tuyến tính hơn.

## IV. Phép tích chập đồ thị

**14. (Slide 13) Với ma trận đồ thị thật của PEMS08, einsum của tác giả làm gì?**
Mỗi trạm n chỉ nhân đặc trưng của chính nó với tổng hàng n của ma trận support. Support là ma trận chuyển tiếp **đã transpose**, nên tổng hàng không phải luôn bằng 1 (khoảng 0,25 đến 2,08). Tức là co giãn theo trạm, không trộn trạm. Ma trận kề đối xứng nên hai chiều xuôi, ngược cho cùng support.

**15. (Slide 13) Còn ma trận kề thích nghi và embedding nút trong nhánh chu kỳ?**
Softmax làm mỗi hàng có tổng 1, nên đầu ra bằng đúng đầu vào, không phụ thuộc embedding. Gradient của loss theo embedding đó bằng 0: tham số có mà không học được gì từ dữ liệu.
*Vặn:* Bài báo mô tả nhánh chu kỳ dùng đồ thị, vậy thì sao? → Với mã công bố, nhánh này không truyền thông tin giữa trạm. Em chưa biết tác giả chạy đúng bản này cho mọi số, và chưa train bản sửa. Quan hệ không gian vẫn có ở Graph WaveNet.

## V. Phần cải tiến

**16. (Slide 15) Residual head áp dụng riêng từng trạm. Nó sửa được loại lỗi nào, không sửa được loại nào?**
Sửa được sai lệch có quy luật theo dự báo gốc, Flow ngắn và pha thời gian (trọng số chung cho mọi trạm). Không dùng thông tin trạm lân cận hay lịch sử dài trực tiếp, nên khó sửa lỗi do lan truyền ùn tắc.
*Vặn:* Zero-init lớp cuối thì lớp đầu học thế nào? → Bước đầu chỉ lớp cuối có gradient khác 0; sau khi nó khác 0, lớp đầu bắt đầu nhận gradient.

**17. (Slide 15–16) Làm sao biết 0,1 xe cải thiện không phải do may mắn hoặc do nhìn test nhiều lần?**
Cấu hình và seed chính được khóa bằng validation. Nhưng cùng một test được dùng cho nhiều phần mở rộng, head chưa có kiểm định thống kê, backbone chỉ một. Nên coi là bằng chứng thăm dò.
*Vặn:* Cần gì thêm? → Bootstrap ghép cặp theo khối thời gian, nhiều backbone, một tập thời gian chưa từng dùng.

**18. (Slide 16) Gate thay cả cách trộn lẫn đầu dự báo mới. Khác biệt đến từ gate hay từ việc train lại đầu?**
Không tách được. Cần đối chứng: cùng đầu 128→128→12 train mới nhưng ghép cố định, và một bản gate bỏ mã thời gian.
*Vặn:* Gate trung bình 0,51 nói gì? → Gần giữa nhưng trung bình che mất phân bố; phải xem theo trạm, giờ, kênh.

**19. (Slide 16) Gate: RMSE giảm ở cả ba mốc nhưng MAE xấu hơn ở 15, 30 phút. Giải thích?**
RMSE nhạy với lỗi lớn. Kết quả gợi ý gate bớt một số lỗi lớn nhưng tăng nhẹ lỗi điển hình. Lưu ý RMSE còn dùng mask khác MAE. Em chưa phân tích phân bố lỗi để khẳng định.
*Vặn:* Bootstrap 60 phút khoảng [0,0005; 0,073] có ý nghĩa không? → Sát 0, chỉ cho seed 0, không gồm bất định huấn luyện; hiệu ứng rất nhỏ.

## VI. XAI và ứng dụng

**20. (Slide 14) Che bằng 0 và che bằng trung bình train cho kết quả khác nhau. Tin cái nào?**
Không cái nào là "đúng" tuyệt đối. Giá trị 0 có nghĩa khác nhau theo từng nhóm đặc trưng sau chuẩn hóa và dễ ra ngoài phân phối. Nên chỉ tin kết luận bền qua cả hai cách.

**21. (Slide 14) IG đạt completeness thì giải thích có đúng không?**
Completeness chỉ kiểm tích phân số cộng đủ chênh lệch đầu ra. Nó không kiểm tham chiếu hợp lý hay quan hệ nhân quả. IG trên head cũng chỉ giải thích phần hiệu chỉnh, không giải thích backbone.
*Vặn:* Output là Flow trung bình 170 trạm có hạn chế gì? (phần IG nhánh ngắn) → Che mất khác biệt giữa trạm; đóng góp trái dấu có thể triệt tiêu.

**22. (Slide 18) Đưa sang Hà Nội, thành phần nào dùng lại được?**
Kiến trúc và quy trình dùng lại được; thống kê chuẩn hóa, đồ thị, đầu dự báo phụ thuộc dữ liệu và số trạm phải làm lại. Trọng số Transformer có thể làm điểm khởi đầu để fine-tune, nhưng em chưa thử chuyển miền.
*Vặn:* Cảm biến mất dữ liệu vài giờ? → Hiện mã không có cơ chế mask riêng; cần cờ thiếu, và train mô phỏng mất dữ liệu.

## VII. Bổ sung: XAI, ngưỡng và cải tiến

**23. Vì sao dùng 2 phương pháp XAI? Một cái chưa đủ sao?**
Môn học yêu cầu một kỹ thuật XAI. Em dùng Occlusion trước vì không cần gradient và dễ hiểu, rồi dùng IG để đối chiếu. Cả hai cùng xếp dự báo baseline đứng đầu, nên kết luận không phụ thuộc một phương pháp.

**24. Sao chọn IG mà không chọn SHAP?**
IG tính nhanh bằng gradient và có tính chất đầy đủ để kiểm chứng số học. SHAP cần nhiều lần đánh giá mô hình và cũng phải chọn dữ liệu nền. Em chưa chạy SHAP nên không so sánh được.

**25. Che bằng 0 và bằng trung bình cho kết quả rất khác. Tin cái nào?**
Không tin độ lớn của cái nào. 0 trong không gian đặc trưng đã chuẩn hóa không phải 0 xe, dễ đưa đầu vào ra ngoài phân phối. Em chỉ dựa vào điều ổn định ở cả hai cách: nhóm baseline đứng đầu.

**26. Che từng nhóm một có bỏ sót tương tác giữa các nhóm không?**
Có. Dự báo baseline được tạo từ chính lịch sử ngắn nên hai nhóm trùng thông tin; che riêng một nhóm có thể đánh giá thấp nhóm kia. Em chưa che theo cặp nên chưa đo được.

**27. IG cho thấy Flow vừa đo không phải quan trọng nhất. Có mâu thuẫn với trực giác không?**
Không. Head nhận cả dự báo baseline, vốn đã chứa thông tin từ Flow gần nhất, nên Flow gần ít tác động thêm. Điều này chỉ đúng cho head, không đúng cho toàn LSTTN.

**28. Kết quả IG phụ thuộc điều gì chưa được kiểm soát?**
Em đã kiểm tra tính đầy đủ và độ ổn định giữa 64 và 256 bước. Em chưa kiểm tra mức phụ thuộc vào baseline (trung bình train theo trạm); đổi baseline có thể đổi kết quả.

**29. Sao chỉ dùng 16 cửa sổ?**
Chọn cách đều trước khi xem lỗi test để tránh chọn lọc. Có 2.720 đầu ra mỗi mốc, nhưng các trạm cùng cửa sổ phụ thuộc lẫn nhau nên ý nghĩa thống kê nhỏ hơn con số đó. Đây là kết quả thăm dò.

**30. Giải thích head có giúp hiểu LSTTN không?**
Chưa nhiều. Head chỉ có 1.324 tham số và dự báo baseline được giữ cố định. Em có IG nhánh ngắn trên toàn mô hình (Flow chiếm 75–84%), nhưng nhánh dài chưa được giải thích.

**31. Dung sai 0,05 xe + 1% và ngưỡng ổn định 5% dựa trên cơ sở nào?**
Là ngưỡng quy ước do em đặt trước khi xem kết quả, không phải chuẩn lý thuyết. Ở 60′, sai số lớn nhất 0,0536 vượt 0,05 nhưng vẫn đạt nhờ phần 1%.

**32. Chọn độ rộng head 32 thay vì 16 chỉ vì 14,6685 so với 14,6746?**
Đúng, chênh 0,006 xe là rất nhỏ, không có ý nghĩa thống kê. Em chọn theo quy tắc khóa trước (validation thấp hơn), không khẳng định 32 tốt hơn thật.

**33. Head học trên dự báo in-sample của backbone, còn test là ngoài mẫu. Có lệch phân bố không?**
Có. Sai số backbone trên train nhỏ hơn trên test nên head học phần sửa chưa sát. Cách đúng hơn là dự báo out-of-fold nhưng phải train lại backbone nhiều lần (16 giờ 35 phút mỗi lần).

**34. Cải thiện 0,26–0,65% có đáng triển khai không?**
Chi phí gần bằng 0 (head train 9–25 giây) nên không hại, nhưng em không nói đây là cải tiến rõ ràng: MAPE ở 30′ còn xấu đi và chưa kiểm định thống kê.

## VIII. Câu hỏi lý thuyết

**35. Vì sao self-attention cần mã hóa vị trí? Em dùng loại nào?**
Attention không phân biệt thứ tự: hoán vị các token thì đầu ra chỉ hoán vị theo. Muốn biết "trước/sau" phải cộng thêm thông tin vị trí. Mã nguồn dùng mã hóa vị trí học được (tối đa 1.000 vị trí), không phải sin/cos cố định.

**36. Độ phức tạp của attention là gì? Vì sao chia đoạn giúp?**
O(L²·d) theo độ dài chuỗi L. Chuỗi 4032 bước thành 336 đoạn làm L giảm 12 lần, số cặp attention giảm 144 lần. Cái giá là mất độ phân giải 5 phút bên trong mỗi đoạn.

**37. Che 75% khi huấn luyện trước có lý thuyết đỡ nào?**
Ý tưởng từ Masked Autoencoders: dữ liệu dư thừa cao thì che ít sẽ khôi phục bằng nội suy, không học cấu trúc. Che nhiều buộc mô hình học ngữ cảnh dài. Bài báo dùng tỉ lệ này; em không khảo sát lại tỉ lệ khác.

**38. Pretraining tự giám sát khác huấn luyện có giám sát chỗ nào? Vì sao đóng băng?**
Tự giám sát học biểu diễn từ chính dữ liệu, không cần nhãn dự báo. Đóng băng giữ biểu diễn đã học và giảm chi phí, nhưng biểu diễn không thích nghi với nhiệm vụ dự báo; fine-tune có thể tốt hơn nhưng tốn hơn và dễ quá khớp.

**39. Tích chập giãn (dilated) làm gì? Khác tích chập thường thế nào?**
Cách nhau (dilation) làm trường nhìn tăng theo hàm mũ khi xếp tầng (ở đây dilation 1, 2, 4, 8), trong khi số tham số mỗi tầng giữ nguyên. Tích chập thường muốn trường nhìn rộng thì phải thêm tầng hoặc tăng kernel.

**40. Tích chập đồ thị (diffusion) dựa trên ý gì?**
Lưu lượng lan truyền như bước đi ngẫu nhiên trên đồ thị: ma trận chuyển tiếp P = D⁻¹A, bậc k nhìn k bước láng giềng, kết quả là tổ hợp Σ Pᵏ X W. Dùng cả chiều xuôi và ngược vì đường có hướng.

**41. Ma trận kề thích nghi softmax(ReLU(E₁E₂ᵀ)) học được gì? Có thay đồ thị thật không?**
Học quan hệ giữa các nút từ dữ liệu, bổ sung cho phần đồ thị dựa trên khoảng cách đường. ReLU bỏ quan hệ âm, softmax chuẩn hóa mỗi hàng tổng 1. Nó bổ sung chứ không thay đồ thị thật.

**42. Vì sao dùng loss L1 (MAE) mà không dùng L2?**
Tối thiểu hóa L1 cho ra trung vị có điều kiện, còn L2 cho ra trung bình. L1 ít nhạy với giá trị ngoại lai (cảm biến lỗi, sự kiện bất thường) và trùng với độ đo đánh giá chính (MAE). Cái giá: đạo hàm không liên tục tại 0.

**43. Ba độ đo MAE, RMSE, MAPE đo gì và có hạn chế gì?**
MAE là sai lệch trung bình tuyệt đối, dễ hiểu. RMSE phạt lỗi lớn nặng hơn. MAPE tính theo tỉ lệ nên không xác định khi nhãn bằng 0, và nặng với nhãn nhỏ (vì vậy phải bỏ nhãn dưới 0,01); MAPE cũng phạt dự báo quá cao nặng hơn quá thấp. Vì thế không nên chỉ tin một độ đo.

**44. Persistence đúng khi nào, Historical Average đúng khi nào?**
Persistence tối ưu nếu chuỗi là bước đi ngẫu nhiên (giá trị tương lai bằng giá trị hiện tại cộng nhiễu). HA tối ưu nếu chuỗi tuần hoàn thuần túy cộng nhiễu độc lập. Giao thông có cả hai thành phần nên cả hai chỉ là mốc sàn.

**45. ARIMA và Kalman Filter giả định gì mà giao thông thường vi phạm?**
ARIMA giả định tuyến tính và (sau sai phân) dừng; Kalman chuẩn giả định động học tuyến tính, nhiễu Gauss. Giao thông phi tuyến (ùn tắc có ngưỡng), biến đổi theo giờ, và có tương quan giữa các trạm, trong khi các mô hình này xử lý từng trạm riêng.

**46. Vì sao chia dữ liệu phải theo thứ tự thời gian? Cửa sổ trượt gây rò rỉ thế nào?**
Chuỗi thời gian có tự tương quan, nên chia ngẫu nhiên đặt mẫu gần nhau ở hai tập và làm điểm số lạc quan. Cửa sổ trượt khiến mẫu ở ranh giới dùng chung nhãn (ở đây 11 nhãn mỗi ranh giới). Em chia theo thời gian nên chỉ còn rò rỉ nhỏ này.

**47. Dự báo trực tiếp 12 bước khác dự báo đệ quy chỗ nào?**
Mô hình xuất 12 giá trị cùng lúc (trực tiếp) nên không tích lũy sai số như đệ quy, nhưng các bước đầu ra được dự đoán độc lập, không ép ràng buộc nhất quán giữa chúng.

**48. Học phần dư (residual) có lý thuyết gì? Vì sao khởi tạo lớp cuối bằng 0?**
Hàm cần học là ŷ = ŷ_base + r. Với lớp cuối bằng 0, head bắt đầu đúng bằng dự báo gốc, rồi chỉ học phần sửa nên cần ít tham số, phương sai thấp. Tập hàm đã chứa đồng nhất (r = 0), nên về lý thuyết không tệ hơn điểm xuất phát trên dữ liệu train; trên test thì không đảm bảo.

**49. Cổng (gate) σ(·) làm gì? Gate trung bình ≈ 0,5 nghĩa là gì?**
Sinh trọng số trong (0, 1) để trộn lồi hai nhánh: H = G⊙H_short + (1−G)⊙H_long. Trung bình ≈ 0,5 cho thấy trộn gần đều, nhưng giá trị trung bình toàn cục che mất việc gate có thể thay đổi theo từng trạm hay thời điểm.

**50. Integrated Gradients thỏa tiên đề nào? Vì sao không dùng gradient thuần?**
IG thỏa Sensitivity (đặc trưng làm đổi đầu ra thì có attribution khác 0) và Implementation Invariance (hai mạng tương đương hàm cho cùng attribution), cùng tính chất đầy đủ: tổng attribution bằng f(x) − f(x′). Gradient thuần có thể bằng 0 khi hàm bão hòa dù đặc trưng quan trọng.

**51. Chọn baseline cho IG có ý nghĩa gì? Vì sao không có baseline "đúng"?**
Attribution đo so với baseline, nên đổi baseline thì đổi câu hỏi. Baseline lý tưởng phải là đầu vào "không có thông tin", nhưng với đặc trưng giao thông không có điểm như vậy. Em dùng trung bình train theo trạm như một lựa chọn hợp lý và nêu rõ.

**52. Attribution khác quan hệ nhân quả thế nào?**
Attribution chỉ mô tả mô hình phản ứng ra sao với đầu vào, không nói thế giới thực hoạt động thế nào. Đặc trưng tương quan (ví dụ dự báo baseline và Flow ngắn) chia nhau attribution tùy mô hình.

**53. Vì sao dùng block bootstrap khi tính khoảng tin cậy? Block 12 chọn sao?**
Bootstrap thường giả định mẫu độc lập; cửa sổ liền nhau tự tương quan nên khoảng tin cậy thường sẽ quá hẹp. Block bootstrap giữ cấu trúc tương quan trong block. Block 12 tương ứng độ dài một cửa sổ dự báo; em không khảo sát độ nhạy với kích thước block.

**54. Dữ liệu chỉ có 2 tháng (tháng 7 và 8 năm 2016). Hệ quả cho việc học chu kỳ tuần?**
Khoảng 8 chu kỳ tuần, ít để học quy luật tuần, và không bao quát mùa hay sự kiện đặc biệt. Mô hình có thể không tổng quát hóa sang giai đoạn khác trong năm; em chưa kiểm chứng trên dữ liệu ngoài khoảng này.
