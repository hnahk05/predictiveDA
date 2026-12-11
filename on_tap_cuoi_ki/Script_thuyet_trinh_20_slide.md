# Script thuyết trình LSTTN (20 slide, khoảng 15–16 phút)

Cách dùng: đọc phần **Nói** gần như nguyên văn. Phần **Ví dụ** là câu chuyện đời thường để người nghe không biết gì vẫn hiểu. Phần **Nhớ** là số liệu hoặc điều không được nói sai. Nếu thiếu giờ, bỏ bớt phần Ví dụ.

Ba ví dụ xuyên suốt, dùng lại nhiều lần:
- **Con đường = mạng lưới**: 170 cảm biến đếm xe trên một đoạn cao tốc ở California (bộ dữ liệu PEMS08). Cứ 5 phút mỗi cảm biến báo một con số: có bao nhiêu xe vừa chạy qua.
- **Đọc sách**: đọc 14 ngày dữ liệu giống như đọc một cuốn sách rất dày. Không ai đọc từng chữ để nhớ nội dung, người ta đọc theo chương.
- **Dự báo thời tiết**: nhìn trời 1 giờ vừa qua thì biết sắp mưa hay không, nhưng biết thêm "mọi thứ Hai tuần trước đều mưa lúc 7 giờ" thì dự báo chắc hơn.

---

## Slide 1. Trang bìa (0:15)

**Nói:** Em chào cô và các bạn. Em là Hằng. Hôm nay em trình bày về một mô hình dự báo lượng xe trên đường tên là LSTTN: nó là gì, em đã chạy lại nó ra sao, và em thử cải tiến thêm được gì.

---

## Slide 2. Bối cảnh (0:45)

**Nói:** Bài toán rất đơn giản: nhìn số xe hôm nay để đoán số xe trong 1 giờ tới. Cái khó là số xe chịu tác động của ba thứ cùng lúc. Một là xu hướng dài: cả tháng này đường đông hơn tháng trước. Hai là chu kỳ: sáng thứ Hai nào cũng đông, cuối tuần thì vắng. Ba là biến động tức thời: vừa có tai nạn nên xe đang ùn lại. Các cách làm thông thường chỉ bắt được một hai thứ. LSTTN là mô hình cố gắng gom đủ cả ba.

**Ví dụ:** Giống như đoán hôm nay đi làm có kẹt xe không. Bạn nhìn tình hình 10 phút trước (tức thời), nhớ mọi sáng thứ Hai đều kẹt (chu kỳ), và biết gần đây đường đang sửa nên chung quy đông hơn (xu hướng).

**Nhớ:** slide nói "cả 2 thông tin" nhưng liệt kê 3; nói miệng là "cả ba".

---

## Slide 3. Khoảng trống nghiên cứu (0:45)

**Nói:** Em chia các cách làm cũ thành hai nhóm. Nhóm thứ nhất là phương pháp thống kê cổ điển như trung bình lịch sử, ARIMA, Kalman. Chúng nhìn từng cảm biến riêng lẻ và giả định mọi thứ diễn biến đều đặn, nên không thấy được chuyện xe ùn ở trạm này sẽ lan sang trạm bên cạnh. Nhóm thứ hai là các mô hình đồ thị như DCRNN, Graph WaveNet. Chúng hiểu được trạm nào nối với trạm nào, nhưng chỉ được nhìn 12 bước, tức 1 giờ gần nhất, nên không biết chuyện tuần trước hay tháng trước. Vậy sao không đưa cả 14 ngày vào? Vì 14 ngày là 4.032 điểm; đưa thẳng vào thì máy hết bộ nhớ. Câu hỏi của LSTTN là: làm sao nén 14 ngày thành một bản tóm tắt gọn mà vẫn giữ được xu hướng và chu kỳ?

**Ví dụ:** Nhóm đồ thị giống một người rất giỏi quan sát ngã tư nhưng chỉ nhớ được 1 tiếng gần đây. Đưa cho họ cả 14 ngày nhật ký thì họ đọc không nổi. LSTTN là đưa cho họ bản tóm tắt.

**Nhớ:** nói "Kalman" (không phải "Kalma"). Lý do bộ nhớ: attention tốn bộ nhớ tỉ lệ với bình phương độ dài chuỗi.

---

## Slide 4. Phát biểu bài toán (0:45)

**Nói:** Mạng đường là một đồ thị: 170 cảm biến là 170 điểm (nút), 718 đoạn nối giữa chúng, và một bảng 170x170 ghi cặp nào nối với nhau (ma trận kề). Cứ mỗi 5 phút, mỗi trạm có một con số lưu lượng. Mô hình nhận vào hai thứ: 12 bước gần nhất (1 giờ), và 4.032 bước lịch sử dài (14 ngày). Đầu ra là lưu lượng của 12 bước tiếp theo, và em chấm ở bước thứ 3, 6 và 12, tức 15, 30 và 60 phút.

**Ví dụ:** 4.032 là 14 ngày nhân 288 (một ngày có 288 khoảng 5 phút).

**Nhớ (sửa lại khi nói):** trên slide ghi mỗi 5 phút đo Flow, Occupancy, Speed. Thực tế file dữ liệu PEMS08 của em có 3 kênh là **Flow, thời điểm trong ngày, thứ trong tuần**; mô hình chỉ dùng Flow và giờ trong ngày. Hãy nói "dữ liệu chính là lưu lượng Flow" và nên sửa slide.

---

## Slide 5. Kiến trúc tổng quan (0:45)

**Nói:** LSTTN làm hai giai đoạn. Giai đoạn một là tiền huấn luyện: dạy một mô hình tên Masked Subseries Transformer đọc hiểu 14 ngày lịch sử. Giai đoạn hai là dự báo: dùng ba nhánh lấy thông tin. Nhánh dài hạn lấy xu hướng. Nhánh chu kỳ lấy mẫu của hôm qua và tuần trước. Nhánh ngắn hạn xem 1 giờ gần nhất. Cuối cùng một mạng nhỏ (MLP) trộn các kết quả lại. Trong dự án này em không tự tiền huấn luyện mà dùng trọng số có sẵn của tác giả, giữ nguyên, rồi huấn luyện lại giai đoạn dự báo.

**Ví dụ:** Giai đoạn một giống cho một bạn đọc thật nhiều sách để có kiến thức nền. Giai đoạn hai là cho bạn ấy làm bài thi cụ thể.

**Nhớ:** nói rõ em tái hiện giai đoạn dự báo, không tự pretrain.

---

## Slide 6. Masked Subseries Transformer (0:50)

**Nói:** Đây là bước nén 14 ngày. Đầu tiên cắt 4.032 điểm thành 336 đoạn, mỗi đoạn 12 điểm (1 giờ). Rồi che ngẫu nhiên 75% số đoạn, chỉ để lại 84 đoạn, và bắt mô hình đoán lại những đoạn bị che. Muốn đoán đúng, nó buộc phải hiểu quy luật của cả chuỗi chứ không chép lại. Sau khi học xong, mỗi đoạn trở thành một dãy 96 con số "mô tả" đoạn đó, và các mô tả này đã chứa bối cảnh của cả 14 ngày. Khi dự báo thật, mô hình nhìn đủ 336 đoạn, không che nữa.

**Ví dụ:** Giống trò điền chữ vào chỗ trống. Che 1 chữ trong câu thì đoán dễ nhờ chữ bên cạnh. Che 3/4 câu, bạn phải hiểu cả đoạn văn mới điền được. Chia theo giờ cũng giống đọc sách theo chương thay vì từng chữ.

**Nhớ:** 336 đoạn x 12 = 4.032. Che 75% theo ý tưởng của bài MAE (ảnh); em không khảo sát tỉ lệ khác. Dùng vị trí học được, không phải sin/cos.

---

## Slide 7. Ba nhánh trích xuất đặc trưng (0:55)

**Nói:** Giờ em đi qua ba nhánh. **Nhánh dài hạn:** lấy các mô tả đoạn ở trên, cho qua vài lớp tích chập giãn cách để nhìn từ hẹp ra rộng, ra một vectơ về xu hướng dài. **Nhánh chu kỳ:** em lấy đoạn cách đây 1 ngày và cách đây 1 tuần, cho qua bước "tích chập đồ thị" để mỗi trạm tham khảo trạm lân cận, ra đặc trưng của ngày và tuần. **Nhánh ngắn hạn:** dùng một mô hình đồ thị có sẵn là Graph WaveNet nhìn 1 giờ gần nhất, ra đặc trưng tức thời. Ba nhánh dài, tuần, ngày gom lại qua một mạng nhỏ trước, rồi mới ghép với nhánh ngắn để ra 12 con số dự báo. Hàm mất mát là lỗi tuyệt đối trung bình (MAE).

**Ví dụ:** Dự báo thời tiết: nhánh dài là "mùa này hay mưa", nhánh chu kỳ là "mọi sáng thứ Hai đều mưa", nhánh ngắn là "mây đang kéo tới".

**Nhớ:** gom ba nhánh lịch sử thành một khối trước rồi cân với nhánh ngắn là thiết kế của bài báo; em không có thí nghiệm chứng minh tốt hơn ghép một lần (trả lời câu hỏi 1).

---

## Slide 8. Thiết lập thực nghiệm (0:35)

**Nói:** Run chính chạy trên PEMS08 bằng GPU RTX A6000: 100 epoch, batch 32, tốc độ học 0,005, hết khoảng 16 tiếng rưỡi. Trong 100 lượt, em chọn bản tốt nhất lúc lượt thứ 68 để chấm điểm trên tập test. Em cũng chạy thử trên máy cá nhân với ba bộ dữ liệu khác chỉ để kiểm tra mã chạy được, nên không dùng các số đó để so sánh.

**Ví dụ:** Giống học 100 buổi, nhưng nộp bài tốt nhất ở buổi 68 vì sau đó học thêm không giúp ích mà còn dễ học vẹt.

**Nhớ:** chỉ một lần huấn luyện chính (một seed). Dữ liệu chia theo thời gian: 10.700 train, 3.567 validation, 3.566 test.

---

## Slide 9. Độ đo và đối chứng (0:35)

**Nói:** Em dùng ba thước đo. MAE là sai lệch trung bình, tính bằng số xe, dễ hiểu nhất. RMSE giống MAE nhưng phạt nặng các lần sai lớn. MAPE là sai lệch theo phần trăm. Để biết mô hình có thật sự giỏi không, em so với hai cách đơn giản. Cách thứ nhất, Persistence, là đoán tương lai y hệt hiện tại. Cách thứ hai, Historical Average, là lấy trung bình của đúng thứ đó, đúng giờ đó trong quá khứ. Nếu mô hình phức tạp không thắng được hai cách này thì không đáng dùng.

**Ví dụ:** Persistence: "5 phút trước 100 xe thì giờ chắc cũng 100". Historical Average: "mọi thứ Ba lúc 8 giờ thường là 150 xe nên hôm nay chắc 150".

---

## Slide 10. Kết quả chính PEMS08 (0:55)

**Nói:** Ở mốc dự báo 60 phút, sai lệch trung bình của Persistence là 34,6 xe, của Historical Average là 23,2 xe, còn LSTTN em chạy lại là 15,4 xe. Nghĩa là giảm khoảng một nửa so với Persistence và một phần ba so với Historical Average. So với con số tác giả công bố (14,5 xe) bản của em kém 0,85 xe. Em không khẳng định lý do: có thể do cấu hình em phải dùng cho khớp trọng số của tác giả hơi khác bài báo, có thể do chỉ chạy một lần. Em cũng nói thẳng: theo chính bảng của bài báo, trên PEMS08 mô hình này không phải tốt nhất, Graph WaveNet và DSTET có sai số thấp hơn.

**Nhớ:** bảng MAE 15/30/60 phút: Persistence 19,53 / 24,19 / 34,59; HA 23,27 / 23,26 / 23,23; LSTTN tái hiện 13,40 / 14,19 / 15,39; công bố 13,17 / 13,71 / 14,54. Điểm lạ nên giải thích: Historical Average gần như không đổi theo mốc vì nó chỉ phụ thuộc lịch, còn Persistence càng đoán xa càng sai.

---

## Slide 11. Phân tích sai số theo giờ (0:35)

**Nói:** Em xem mô hình sai nhiều nhất lúc nào trong ngày (mốc 60 phút). Lúc 2 giờ sáng sai ít nhất, 7,05 xe, vì đường vắng. Lúc 7 giờ sáng sai nhiều nhất, 21,21 xe. Điều đáng chú ý là lúc 7 giờ lượng xe trung bình (275) thấp hơn lúc 15 giờ (329), mà lỗi lại cao hơn. Vậy "đông xe thì sai nhiều" không phải toàn bộ câu chuyện. Em đoán lỗi lớn nhất khi giao thông đổi trạng thái nhanh: đường đang vắng bỗng đông vọt vì mọi người đi làm. Đây mới là giả thuyết, em chưa kiểm định.

**Ví dụ:** Dự báo thời tiết giữa trưa nắng ổn định thì dễ; dự báo đúng lúc trời chuyển từ nắng sang mưa mới khó.

**Nhớ:** kiểm tra biểu đồ đang chiếu khớp con số 7 giờ = 21,21 và đã ghi "mốc 60 phút". Dữ liệu theo giờ ở `results/extension/error_analysis/hourly_metrics.csv`.

---

## Slide 12. Độ nhạy đầu vào và chi phí suy luận (0:40)

**Nói:** Em thử "phá" đầu vào để xem mô hình dựa vào cái gì, mà không huấn luyện lại. Thay lịch sử dài bằng một hồ sơ trung bình theo lịch thì sai số tăng khoảng 15,8%: mô hình có dùng nhưng mất không nhiều. Còn thay lịch sử ngắn gần nhất bằng giá trị trung bình thì sai số tăng vọt từ 15,07 lên 69,10 xe. Vậy nhánh ngắn hạn gánh phần lớn dự báo. Về tốc độ, một lần dự báo cho 170 trạm mất khoảng 118 mili giây trên GPU laptop, nhanh hơn nhiều so với chu kỳ 5 phút. Phần lớn thời gian nằm ở Transformer, dù nó bị đóng băng; đóng băng chỉ giúp huấn luyện nhanh, không làm chạy nhanh hơn.

**Nhớ:** thử trên 256 cửa sổ. Phép thử chỉ cho biết mô hình phản ứng thế nào, không cho biết nhánh dài đóng góp bao nhiêu phần trăm.

---

## Slide 13. Điểm cần kiểm chứng ở tích chập đồ thị (0:40)

**Nói:** Khi đọc mã, em thấy một chỗ lạ ở nhánh chu kỳ. Phép tính của tác giả `bnh,nm->bnh` làm mỗi trạm chỉ nhân dữ liệu của chính nó với một con số, chứ không lấy dữ liệu từ trạm bên cạnh. Em thử với ví dụ nhỏ: hai trạm có số xe là 1 và 10, hai trạm nối với nhau. Phép của tác giả trả về nguyên [1, 10], không có chuyện trạm này nhìn sang trạm kia. Nếu đổi thành `bnh,nm->bmh` thì ra [10, 1], tức dữ liệu thật sự được chuyển qua lại. Tuy nhiên em chưa huấn luyện lại bản sửa, nên em chưa biết nó giúp hay không và không khẳng định mã tác giả là sai về kết quả.

**Ví dụ:** Giống một cuộc họp hai người mà mỗi người chỉ nói chuyện với chính mình rồi viết lại. Tên là "họp" nhưng không ai nghe ai.

**Nhớ:** quan hệ giữa các trạm vẫn có ở nhánh Graph WaveNet. Tiêu đề nói "cần kiểm chứng", không nói "sửa lỗi".

---

## Slide 14. Residual Correction Head (0:45)

**Nói:** Phần mở rộng thứ nhất. Huấn luyện lại cả mô hình mất 16 tiếng, nên em thử một cách rẻ hơn. Em giữ nguyên mô hình, gắn thêm một mạng rất nhỏ chỉ có 1.324 tham số. Mạng này nhìn dự báo của LSTTN cùng vài thông tin khác rồi học xem dự báo thường lệch bao nhiêu để cộng bù vào. Huấn luyện mất chỉ vài chục giây. Kết quả: sai số giảm rất nhẹ, từ 0,26% đến 0,65%, trung bình ba lần chạy. Nhưng MAPE ở mốc 30 phút lại xấu đi một chút, và em chưa kiểm định thống kê, nên em coi đây là cải thiện nhỏ chứ không phải đột phá.

**Ví dụ:** Giống một thợ sửa máy tính nhìn bản nháp rồi chỉnh vài lỗi nhỏ, thay vì viết lại cả bài.

**Nhớ:** lớp cuối khởi tạo bằng 0, nên lúc bắt đầu đầu ra đúng bằng dự báo gốc. Giảm 0,048 / 0,036 / 0,100 xe ở 15/30/60 phút.

---

## Slide 15. Gated Time-Aware Fusion (0:40)

**Nói:** Phần mở rộng thứ hai. Mô hình gốc ghép nhánh ngắn và nhánh dài theo một cách cố định, lúc nào cũng như nhau. Em thử thêm một cổng (gate) biết thời điểm trong ngày để quyết định lúc nào nên tin nhánh nào hơn. Kết quả không đồng đều: ở 15 và 30 phút sai số xấu hơn một chút (0,49% và 0,39%), ở 60 phút tốt hơn rất nhẹ (0,26%). Em kết luận đây là đánh đổi theo mốc dự báo, chưa chứng minh được tốt hơn tổng thể.

**Ví dụ:** Giống người bán hàng lúc đông khách thì nghe khách hàng quen, lúc vắng thì nghe lịch cũ. Ý tưởng hợp lý, nhưng làm thử chưa thấy hơn hẳn.

**Nhớ:** chỉ huấn luyện cổng và đầu dự báo mới (51.468 tham số), backbone đóng băng, 3 seed.

---

## Slide 16. XAI: Occlusion (0:40)

**Nói:** Giờ em hỏi: head ở slide 14 dựa vào cái gì để sửa? Em dùng kỹ thuật Occlusion: che từng nhóm thông tin đi rồi xem sai số tăng bao nhiêu. Che nhóm nào mà sai nhiều nhất thì nhóm đó quan trọng nhất. Kết quả: che dự báo gốc của LSTTN làm sai số tăng nhiều nhất, thêm 1,10 xe ở mốc 60 phút. Nghĩa là head chủ yếu dựa vào chính dự báo gốc. Lưu ý đây chỉ đo head, trên 16 cửa sổ, không chứng minh quan hệ nhân quả.

**Ví dụ:** Muốn biết món canh cần nhất vị gì thì thử bỏ từng loại gia vị rồi nếm lại.

**Nhớ:** che bằng 0 và che bằng trung bình cho độ lớn khác nhau; chỉ tin điều giống nhau ở cả hai (dự báo gốc đứng đầu).

---

## Slide 17. XAI: Integrated Gradients (0:45)

**Nói:** Kỹ thuật thứ hai là Integrated Gradients. Em bắt đầu từ một đầu vào "trung tính" (trung bình của tập train), rồi từ từ biến nó thành đầu vào thật và theo dõi dự báo thay đổi ra sao ở mỗi bước. Cộng lại cho biết mỗi thông tin đóng góp bao nhiêu. Em kiểm tra độ tin cậy bằng hai cách: tổng đóng góp có khớp với chênh lệch dự báo không (sai số lớn nhất 0,054 xe), và chạy 64 bước với 256 bước có cho kết quả giống nhau không (lệch dưới 0,8%). Cả hai đạt. Kết luận cùng chiều với Occlusion: dự báo gốc đóng góp lớn nhất. Hai phương pháp độc lập cho cùng kết luận nên em tin kết luận này hơn.

**Ví dụ:** Giống đổ nước vào bể từ từ và ghi nhận mỗi vòi đóng góp bao nhiêu vào mực nước.

**Nhớ:** IG phụ thuộc điểm xuất phát; chỉ giải thích head, không giải thích toàn bộ LSTTN.

---

## Slide 18. Tài liệu tham chiếu (0:45)

**Nói:** Bên trái là các công trình đã trích dẫn LSTTN, cho thấy hướng này còn được dùng và phát triển. Bên phải là các bài nền tảng mà chính LSTTN dựa vào: STEP là nguồn ý tưởng tiền huấn luyện cho dự báo giao thông, Graph WaveNet là mô hình em dùng làm nhánh ngắn, MAE là nguồn ý tưởng che 75%, DSTET là công trình tốt hơn LSTTN trên PEMS08 theo bảng của bài báo.

**Nhớ:** các bài ở cột phải đều nằm trong danh mục tham khảo của LSTTN. Với cột trái, chỉ nói những bài em đã mở ra kiểm tra; bài nào chưa chắc, đừng đọc tên.

---

## Slide 19. Kết luận, hạn chế, thực tế Việt Nam (0:45)

**Nói:** Kết luận: em tái hiện được quy trình dự báo của LSTTN trên PEMS08 và hiểu từng nhánh đóng góp thế nào; em dựng một quy trình đối chứng minh bạch; em thử hai cải tiến nhỏ nhưng chưa chứng minh được hiệu quả rõ rệt. Hạn chế: backbone chỉ chạy một lần, còn 11 nhãn trùng ở ranh giới chia dữ liệu, bản sửa tích chập đồ thị chưa huấn luyện lại, XAI mới nhìn vào head trên 16 cửa sổ. Về Việt Nam: dữ liệu này đến từ cảm biến vòng từ trên cao tốc Mỹ, còn giao thông ta nhiều xe máy và cảm biến thưa, nên cần dữ liệu từ camera hoặc GPS rồi huấn luyện lại, không thể dùng nguyên mô hình.

---

## Slide 20. Cảm ơn (0:05)

**Nói:** Em xin cảm ơn cô và các bạn đã lắng nghe. Em sẵn sàng trả lời câu hỏi.

---

## Tổng thời gian

Khoảng 14–15 phút nói. Nếu có 10 phút, gộp slide 16 và 17 thành một ý ("hai cách giải thích độc lập đều chỉ ra dự báo gốc") và rút gọn slide 18.

## Những chỗ nên sửa trên slide trước khi trình bày

1. Slide 4: "Flow, Occupancy, Speed" không đúng với file dữ liệu (thật là Flow, giờ trong ngày, thứ trong tuần).
2. Slide 2: ghi "cả 2 thông tin" mà liệt kê 3.
3. Slide 11: chắc chắn biểu đồ khớp số liệu 7 giờ = 21,21 và có ghi mốc 60 phút.
4. Slide 13: nên giữ giọng "cần kiểm chứng", chưa "lỗi/sửa".
5. Slide 18: bài nào chưa mở ra kiểm tra thì bỏ.
6. Slide 8: nên ghi rõ "một seed" cho run chính.
