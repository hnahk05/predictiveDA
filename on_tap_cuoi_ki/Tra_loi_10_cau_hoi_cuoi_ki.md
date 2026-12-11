# Trả lời 10 câu hỏi cuối kì (bản giải thích kĩ)

Mỗi câu gồm: **Ý chính** (nói trước, 1–2 câu), **Giải thích** (nói tiếp cho người nghe hiểu), **Ví dụ**, và **Nếu bị hỏi vặn**. Câu nào cũng nói thẳng chỗ em chưa đo.

---

## 1. Ghép H_long, H_week, H_day qua MLP rồi mới ghép H_short. Vì sao không ghép một lần?

**Ý chính:** Vì ba khối đầu cùng là "thông tin lịch sử, lấy từ cùng một Transformer", còn H_short là loại thông tin khác, lấy từ một mạng khác. Em gom những thứ cùng loại lại trước, rồi mới ghép hai loại khác nhau.

**Giải thích:** Có ba con số cần nhớ: H_long, H_week, H_day mỗi cái 32 chiều, gộp lại 96 chiều; H_short là 128 chiều. Ở bước một, 96 chiều lịch sử đi qua một mạng nhỏ (MLP) và ra 128 chiều. Việc này làm hai điều. Thứ nhất, ba khối lịch sử được trộn với nhau: chẳng hạn "xu hướng dài đang cao" kết hợp với "mọi thứ Hai tuần trước đều cao lúc này" để thành một kết luận chung về lịch sử. Thứ hai, kết quả có đúng 128 chiều, bằng với H_short, nên khi ghép ở bước hai, hai bên có kích thước ngang nhau và không bên nào lấn át bên kia chỉ vì có nhiều con số hơn. Bước hai là ghép 256 chiều, qua Linear 128, ReLU, rồi Linear ra 12 giá trị dự báo.

**Ví dụ:** Giống một cuộc họp hai tổ. Tổ lịch sử gồm ba người, trước tiên họ bàn với nhau để thống nhất một ý kiến. Tổ ngắn hạn có một người. Sau đó hai tổ mới họp chung, mỗi tổ cử một tiếng nói. Nếu không gom trước, ba người lịch sử mỗi người nói một câu riêng với tổ còn lại và rất khó cân bằng.

**Nếu bị hỏi vặn:** "Một lần có tệ hơn không?" Em không biết. Đây là thiết kế của bài báo và em giữ nguyên để tái hiện; em chưa chạy so với ghép một lần. Về lý thuyết một mạng đủ lớn ghép một lần cũng biểu diễn được, nên hai tầng chỉ là một cách tổ chức hợp lý chứ chưa phải điều bắt buộc.
*Code:* `models/lsttn.py` dòng 198 và 209.

---

## 2. Che 75% khi pretrain nhưng không che khi dự báo. Phân bố đầu vào của encoder thay đổi, sao biểu diễn vẫn dùng được?

**Ý chính:** Vì encoder chưa bao giờ nhìn thấy "ô trống giả" lúc pretrain. Nó chỉ thấy các đoạn thật, nên lúc dự báo đưa nhiều đoạn thật hơn thì chỉ là cho nó xem nhiều thông tin hơn, không phải một thứ lạ.

**Giải thích:** Lúc pretrain, 252 trong 336 đoạn bị giấu đi và chỉ 84 đoạn thật được đưa vào encoder (kèm vị trí của chúng). Các ô bị giấu chỉ xuất hiện ở bộ giải mã (decoder), nơi mô hình đoán lại. Nghĩa là encoder luôn chỉ xử lý đoạn thật. Lúc dự báo, đưa đủ 336 đoạn thật vào. Cơ chế attention không phụ thuộc số đoạn: mỗi đoạn xem xét mọi đoạn có mặt, nên 84 hay 336 đều chạy được. Thêm nữa, các phần phía sau (nhánh xu hướng, nhánh chu kỳ, MLP) được huấn luyện ngay trên biểu diễn lấy từ chuỗi đầy đủ, nên chúng đã quen với đầu vào không che. Đây chính là thiết kế của bài MAE gốc về ảnh.

**Ví dụ:** Một học sinh luyện đọc hiểu bằng cách chỉ được xem 1/4 số trang rồi suy ra nội dung cả cuốn. Đi thi được xem cả cuốn. Em ấy không bối rối vì mỗi trang vẫn là một trang thật; chỉ là có nhiều trang hơn để tham khảo.

**Nếu bị hỏi vặn:** "Vậy có lệch gì không?" Có thể có lệch nhỏ vì mỗi đoạn lúc dự báo có nhiều "hàng xóm" để tham chiếu hơn lúc học. Em chưa đo riêng độ lệch này. Điều em có là kết quả tổng thể tốt hơn hai mốc so sánh.
*Code:* `models/transformer.py` dòng 116 (`_forward_pretrain`) và 148 (`_forward_backend`).

---

## 3. MAE giờ 7 cao nhất dù lưu lượng thấp hơn giờ 15. Vậy "đông xe thì lỗi lớn" còn đúng không?

**Ý chính:** Đúng một phần, nhưng không đủ. Đông xe làm lỗi tuyệt đối lớn hơn, nhưng lỗi lớn nhất rơi vào lúc giao thông đang thay đổi nhanh, không nhất thiết lúc đông nhất.

**Giải thích:** Có hai lớp số liệu. Chia theo mức lưu lượng, nhóm cao nhất (Q4) có MAE 22,20 xe, nhóm thấp nhất (Q1) chỉ 8,27 xe: đông xe thì sai nhiều hơn là có thật. Một lý do dễ hiểu là MAE tính bằng số xe: sai 10% của 300 xe là 30 xe, sai 10% của 50 xe chỉ 5 xe. Nhưng chia theo giờ thì khác: giờ 7 có lưu lượng trung bình 275 mà MAE là 21,21, còn giờ 15 lưu lượng cao hơn (329) mà MAE thấp hơn (19,08). Giả thuyết của em: lúc 7 giờ sáng đường đang từ vắng chuyển sang đông, thời điểm bắt đầu giờ cao điểm mỗi ngày lệch nhau vài chục phút nên rất khó đoán; còn buổi chiều lưu lượng đi ngang và ổn định nên dễ hơn. Đây là giả thuyết, chưa kiểm định.

**Ví dụ:** Dự báo thời tiết lúc trưa nắng gắt đều thì dễ. Khó nhất là đúng lúc trời chuyển từ nắng sang mưa, đoán lệch nửa tiếng là sai lớn.

**Cách kiểm tra nếu có thêm thời gian:** chia các cửa sổ theo độ thay đổi |y(t+12) − y(t)| và so MAE khi giữ nguyên mức lưu lượng. Nếu giả thuyết đúng, nhóm thay đổi nhanh sẽ sai nhiều hơn dù lưu lượng bằng nhau.
**Nếu bị hỏi vặn:** "Giờ 2 sáng MAE thấp có nghĩa mô hình tốt ở đó không?" Không hẳn: MAE thấp vì xe ít; MAPE ở đó còn khoảng 15,9%, tức tính theo tỉ lệ thì lại sai nhiều.
*Số liệu:* `results/extension/error_analysis/hourly_metrics.csv`.

---

## 4. Transformer chiếm 90% thời gian suy luận. Online mỗi 5 phút có cần tính lại cả 336 đoạn không?

**Ý chính:** Muốn kết quả giống hệt thì phải tính lại, nhưng thực tế không cần tối ưu vì mỗi lần chạy chỉ mất khoảng 0,12 giây, trong khi cứ 5 phút (300 giây) mới có dữ liệu mới.

**Giải thích:** Có hai chuyện tách bạch. Chuyện thứ nhất: có tái dùng được kết quả cũ không? Mỗi đoạn là 12 bước, nhưng cửa sổ chỉ trượt 1 bước (5 phút), nên ranh giới các đoạn dịch đi một bước: 336 đoạn mới không còn trùng với 336 đoạn cũ, phải tính lại. Hơn nữa, trong attention mỗi đoạn "nhìn" tất cả các đoạn khác, nên chỉ cần một đoạn đổi là biểu diễn của mọi đoạn đổi theo; không cache chính xác được. Cách khả thi là cập nhật một lần mỗi giờ (khi có đủ một đoạn mới), dùng lại biểu diễn đó cho 12 lần dự báo trong giờ. Cách này chỉ xấp xỉ, và em chưa đo nó làm sai số tăng bao nhiêu. Chuyện thứ hai: có cần không? Một lần dự báo cho 170 trạm mất 118,10 ms, trong đó Transformer 105,81 ms (khoảng 90%). So với 300 giây giữa hai lần có số liệu thì quá nhanh.

**Ví dụ:** Giống soạn lại cả bản tóm tắt sách mỗi khi có thêm một dòng. Tốn công về nguyên tắc, nhưng nếu việc đó chỉ mất 0,1 giây và bạn chỉ cần mỗi 5 phút một lần thì chẳng cần tiết kiệm.

**Nếu bị hỏi vặn:** "Nếu có hàng nghìn trạm?" Khi đó chi phí lớn hơn nhiều và cache xấp xỉ theo giờ mới đáng làm; cần đo thêm. Mã có `utils/transformer_cache.py` nhưng chỉ cache khi đầu vào trùng hệt và Transformer ở chế độ cố định (`fixed_eval`), và không bật mặc định.
*Số liệu:* `results/extension/inference_cost_v2.csv` (RTX 3050, batch 1).

---

## 5. Residual head áp dụng riêng từng trạm. Nó sửa được loại lỗi nào, không sửa được loại nào?

**Ý chính:** Nó sửa được kiểu lỗi lặp đi lặp lại có quy luật (ví dụ luôn dự báo hơi thấp lúc sáng sớm). Nó không sửa được lỗi cần thông tin mà nó không được nhìn, như tình hình trạm bên cạnh hay lịch sử dài ngày.

**Giải thích:** Head nhận 28 con số cho mỗi trạm: 12 giá trị dự báo của LSTTN, 12 giá trị lưu lượng của giờ vừa qua, và 4 con số mã hóa giờ trong ngày và thứ trong tuần. Nó là một mạng nhỏ (1.324 tham số) dùng chung trọng số cho cả 170 trạm, nhưng tính cho từng trạm một cách độc lập, không nhìn trạm khác. Từ 28 số đó nó học "khi dự báo gốc trông như thế này, vào giờ này, thì thực tế thường cao hơn/thấp hơn bao nhiêu" rồi cộng phần chênh vào dự báo gốc. Vì vậy nó sửa được: lệch có hệ thống theo mức lưu lượng hoặc theo giờ, và chỗ dự báo gốc dao động bất hợp lý giữa 12 bước. Nó không sửa được: ùn tắc lan từ trạm này sang trạm khác (không có thông tin trạm lân cận), xu hướng nhiều ngày (không nhìn lịch sử dài), sự cố đột ngột (không có trong 28 con số), và đặc điểm riêng của từng trạm khi trọng số đã chia chung. Kết quả cải thiện chỉ 0,26–0,65% khớp với việc: phần "lỗi có quy luật" còn lại trong dự báo gốc vốn đã ít.

**Ví dụ:** Giống người chấm bài chỉ được xem bài làm của một học sinh và giờ thi. Họ sửa được "bạn này hay viết thiếu dấu". Họ không sửa được lỗi do bạn ngồi cạnh nhắc sai, vì họ không biết gì về bạn ngồi cạnh.

*Code:* `extension_C0_C8/pipeline.py`, `Context.features` (dòng 111) và `Head` (dòng 186); đầu ra là `baseline + 538,5 × head`.

---

## 6. Làm sao biết 0,1 xe cải thiện không phải do may mắn hoặc do nhìn test nhiều lần?

**Ý chính:** Em không khẳng định được, và em nói đây là bằng chứng thăm dò. Em đã làm vài việc để giảm rủi ro, nhưng chưa đủ để loại bỏ khả năng may mắn.

**Giải thích:** Có hai nỗi lo khác nhau. Nỗi lo một là may mắn do khởi tạo ngẫu nhiên. Em chạy 3 seed (0, 1, 2) và cả ba đều cải thiện theo cùng hướng: giảm 0,048 / 0,036 / 0,100 xe ở 15 / 30 / 60 phút (tương ứng 0,26% đến 0,65%). Nỗi lo hai là "nhìn test nhiều lần": nếu thử nhiều cấu hình rồi chọn cái đẹp nhất trên test thì kết quả bị lạc quan. Em tránh bằng cách chọn độ rộng head, số epoch dừng và seed chính bằng tập validation, khóa lại rồi mới mở test. Nhưng còn những điểm yếu: backbone chỉ một lần huấn luyện (3 seed chỉ đo dao động của head), cùng tập test được dùng cho nhiều thí nghiệm mở rộng, và với head em chưa làm kiểm định thống kê. MAPE ở 30 phút còn xấu đi một chút, một dấu hiệu cho thấy không nên tin cải thiện này quá mức.

**Ví dụ:** Tung đồng xu 3 lần đều sấp thì chưa chứng minh được đồng xu bị lệch. Cần tung nhiều lần hơn, bằng nhiều đồng xu khác nhau.

**Cách làm tiếp để chắc hơn:** dùng bootstrap ghép cặp theo khối thời gian để có khoảng tin cậy, chạy nhiều backbone khác nhau, và thử trên một giai đoạn dữ liệu chưa từng dùng.

---

## 7. Gate thay cả cách trộn lẫn đầu dự báo mới. Khác biệt đến từ gate hay từ việc train lại đầu?

**Ý chính:** Em không tách được, vì thí nghiệm thay đổi hai thứ cùng lúc. Cần một đối chứng nữa mà em chưa chạy.

**Giải thích:** Mô hình gốc ghép nhánh ngắn và nhánh dài một cách cố định rồi cho qua đầu dự báo gốc. Phiên bản gate làm hai thay đổi: (1) trộn hai nhánh bằng cổng `G·H_short + (1−G)·H_long`, trong đó G phụ thuộc thời điểm; (2) dùng một đầu dự báo mới, huấn luyện lại từ đầu (51.468 tham số mới). Kết quả thay đổi có thể là do (1), do (2), hoặc cả hai. Thêm một tín hiệu đáng lưu ý: giá trị trung bình của gate khoảng 0,51, tức gần như trộn nửa nửa. Điều đó gợi ý gate chưa học được cách thay đổi rõ rệt theo thời điểm, và phần khác biệt có thể đến từ việc huấn luyện lại đầu. Nhưng trung bình có thể che mất những chỗ gate thay đổi mạnh, nên em chỉ nói đó là gợi ý, không phải bằng chứng. Kết quả cũng không đồng đều (xấu hơn 0,49% và 0,39% ở 15 và 30 phút, tốt hơn 0,26% ở 60 phút) nên em không kết luận gate tốt hơn.

**Ví dụ:** Thay cả động cơ và lốp xe rồi thấy xe chạy khác đi: không biết nhờ cái nào. Muốn biết phải thay từng thứ một.

**Hai đối chứng cần làm:** (a) cùng đầu dự báo mới nhưng trộn cố định (G = 0,5); (b) gate bỏ mã thời gian. Em chưa chạy cả hai.
*Số liệu:* `results/extension/gated_fusion_v1/report.md`.

---

## 8. Che bằng 0 và che bằng trung bình train cho kết quả khác nhau. Tin cái nào?

**Ý chính:** Em không tin độ lớn con số của cách nào cả. Em chỉ tin điều nào đúng ở cả hai cách.

**Giải thích:** Khi "che" một nhóm thông tin, ta phải thay nó bằng một giá trị khác, và giá trị đó ảnh hưởng đến kết quả. Che bằng 0 có vấn đề vì 0 trong dữ liệu đã chuẩn hóa không có nghĩa "không có xe", và với từng nhóm đặc trưng nó mang ý nghĩa khác nhau. Có thể tạo ra một tổ hợp đầu vào mà mô hình chưa từng thấy, nên mô hình phản ứng mạnh vì "thấy lạ", không phải vì thông tin bị mất quan trọng. Che bằng trung bình train thì trung tính hơn (một giá trị điển hình), nhưng nó cũng là giá trị nhân tạo, và nó xóa mất thông tin theo thời điểm. Vì vậy hai cách cho độ lớn khác nhau là điều bình thường. Điều em dựa vào là phần giống nhau: nhóm "dự báo gốc của LSTTN" luôn làm sai số tăng nhiều nhất (tăng 1,10 xe ở 60 phút), và điều này khớp với kết quả từ phương pháp thứ hai là Integrated Gradients.

**Ví dụ:** Muốn biết một món ăn có cần muối không: bỏ muối rồi thay bằng nước lọc, hay thay bằng một nhúm gia vị trung bình, sẽ cho hai mức "mất vị" khác nhau. Nhưng nếu cả hai cách đều cho thấy "thiếu muối là món dở nhất" thì kết luận đó đáng tin.

*Số liệu:* `extension_C0_C8/run_v2/xai_summary.csv`.

---

## 9. Vì sao dùng 2 phương pháp XAI? Một cái chưa đủ sao?

**Ý chính:** Mỗi phương pháp có điểm yếu riêng, nên hai phương pháp độc lập cùng cho một kết luận thì đáng tin hơn một phương pháp.

**Giải thích:** Occlusion là "che đi rồi nhìn xem sai số tăng bao nhiêu". Ưu điểm: dễ hiểu, không cần đạo hàm. Nhược điểm: che đi có thể tạo ra đầu vào lạ (câu 8), chỉ làm theo từng nhóm lớn (6 nhóm), và khi hai nhóm chứa thông tin trùng nhau (dự báo gốc vốn đã được tính từ Flow gần nhất) thì che riêng một nhóm có thể đánh giá thấp nhóm kia. Integrated Gradients (IG) đi từ một đầu vào "trung tính" tới đầu vào thật, cộng dồn mức thay đổi dự báo trên con đường đó. Ưu điểm: không phải che, tính được cho từng đặc trưng nhỏ, và có phép kiểm tra: tổng đóng góp phải khớp với chênh lệch dự báo (sai số lớn nhất của em là 0,054 xe), và kết quả với 64 bước giống 256 bước (lệch dưới 0,8%). Nhược điểm: kết quả phụ thuộc vào đầu vào gốc chọn làm mốc (em dùng trung bình train theo trạm). Hai cách có nhược điểm khác nhau mà vẫn cùng chỉ ra "dự báo gốc đóng góp lớn nhất", nên kết luận ít khả năng chỉ là hệ quả của một cách làm.

**Ví dụ:** Muốn biết ai là người có công nhất trong một nhóm, bạn hỏi cả "nếu bạn ấy vắng thì dự án hỏng bao nhiêu" và "mỗi bạn góp bao nhiêu công sức theo từng bước". Hai cách khác nhau mà cùng ra một người thì chắc ăn hơn.

**Giới hạn phải nói:** cả hai chỉ giải thích head, trên 16 cửa sổ, và chỉ cho thấy mô hình phản ứng thế nào, không chứng minh quan hệ nhân quả.
*Code:* `extension_C0_C8/pipeline.py` `xai` (dòng 411) và `extension_C0_C8/ig_head.py`.

---

## 10. Dự báo trực tiếp 12 bước khác dự báo đệ quy chỗ nào?

**Ý chính:** Trực tiếp là dự báo cả 12 bước trong một lần. Đệ quy là dự đoán từng bước, lấy kết quả bước trước làm đầu vào cho bước sau, nên sai số bị cộng dồn.

**Giải thích:** LSTTN dùng cách trực tiếp: lớp cuối của mô hình có 12 đầu ra, mỗi đầu ra là lưu lượng của một bước trong 60 phút tới, tính cùng lúc từ cùng một thông tin đầu vào. Không có bước nào dùng dự báo của chính mô hình làm đầu vào, nên sai số bước 1 không "lây" sang bước 12. Cách đệ quy chỉ dự đoán bước kế tiếp: dự đoán bước 1, nhét kết quả vào làm một phần dữ liệu để dự đoán bước 2, và cứ thế 12 lần. Vì mỗi bước dựa trên bước trước vốn đã có sai, sai số tích lũy và càng xa càng tệ; đồng thời phải chạy mô hình 12 lần (cách trực tiếp chỉ một lần, 118 ms thay vì khoảng 12 lần như vậy). Cái giá của cách trực tiếp là 12 đầu ra được tính độc lập và không có ràng buộc ép chúng phải mượt hay nhất quán với nhau.

**Ví dụ:** Dự báo thời tiết 7 ngày: cách trực tiếp là dự báo viên đưa cả tuần một lần dựa trên dữ liệu hôm nay. Cách đệ quy là dự báo ngày mai, rồi coi dự báo ngày mai là sự thật để dự báo ngày kia. Nếu ngày mai đoán lệch thì mọi ngày sau lệch theo.

*Code:* `models/lsttn.py` dòng 133–136, `self.mlp` kết thúc bằng `Linear(…, pre_len)` với `pre_len = 12`.
