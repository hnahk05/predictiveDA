# Hướng dẫn bổ sung LSTTN+ vào báo cáo

Tài liệu này hướng dẫn đưa phần cải tiến LSTTN+ vào báo cáo `24022647_DoMaiHang.pdf`. Số trang và số mục theo bản PDF hiện tại. Đoạn LaTeX dùng được ngay nằm trong `latex/`; các hình nằm trong `figures/lsttn_plus/`. Toàn bộ số liệu lấy từ `results/extension/lsttn_plus_v1/`.

## 1. Những gì đã làm

| Nhận xét của giảng viên | Phần trả lời trong LSTTN+ |
|---|---|
| "Đóng góp chính là cải thiện thời gian, nhưng chưa đo thời gian của mô hình đề xuất" | Đo trực tiếp trên RTX 3050: một epoch của pipeline gốc mất khoảng 2.104 s, của LSTTN+ mất 35–37 s (nhanh hơn khoảng 57 lần). Bộ đệm tạo một lần trong 39 phút. Một run fine-tune mất 18–19 phút, so với 16,5 giờ trên A6000. |
| "Hai cách XAI chưa tác động đến việc cải tiến mô hình" | Các phát hiện XAI/phân tích được dùng trực tiếp để thiết kế. Sai số không đều theo trạm và giờ dẫn tới embedding trạm và lịch. Kết quả "thay lịch sử dài bằng hồ sơ lịch chỉ tăng 15,8%" dẫn tới embedding lịch. Lỗi `einsum` dẫn tới thí nghiệm sửa. XAI mới (permutation importance) giải thích **toàn bộ** phần dự báo, không chỉ residual head, và chỉ ra hướng cải tiến tiếp theo: nhánh chu kỳ gần như không được dùng. |
| "Gated Fusion và residual head chưa cải thiện tốt" | LSTTN+ giảm MAE 1,2/0,5/0,7% (3 seed, độ lệch chuẩn ≤ 0,03). Ensemble B giảm 2,1/1,6/2,1%, có ý nghĩa theo bootstrap ở cả 3 mốc và tốt hơn tại cả 24 khung giờ. MAE 15 phút đạt 13,12, thấp hơn bài gốc (13,17). |
| "Phát hiện lỗi trong code" | Lần đầu có thí nghiệm huấn luyện đối chứng cho bản sửa `bnh,nm->bmh`. Bản sửa cải thiện nhẹ nhưng không phải nguồn cải thiện chính; XAI giải thích lý do. |
| "Chỉ một lần huấn luyện" | LSTTN+ được chạy với 3 seed và báo cáo trung bình ± độ lệch chuẩn. |

**Cần nói rõ khi trình bày:** huấn luyện LSTTN+ từ đầu (100 epoch) cho kết quả **kém hơn** bản tái hiện (13,50/14,41/15,69). Nguyên nhân là bộ đệm ở chế độ eval làm mất dropout của Transformer. Vì vậy phương án chính khởi tạo từ checkpoint epoch 68. Ở 30 và 60 phút, kết quả vẫn **chưa** vượt số liệu công bố của bài gốc.

## 2. Danh sách chỉnh sửa theo vị trí

| # | Vị trí trong PDF | Thao tác | Nội dung |
|---|---|---|---|
| 1 | Tóm tắt (tr. ii) | Thêm một đoạn trước "Từ khóa"; thêm 3 từ khóa | `cac_doan_sua_khac.tex` [S1] |
| 2 | Abstract (tr. iii) | Thêm một đoạn trước "Keywords" | [S2] |
| 3 | 1.3 Mục tiêu và phạm vi (tr. 3) | Thêm một câu | [S3] |
| 4 | 1.4 Cấu trúc báo cáo (tr. 4) | Sửa câu mô tả Chương 4 | [S4] |
| 5 | 4.1 Câu hỏi nghiên cứu (tr. 19) | "bốn" → "năm" câu hỏi, thêm câu (5) | [S5] |
| 6 | 4.2 (tr. 19) | **Thay 2 chỗ đánh dấu còn sót trong bản nộp**: `[NÊU CÁCH XỬ LÝ…]` và `[ĐỘ ĐO XÁC THỰC: NÊU RÕ]` | [S6] (a), (b) |
| 7 | 4.5 (tr. 21) | **Thay chỗ đánh dấu còn sót** `[XÁC NHẬN MỐC]` bằng "60 phút" | [S7] (số 22,20 và 8,27 thuộc mốc 60 phút, theo `flow_quantile_metrics.csv`) |
| 8 | 4.8, câu cuối (tr. 26) | Thay bằng câu dẫn sang mục mới | [S8] |
| 9 | **Mục mới 4.9 "Đề xuất cải tiến LSTTN+"**, chèn **trước** "Thảo luận" (tr. 28) | Dán toàn bộ tệp | `c4_4.9_lsttn_plus.tex` (khoảng 5–6 trang, 5 bảng, 4 hình) |
| 10 | Thảo luận (nay là 4.10, tr. 28) | Thay toàn bộ | [S9] |
| 11 | Kết luận (tr. 29) | Thêm vào "Kết quả đạt được"; sửa "Hạn chế" và "Hướng phát triển" | [S10], [S11], [S12] |
| 12 | Mục lục, danh sách hình, danh sách bảng | Không sửa tay; biên dịch LaTeX **2 lần** để cập nhật | — |

Cấu trúc mục 4.9:

- 4.9.1 Lưu đệm biểu diễn dài hạn, kèm kiểm tra tính đúng: sai khác tối đa 0,00046 xe.
- 4.9.2 Embedding định danh không gian–thời gian.
- 4.9.3 Sửa phép tích chập đồ thị.
- 4.9.4 Huấn luyện tiếp từ checkpoint và ensemble, kèm giải thích vì sao huấn luyện từ đầu thất bại.
- 4.9.5 Kết quả: Bảng kết quả, Hình MAE, Bảng bootstrap, Hình MAE theo giờ.
- 4.9.6 Ablation.
- 4.9.7 XAI bằng hoán vị đặc trưng: Bảng, Hình importance, Hình PCA embedding.
- 4.9.8 Chi phí huấn luyện và suy luận, kèm hạn chế.

## 3. Thao tác trên mã nguồn LaTeX

1. Chép `figures/lsttn_plus/` vào `figures/` của dự án LaTeX, giữ nguyên tên thư mục con.
2. Mở `chapters/c4/c4_chapter.tex` và dán nội dung `latex/c4_4.9_lsttn_plus.tex` ngay trước dòng `\section{Thảo luận}`. Gói `makecell` và `booktabs` đã có trong `thesis.tex`, không cần thêm gói nào.
3. Lần lượt áp các khối [S1]–[S12] trong `latex/cac_doan_sua_khac.tex`.
4. Biên dịch hai lần rồi kiểm tra các tham chiếu `\ref{tab:sensitivity_analysis}` và `\ref{sec:ch4-lsttn-plus}` (hai nhãn này đã có hoặc được tạo trong các khối trên).

Lưu ý: bản LaTeX trong `Downloads/Tiêu_đề_khoá_luận` (22/11) cũ hơn PDF đã nộp, ví dụ đoạn Thảo luận trong `.tex` còn trống. Nên áp các khối trên vào bản nguồn ứng với PDF cuối cùng. Máy hiện chưa cài LaTeX nên các tệp chưa được biên dịch thử.

## 4. Gợi ý cho slide và buổi demo 1-1

- Thêm một slide "LSTTN+". Bên trái là sơ đồ ba thay đổi; bên phải là `mae_by_variant.png` cùng câu chốt: "57× nhanh hơn mỗi epoch; ensemble −2,1% MAE 60′; 15′ vượt bài gốc".
- Thêm một slide XAI dùng `permutation_importance.png`. Thông điệp: "nhánh chu kỳ gần như không được dùng → hướng cải tiến tiếp".
- Lệnh demo (trong WSL, ở thư mục gốc repo):
  ```bash
  python scripts/extension/lsttn_plus/verify_cache.py          # cache tái tạo đúng LSTTN epoch 68
  python scripts/extension/lsttn_plus/train_lsttn_plus.py --variant plus --seed 0 --init epoch68 \
         --lr 0.0005 --epochs 30 --milestones 10 20 --amp --feat-dropout 0.1 --tag _ft
  python scripts/extension/lsttn_plus/analyze_lsttn_plus.py
  python scripts/extension/lsttn_plus/measure_cost.py
  ```
