# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), dùng chung cho baseline và mọi vòng. Cấu hình train giữ nguyên: 50 epoch, `imgsz=640`, `freeze=23`, seed 19.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh test (3 đoạn ghi R04, R05, R06, mỗi đoạn 10 ảnh): `car` 74, `truck` 18, `pedestrian` 10 (tổng 102 box). SHA-256: `2579510b17594c389d4a916013cec5f6c641a5a40889ac196e0f78783cb5eccd`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng gợi ý của `al.py init --seed 42`, giữ nguyên danh sách. Lệnh này chia đều theo đoạn ghi: 20 ảnh trải trên cả 7 đoạn ghi của pool (R01, R02, R03, R07, R08, R09: 3 ảnh mỗi đoạn; R10: 2 ảnh), các ảnh cùng đoạn cách nhau ≥ 3 giây. Lý do: tập train đầu tiên cần đa dạng bối cảnh (đường, ánh sáng, mật độ xe) hơn là tập trung vào một đoạn, để model vòng 0 không học lệch theo một cảnh. Tôi không đổi ảnh vì danh sách đã phủ đủ các đoạn ghi.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Áp dụng đúng ngưỡng 16 px: ở bộ test đã bỏ các xe ở xa thấp hơn 16 px (d19_024, d19_035, d19_042), kể cả khi vẫn nhìn ra là xe. Xe bị cắt ở mép ảnh thì box dừng đúng ở mép (ví dụ xe bên trái d19_229). Không có quy ước nào khác ngoài guideline.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.845 | 0.847 | 0.814 | 0.830 | 0.922 | 0.738 | 0.873 |
| round0 | 20 | 0.606 | 0.745 | 0.745 | 0.745 | 0.780 | 0.303 | 0.735 |
| round1 | 35 | 0.754 | 0.757 | 0.794 | 0.775 | 0.899 | 0.471 | 0.891 |
| round2 | 50 | 0.708 | 0.771 | 0.794 | 0.783 | 0.905 | 0.439 | 0.781 |

Ghi chú: Colab không cấp GPU nên mọi phase đều chạy trên CPU (`torch 2.14.1+cpu`). Cấu hình và seed giống nhau nên các phase vẫn so sánh được.

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 66 / 2 / 4 / 5 / 3 | d19_091 (uncertainty 0,946): model gợi ý một box `truck` cao 154 px không có thật, tôi xóa. d19_191 (0,928): một xe 38 px bị gợi ý `car`, tôi đổi thành `truck` và thêm một truck 25 px bị sót. d19_243 (0,936): 7 xe nhỏ 19–40 px nên độ tin cậy quanh 0,5, các box đều đúng. Model vòng 0 chỉ học từ 5 box truck nên phân vân nhất ở ranh giới `car`/`truck` và ở xe nhỏ. |
| round2 | 15 / 15 | 46 / 0 / 3 / 3 / 2 | d19_188 (0,895) và d19_207 (0,867): nhiều xe nhỏ 16–28 px sát ngưỡng, độ tin cậy quanh 0,5; ở d19_207 tôi thêm một xe 17 px bị sót. d19_229 (0,809): model đặt cả `car` và `truck` lên cùng một xe ở mép trái, và gán `car` cho một truck 36 px, tôi xóa box trùng và đổi lớp. Vòng 2 không cần chỉnh cạnh box nào, cho thấy box của model đã sát hơn, lỗi còn lại chủ yếu là lớp và xe nhỏ. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Baseline COCO đạt mAP50 0,845 (car 0,922, truck 0,738, pedestrian 0,873). Sau vòng 0 (20 ảnh) mAP50 giảm còn 0,606 vì chỉ train lại đầu phát hiện trên rất ít nhãn, đặc biệt truck chỉ có 5 box (truck AP50 0,303, TP 3/18). Vòng 1 (35 ảnh) hồi lên 0,754: car 0,899, pedestrian 0,891 (cao hơn baseline), truck 0,471. Vòng 2 (50 ảnh, model cuối) đạt mAP50 0,708, vẫn dưới baseline 0,845: car 0,905 (gần baseline 0,922), truck 0,439 (baseline 0,738), pedestrian 0,781 (baseline 0,873). mAP50 vòng 2 giảm 0,046 so với vòng 1 dù thêm 15 ảnh, chủ yếu do pedestrian (0,891 → 0,781) và truck (0,471 → 0,439); precision và F1 vẫn tăng nhẹ (F1 0,775 → 0,783).
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? So với vòng 0, `car` và `pedestrian` cải thiện nhiều nhất (car +0,119, pedestrian +0,156 AP50 ở vòng 1): ảnh model chọn chứa nhiều xe nhỏ và người, đúng chỗ model đang yếu. Ở vòng 2, pedestrian giảm lại (0,781) vì bộ test chỉ có 10 người: d19_266 mất 2 người (cao 45 và 19 px) là đủ kéo AP50 xuống khoảng 0,1. `truck` kém nhất và vẫn dưới baseline ở mọi vòng: tập train chỉ có 5 → 13 → 18 box truck, trong khi ranh giới car/truck (pickup, van, xe tải nhỏ) khó nhất. Lỗi chính của truck là bị nhận thành `car` chứ không phải bị bỏ qua.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) (Theo model cuối round2.) *Bỏ sót:* d19_272 có 3 truck (cao 34–53 px) bị bỏ sót ở lớp truck; model đặt box `car` lên 2 trong số đó (IoU 0,87–0,89 với nhãn truck). Giả thuyết: tập train có quá ít truck nên model gộp truck vào car. Bỏ sót thật sự (không có box nào): d19_042, một pedestrian cao 32 px và một car 17 px; giả thuyết: vật nhỏ, sát ngưỡng 16 px, nằm xa trong đám đông xe. *Nhận nhầm:* d19_267 có một box `truck` độ tin cậy 0,59 không trùng vật nào trong nhãn (IoU 0); box nằm trên một dãy thùng rác lớn màu tối đặt sát nhau trên vỉa hè bên phải. Giả thuyết: khối hộp chữ nhật, màu tối, cao khoảng bằng thân xe và nằm ở vị trí xe hay đỗ khiến model nhận thành thùng truck; tập train gần như không có ảnh âm tính kiểu này, và vùng bóng râm làm mất chi tiết. d19_049: truck bị nhận thành `car` (độ tin cậy 0,88, IoU 0,97), lỗi nhầm lớp điển hình lặp lại ở nhiều ảnh (d19_212, d19_220, d19_253).
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 trải đều 7 đoạn ghi (2–3 ảnh mỗi đoạn). Model chọn lệch về một số đoạn: vòng 1 lấy 5 ảnh R07 và 4 ảnh R08, vòng 2 lấy 6 ảnh R03. Ảnh model chọn có nhiều xe nhỏ, xe chồng nhau và xe khó phân lớp car/truck (độ bất định 0,76–0,95 ở vòng 1, 0,52–0,90 ở vòng 2), nên mỗi ảnh mang nhiều thông tin hơn: chỉ 15 ảnh vòng 1 đã kéo mAP50 từ 0,606 lên 0,754. Đổi lại, cần soát kỹ hơn: vòng 1 tôi phải đổi lớp 4 box, thêm 5 và xóa 3.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Bộ test chỉ có 3 đoạn ghi (R04–R06) và không trùng đoạn nào với pool, nên kết quả đo khả năng tổng quát sang cảnh mới nhưng rất nhạy với vài ảnh: lớp `pedestrian` chỉ có 10 box và `truck` 18 box, nên một box đúng/sai làm AP50 lệch 5–10 điểm. Chênh lệch nhỏ giữa các vòng (vài điểm mAP) có thể chỉ là nhiễu. Ngoài ra tôi chỉ chạy một seed và train trên CPU, nên không có khoảng tin cậy.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Dừng ở vòng 2 vì hết thời gian lab (train CPU ~15 phút/vòng). Nếu có thêm hai giờ: (1) làm vòng 3 và ưu tiên ảnh có truck, vì truck là lớp yếu nhất; (2) thử bỏ `freeze=23` hoặc dùng `yolo26s.pt` như một thí nghiệm riêng (không dùng điểm test để chọn); (3) chạy lại với vài seed để biết mức dao động của mAP.
