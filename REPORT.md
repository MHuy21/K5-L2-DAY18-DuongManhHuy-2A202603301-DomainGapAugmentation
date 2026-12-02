# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603301
Link fork GitHub: https://github.com/MHuy21/K5-L2-DAY18-DuongManhHuy-2A202603301-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU NVIDIA T4 (toàn bộ 9 lượt trong bảng kết quả cuối)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả lệnh `labels` so với nhãn YOLO26x gán sẵn: tập `test_real` (24 ảnh) giữ nguyên 135, chỉnh 0, thêm 2, xóa 8 box, còn 109 car và 28 person; tập `real_train` (30 ảnh) giữ nguyên 148, chỉnh 0, thêm 4, xóa 29 box, còn 139 car và 13 person.

Lỗi phổ biến nhất là model gán mui xe của chính xe quay (xe ego) thành `car`: r045, r049, r060, r069 có một box như vậy, còn r047, r050, r053, r054, r058, r061, r062, r064, r066, r067, r068 có tới hai box chồng nhau cho xe ego. Lỗi thứ hai là gán người đang đi xe đạp thành `person` ở r018, r025, r033, r034, trái với quy tắc nhãn nên tôi xóa. Ở r077 model gán nhầm bụi cây bên phải thành `car`. Ngược lại, model bỏ sót vật nhỏ: tôi thêm hai người đi bộ ở r058, hai xe nhỏ ở xa trong r060, một người ở r011 và một xe ở r029.

Trường hợp khó là r030: phía bên phải, sau thân cây có một box `car`, nhưng ảnh mờ và bị che nhiều nên tôi không xác định được đó là xe hay người; tôi xóa box này vì không muốn đưa nhãn không chắc chắn vào tập dùng để so cấu hình. Sau khi train lượt đầu, ảnh `synth_only_misses.jpg` cho thấy một khung đỏ sát đáy ảnh r019, nhờ đó tôi phát hiện còn sót box xe ego ở r019, r030 (test) và hai box ở r056 (train). Tôi sửa XML, chạy lại `labels` và train lại toàn bộ 9 lượt để mọi kết quả dùng cùng một bộ nhãn.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 58.5

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 49.8 | 61.4 | 38.2 | 87.7 |
| synth_only | 41.5 | 50.2 | 32.8 | 100.0 |

Model chỉ học ảnh mô phỏng đạt 100.0 AP50 trên 24 ảnh mô phỏng nhưng chỉ 41.5 trên 24 ảnh thật, nên domain gap là 58.5 điểm. Trên ảnh thật, `synth_only` có precision 87.3 nhưng recall chỉ 35.0: model ít khi đoán sai, nhưng bỏ sót gần hai phần ba số vật. Lỗi tập trung ở vật nhỏ: với các box cao dưới 25 pixel, `synth_only` chỉ tìm được 13/73 vật, trong khi `real_only` tìm được 32/73.

Trong `results/synth_only_misses.jpg`, ảnh r028 bị bỏ sót 15/17 vật: toàn bộ dãy xe đỗ nhỏ ở xa bên trái và chiếc xe bị che một phần phía sau chiếc bán tải trắng (khung đỏ ở giữa bên phải). Model vẫn tìm được chiếc bán tải ở gần vì nó lớn và rõ, nhưng các xe đỗ sát nhau, nằm trong bóng cây thì không. Ở r011, model còn dự đoán mui xe ego thành car (khung vàng sát đáy ảnh), vì ảnh mô phỏng không có phần đầu xe trong khung hình nên model chưa từng học rằng đó là nền.

Khác biệt rõ nhất giữa hai miền là ánh sáng và độ đa dạng. Ảnh thật có bóng cây loang lổ, độ tương phản cao, mép vật mờ và mui xe ego ở đáy ảnh; ảnh CARLA có màu sạch, ánh sáng đều, cùng một mẫu xe buýt nhỏ lặp lại ở nhiều ảnh. Ngoài ra, ảnh mô phỏng nhiều person (459 người, mọi ảnh đều có người) nhưng 217/448 ảnh không có car, trong khi ảnh thật chủ yếu là car.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tất cả lượt giữ `iterations` 400, `imgsz` 480, `freeze` 10 và seed 0; mỗi lượt chỉ đổi một yếu tố so với lượt trước. Số liệu dưới đây là AP50 trên 24 ảnh thật sau khi train lại với bộ nhãn đã sửa. Tôi không sửa `scripts/augment.py`.

| Lượt | So với | Thay đổi | Thật+Synth+Aug | AP50 thật | car | person |
|---|---|---|---|---:|---:|---:|
| thu1 | real_only | thêm 200 ảnh synthetic | 30+200+0 | 62.7 | 69.9 | 55.5 |
| thu2 | thu1 | giảm còn 100 ảnh synthetic | 30+100+0 | 53.1 | 63.8 | 42.5 |
| thu3 | thu2 | `fliplr` 0.5 | 30+100+0 | 60.7 | 68.9 | 52.4 |
| thu4 | thu3 | HSV, `translate` 0.1, `scale` 0.3 | 30+100+0 | 62.3 | 69.3 | 55.4 |
| thu5 | thu4 | `mosaic` 1.0 | 30+100+0 | 63.5 | 68.4 | 58.5 |
| thu6 | thu5 | loại 23 ảnh synthetic | 30+100+0 | 62.5 | 70.4 | 54.5 |
| thu7 | thu6 | thêm 1 bản sao FDA cho ảnh synthetic | 30+100+100 | 54.4 | 66.7 | 42.1 |

thu1: giả thuyết là ảnh mô phỏng bù cho việc chỉ có 13 person trong 30 ảnh train thật. Thêm 200 ảnh synthetic tăng AP50 từ 49.8 lên 62.7, person tăng mạnh nhất (38.2 lên 55.5), nên tôi giữ việc trộn synthetic. thu2: giả thuyết là nếu ảnh mô phỏng quá nhiều thì model bị kéo về miền mô phỏng, nên tôi giảm còn 100 ảnh. Ở lượt chạy đầu (bộ nhãn cũ) thu2 đạt 57.4, cao hơn thu1 (54.1), nên tôi quyết định giữ 100 ảnh cho các lượt sau; khi train lại với bộ nhãn đã sửa, thứ tự này đảo ngược (53.1 so với 62.7). Vì vậy tôi không coi kết luận về số lượng synthetic là chắc chắn.

thu3 và thu4 chỉ dùng augmentation đơn giản. Lật ngang hợp lý vì cảnh đường gần đối xứng trái phải; AP50 tăng từ 53.1 lên 60.7. thu4 thêm đổi màu HSV, dịch và thu phóng nhẹ để model bớt phụ thuộc vào màu sắc sạch của ảnh CARLA, đạt 62.3. Trong `results/thu4_batch.jpg`, ảnh bị thu nhỏ và đặt trên nền xám, box vẫn bám đúng người và xe; xe buýt CARLA không có nhãn, đúng quy tắc bỏ xe buýt.

thu5 thêm mosaic (augmentation nâng cao), giả thuyết là ghép bốn ảnh tạo thêm vật nhỏ và vật bị cắt ở mép, giống các xe đỗ ở xa mà model hay bỏ sót. AP50 tăng lên 63.5, person tăng từ 55.4 lên 58.5, car giảm nhẹ. Trong `results/thu5_batch.jpg`, box vẫn đúng vật sau khi ghép; vật bị cắt ở ranh giới ô thì box cũng bị cắt theo (xe đỏ ở `train-s-01-0065`). Nhiều ô có vùng xám đệm lớn, nên mỗi ảnh huấn luyện chứa ít thông tin hơn.

thu6 kiểm tra việc chọn lọc synthetic. Trong `offline/synth.html` tôi loại 23 ảnh, lý do chính là nhãn simulator thiếu car: xe nhìn thấy rõ nhưng không có box, ví dụ train-s-03-0017, train-s-03-0029 và train-s-03-0034, nên model sẽ bị phạt khi phát hiện đúng. Sau khi lọc còn 425 ảnh, lấy 100 ảnh theo seed 0. AP50 car tăng từ 68.4 lên 70.4 như kỳ vọng, nhưng person giảm, tổng AP50 là 62.5, thấp hơn thu5 1.0 điểm, nằm trong mức dao động giữa các lần chạy.

thu7 thêm một bản sao FDA cho mỗi ảnh synthetic để mượn phổ màu tần số thấp từ ảnh train thật. Trong `results/thu7_augmented.jpg`, ảnh sau FDA có quầng sáng và vệt màu tím, xanh loang trên mặt đường, đèn bị lóa mạnh, nên không giống ảnh thật hơn mà còn thêm nhiễu; vật và box vẫn giữ đúng vị trí. AP50 giảm còn 54.4, person giảm 12.4 điểm so với thu6. Một lý do khác là FDA nhân đôi phần synthetic (30+100+100), làm tỉ lệ ảnh thật giảm. Tôi quyết định không dùng FDA.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 49.8 | 61.4 | 38.2 | 51.8 | 74.0 | 87.7 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 41.5 | 50.2 | 32.8 | 35.0 | 87.3 | 100.0 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 63.5 | 68.4 | 58.5 | 57.7 | 79.0 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 62.7 | 69.9 | 55.5 | 57.7 | 76.7 | 100.0 |
| thu6 | 30+100+0 | 400 | 480 | 10 | 62.5 | 70.4 | 54.5 | 59.9 | 76.6 | 100.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 62.3 | 69.3 | 55.4 | 59.9 | 78.8 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 60.7 | 68.9 | 52.4 | 58.4 | 78.4 | 100.0 |
| thu7 | 30+100+100 | 400 | 480 | 10 | 54.4 | 66.7 | 42.1 | 54.7 | 77.3 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 53.1 | 63.8 | 42.5 | 55.5 | 72.4 | 99.8 |

Cấu hình đã chọn: thu5 (30 ảnh thật, 100 ảnh synthetic, lật ngang, đổi màu HSV, dịch, thu phóng và mosaic). thu5 đạt AP50 63.5 trên 24 ảnh thật, cao hơn `real_only` 13.7 điểm (49.8 lên 63.5); AP50 person tăng 20.3 điểm và car tăng 7.0 điểm. thu5 cũng là lượt cao nhất ở lần chạy đầu với bộ nhãn cũ (64.8), nên lựa chọn này ổn định hơn so với thứ tự giữa các lượt còn lại.

Kết luận: trộn ảnh mô phỏng với ảnh thật giúp nhiều nhất, chủ yếu nhờ bù số lượng person mà 30 ảnh thật thiếu; augmentation hình học và mosaic giúp thêm vài điểm. Ngược lại, đổi phong cách bằng FDA làm kết quả xấu đi, và việc lọc 23 ảnh synthetic không tạo khác biệt rõ.

Giới hạn: cả việc chọn cấu hình lẫn đánh giá đều dùng cùng 24 ảnh thật, với khoảng 137 box, nên con số 63.5 có thể cao hơn hiệu năng thật trên dữ liệu mới vì tôi đã chọn lượt may mắn nhất trên chính tập này. Dao động giữa các lần chạy cũng lớn: cùng cấu hình, chỉ đổi 4 box nhãn mà thu2 giảm 4.3 điểm và thu1 tăng 8.6 điểm, làm đảo thứ tự giữa 100 và 200 ảnh synthetic. Các chênh lệch dưới khoảng 4 điểm giữa thu4, thu5 và thu6 vì vậy chưa đủ để khẳng định lượt nào tốt hơn; cần chạy thêm nhiều seed hoặc một tập ảnh thật riêng để kiểm chứng.
