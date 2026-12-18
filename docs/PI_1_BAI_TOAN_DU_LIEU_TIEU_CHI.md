# Đặc tả bài toán nhận diện phương tiện giao thông

Đối chiếu PI 1.1–1.4 với mục 7b, trang 3 của đề cương. Số liệu dưới đây được kiểm kê ngày 02/12/2026 trên tập `datasets/vn5`.

## PI 1.1 — Bài toán và phạm vi

Người quan sát giao thông cần biết trong khung hình có những loại xe nào, chúng nằm ở đâu và kết quả có theo kịp luồng camera hay không. Đơn vị dự đoán là **một phương tiện trong một khung hình**. Website nhận video tải lên hoặc luồng camera, trả về hình ảnh có khung bao, tên loại xe bằng tiếng Việt và điểm tin cậy. ByteTrack nối các phát hiện qua thời gian để hiển thị ID, số xe hiện tại và tổng số ID đã quan sát trong phiên. Tổng ID có thể thay đổi khi một xe mất dấu rồi xuất hiện lại.

| ID huấn luyện | Nhãn | Quy ước của dự án |
|---:|---|---|
| 0 | bicycle | Xe đạp. Khoanh thân và bánh xe khi phân biệt được với người đi xe. |
| 1 | car | Ô tô con như sedan, SUV. |
| 2 | motorcycle | Xe máy, mô tô và xe tay ga. |
| 3 | bus | Xe buýt, xe khách, gồm minibus chở khách nhận biết được qua hình dáng, khoang khách và dãy cửa sổ. |
| 4 | truck | Xe tải chở hàng, gồm xe tải thùng. |

Với xe dạng van, người gán nhãn xét thiết kế khoang khách hoặc thùng hàng và xem thêm khung lân cận nếu có. Đưa mẫu chưa xác định được công năng vào danh sách rà soát. Chỉ nhập ảnh sau khi kiểm tra cả các phương tiện khác còn nhìn thấy trong vùng ảnh sử dụng.

## PI 1.2 — Yêu cầu người dùng và đặc điểm dữ liệu

| Nhu cầu | Hành vi có thể kiểm chứng |
|---|---|
| Chọn nguồn và điều khiển phiên | Chọn file MP4, AVI, MOV, MKV, WebM (tối đa 500 MB), URL hoặc webcam. Bấm bắt đầu để thấy khung kết quả, bấm dừng để kết thúc phiên. |
| Quan sát và lưu kết quả | Hiển thị nhãn, điểm tin cậy, khung bao, FPS và thống kê theo loại. Với video đã xử lý, tải được video kết quả và CSV. |
| Nhận biết sự cố | Khi file hỏng, nguồn không truy cập được, mất kết nối hoặc webcam bị từ chối, giao diện phải báo trạng thái và cho phép người dùng chọn lại nguồn. |
| Theo dõi luồng trực tiếp | Ảnh tiếp tục cập nhật trong lúc xử lý, điều khiển dừng vẫn dùng được. Đo tốc độ thực tế trên cấu hình công bố theo PI 1.4. |

**Phân bố theo tập.** Mỗi ô lớp là số khung bao. Một xe xuất hiện trong nhiều ảnh tạo nhiều khung bao.

| Tập | Ảnh | Xe đạp | Ô tô | Xe máy | Xe buýt | Xe tải | Tổng khung |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 770 | 116 | 2.656 | 1.286 | 217 | 802 | 5.077 |
| Validation | 158 | 30 | 379 | 427 | 40 | 109 | 985 |
| Test | 103 | 8 | 628 | 932 | 171 | 44 | 1.783 |
| Tổng | 1.031 | 154 | 3.663 | 2.645 | 428 | 955 | 7.845 |

**Phân bố theo nguồn.** Ba cột ảnh lần lượt là train, validation và test. Số khung lớp cộng trên cả ba tập.

| Nguồn | Train | Val | Test | Xe đạp | Ô tô | Xe máy | Xe buýt | Xe tải |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vietnam Traffic Vehicle Detectio v2 | 630 | 126 | 103 | 15 | 3.365 | 2.566 | 334 | 872 |
| COCO128 | 2 | 1 | 0 | 6 | 0 | 0 | 1 | 0 |
| COCO, nhóm ảnh đường phố `cocostreet` | 12 | 4 | 0 | 28 | 38 | 13 | 5 | 13 |
| COCO, nhóm bổ sung lớp ít mẫu `rare17` | 75 | 27 | 0 | 102 | 258 | 56 | 54 | 57 |
| Video gốc của minibus trắng | 5 | 0 | 0 | 0 | 1 | 6 | 5 | 0 |
| Ảnh minibus do người dùng cung cấp | 7 | 0 | 0 | 0 | 0 | 0 | 7 | 1 |
| UA-DETRAC v2, các vùng ảnh đã rà soát | 39 | 0 | 0 | 3 | 1 | 4 | 22 | 12 |

Ảnh giao thông Việt Nam có xe máy đi gần nhau và phương tiện bị khuất. Các ảnh COCO bổ sung xe đạp trong nhiều bối cảnh. Ảnh minibus người dùng gửi chủ yếu chụp gần từ phía sau hoặc chếch bên, còn video minibus trắng ghi xe chạy ra xa dưới cầu trong cảnh có xe máy. Các mẫu UA-DETRAC có góc camera cao, xe ở nhiều khoảng cách và cả cảnh thiếu sáng. Chưa có nhãn điều kiện môi trường cho từng ảnh để báo cáo tỷ lệ ngày/đêm. Tập test chỉ có 8 khung xe đạp, nên một lần bỏ sót làm recall của riêng lớp này thay đổi 12,5 điểm phần trăm.

**Nguồn và quyền sử dụng.** Bản xuất Vietnam Traffic ghi CC BY 4.0. Với COCO, lưu thông tin tác giả và giấy phép theo từng ảnh khi có trong metadata. Hai nhóm `street_bicycles` và `rare_vehicles` có manifest ở `datasets/raw`. Đối với 39 ảnh UA-DETRAC, bản xuất ghi `Private` trong YAML và `undefined` trong README. Quyền phân phối lại các ảnh này và ảnh/video do người dùng cung cấp còn cần xác minh trước khi đóng gói dữ liệu để công khai. [Nguồn Vietnam Traffic](https://universe.roboflow.com/phan-ky-dat/vietnam-traffic-vehicle-detectio) · [Hồ sơ 39 ảnh UA-DETRAC](../datasets/raw/ua_detrac_review.json)

**Kiểm tra phân tách.** Train dùng để cập nhật trọng số, validation dùng để chọn checkpoint và tinh chỉnh, test dùng để báo cáo sau khi chốt cấu hình. Đã đối chiếu cả ba cặp train–val, train–test và val–test. Mỗi cặp có 0 ảnh trùng nội dung tệp theo SHA-256, 0 cặp ứng viên theo dHash 64 bit với khoảng cách Hamming ≤ 4 và 0 mã nguồn đã biết xuất hiện chung (tiền tố chuỗi VN, mã MVI, ID ảnh COCO, mã video nhập). Năm ảnh từ clip `49702cd2b4` đều ở train. Video `11996080_2160_3840_30fps.mp4` là cùng clip và chỉ phù hợp kiểm tra lại lỗi cũ.

Tên chuỗi và dHash có thể bỏ lọt cùng cảnh được đổi tên, cắt hoặc biến đổi mạnh. Các ảnh test đều mang tiền tố `test02`, vì vậy phạm vi cảnh và tính độc lập ở cấp camera còn hạn chế. Khi mở rộng, giữ nguyên mọi khung của một video trong cùng tập, lưu mã video/camera gốc và dành video mới cho kiểm thử cuối. Mười một khung minibus đã dùng nhiều lần để so sánh là bộ kiểm tra hồi quy.

Chạy từ thư mục dự án để tái lập thống kê nguồn, kiểm tra biên tọa độ, kiểm tra trùng và kiểm tra cấu trúc YOLO.

```powershell
.\venv\Scripts\python.exe training\audit_vn5.py
.\venv\Scripts\python.exe training\inspect_dataset.py --data datasets/vn5/data.yaml
```

## PI 1.3 — Biểu diễn và tham số

Đầu vào tại thời điểm *t* là khung hình màu kích thước H × W × 3. Ultralytics co ảnh theo kích thước suy luận và đệm khi cần. YOLOv8 thực hiện phát hiện một giai đoạn để xử lý liên tục từng khung trên máy thử. Đầu ra gồm các bộ `(x1, y1, x2, y2, lớp, confidence)` theo tọa độ pixel của ảnh xử lý. ByteTrack bổ sung ID khi theo dõi. Điểm confidence dùng để lọc dự đoán; độ chính xác thực tế phải đo bằng đối chiếu với nhãn người gán.

Mỗi dòng nhãn huấn luyện có dạng `class_id x_center y_center width height`, chuẩn hóa theo chiều rộng/cao ảnh. Khung có diện tích dương và nằm trong biên ảnh. Bộ dữ liệu dùng thứ tự ID ở PI 1.1. Mô hình COCO gốc có ID khác, cần đối chiếu theo tên lớp khi so sánh. Giả thiết vận hành là xe có đủ phần thân nhìn thấy và đủ chi tiết để phân loại. Xe nhỏ, bị cắt ở mép ảnh, bị che hoặc lóa sáng là tình huống cần đánh giá riêng.

Lần huấn luyện `vn5_ua_detrac39` khởi tạo từ `vn5_minibus_v8n.pt`, dùng 770 ảnh train, kích thước 640, batch 4, 2 epoch, AdamW, learning rate ban đầu 0,0002, đóng băng 10 lớp đầu, seed 0 và CPU. Phép thử minibus dùng kích thước suy luận 960 và confidence 0,40. Lưu riêng cấu hình huấn luyện và cấu hình suy luận khi báo cáo. [Cấu hình huấn luyện](../runs/vn5_ua_detrac39/args.yaml)

## PI 1.4 — Tiêu chí và phương pháp kiểm chứng

| Câu hỏi | Phép đo và cách diễn giải |
|---|---|
| Có phát hiện đúng từng loại xe? | Trên tập test có nhãn đầy đủ, ghép một dự đoán với tối đa một khung thật theo lớp và IoU. Báo cáo Precision = TP/(TP+FP), Recall = TP/(TP+FN) từng lớp, số khung thật và cấu hình ngưỡng sử dụng. IoU là diện tích giao chia cho diện tích hợp. |
| Chất lượng trên cả 5 lớp? | Báo cáo AP từng lớp, mAP50 tại IoU 0,50 và mAP50–95 trung bình trên các ngưỡng từ 0,50 đến 0,95, bước 0,05. Tính AP từ đường precision–recall khi quét confidence. Với mô hình COCO, quy đổi ID về đúng 5 lớp trước khi tính. |
| Mô hình có khắc phục nhầm minibus? | Tại kích thước 960 và confidence 0,40, ghép khung thủ công với dự đoán theo IoU ≥ 0,50 trước khi xét lớp. Đếm đúng, nhầm ô tô, nhầm xe tải và bỏ sót/khung lệch. Chấm chiều ngược trên xe tải thật. Báo cáo số video, số lượt khung và số xe riêng biệt nếu đã theo dấu. |
| Có đáp ứng thời gian thực? | Benchmark trên cùng CPU, video, số khung và kích thước ảnh sau warm-up. Đo FPS toàn luồng (đọc, phát hiện, theo dõi, vẽ, mã hóa JPEG), độ trễ trung bình và p95. Theo tiêu chí hiện dùng trong dự án, đạt nếu FPS ≥ min(FPS nguồn, 15). Ngoài benchmark, thử webcam trên giao diện để ghi nhận cập nhật liên tục, thao tác dừng và xử lý lỗi nguồn. |

**Quy tắc chọn cấu hình.** Đề cương yêu cầu độ chính xác cao và tốc độ thời gian thực, chưa quy định mức mAP tối thiểu bằng số. Dùng YOLOv8n gốc làm mốc, so sánh các cấu hình trên cùng dữ liệu và phần cứng. Trong các cấu hình đạt tốc độ, ưu tiên mAP50–95 validation và xem lại recall các lớp ít mẫu cùng số lỗi bus/truck. Khóa cấu hình trước khi báo cáo test. Kết quả validation, test đủ 5 lớp, hồi quy minibus và benchmark tốc độ cần được ghi thành các bảng riêng vì trả lời các câu hỏi khác nhau. Đo và kết luận hiệu năng cuối thuộc PI 3.1–3.2 và PI 4.2.
