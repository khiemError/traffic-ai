# Checklist hoàn thiện trước khi bảo vệ

## Đã có trong dự án

- [x] Website FastAPI nhận video tải lên, URL/luồng và webcam.
- [x] YOLO + ByteTrack, khung bao, nhãn tiếng Việt, confidence, FPS và đếm theo track id.
- [x] Năm lớp xe: bicycle, car, motorcycle, bus, truck; nhận cả id COCO và trọng số fine-tune 5 lớp.
- [x] Thông báo lỗi, dừng xử lý, tải video đã vẽ kết quả và CSV thống kê khung hình.
- [x] Test API/pipeline/dữ liệu và Playwright UI; kết quả lần kiểm tra hiện tại là 25 test đạt.
- [x] Baseline hiệu năng end-to-end CPU trong `KET_QUA_BASELINE.md`.

## Cần hoàn thành bằng dữ liệu thực nghiệm thật

- [x] Đã kiểm kê nguồn, số ảnh/khung, bối cảnh, hạn chế và tiêu chí PI 1.1–1.4. [Đặc tả và kết quả kiểm tra](PI_1_BAI_TOAN_DU_LIEU_TIEU_CHI.md)
- [ ] Xác minh quyền phân phối lại các nguồn chưa rõ giấy phép trước khi công khai dữ liệu.
- [x] Chuẩn hóa 5 lớp và kiểm tra train/val/test theo mã nguồn đã biết, SHA-256 và dHash. Giới hạn về nguồn camera được ghi trong đặc tả.
- [x] Đối chiếu toàn bộ 1.031 ảnh và 1.031 tệp nhãn trên đĩa với [danh mục SHA-256](../results/vn5_snapshot_2026-12-03.csv). Train có 770 ảnh / 5.077 khung, val có 158 ảnh / 985 khung và test có 103 ảnh / 1.783 khung. Cả ba cặp tập đều có 0 mã nhóm đã biết dùng chung và 0 cặp ảnh trùng hoặc gần trùng theo phép kiểm tra. Toàn bộ test thuộc chuỗi `test02`, nên kết quả test chỉ đại diện cho phạm vi cảnh này. [Nhật ký kiểm tra](../results/vn5_audit_2026-12-03.txt)
- [ ] Fine-tune tối thiểu YOLOv8n; khuyến nghị YOLOv8n/v8s/v8m cùng điều kiện để so sánh.
- [x] Đã đo Precision, Recall, mAP50 và mAP50–95 cho `vn5_ua_detrac39.pt` trên 103 ảnh test ở kích thước 640 và ghi vào Chương 3. [Kết quả test](../results/test_ua_detrac39/comparison.md)
- [ ] Benchmark pipeline các model fine-tune trên video demo không thuộc dataset train/val/test.
- [ ] Chọn model triển khai từ trade-off chính xác/tốc độ và đặt làm mặc định.
- [ ] Lưu bảng CSV/Markdown, biểu đồ loss/confusion matrix, cấu hình seed/thiết bị để tái lập.

## Chứng cứ nên đưa vào báo cáo và demo

| Đề cương | Chứng cứ cần nộp/trình bày |
| --- | --- |
| PI 1.1–1.3 | Phạm vi 5 lớp, input/output, sơ đồ kiến trúc, tham số YOLO |
| PI 1.4, 3.1 | Bảng chỉ số test độc lập và cấu hình máy đo |
| PI 2.1 | Lý do chọn YOLOv8 và so sánh n/s/m |
| PI 2.2 | Dataset, quy trình fine-tune, `best.pt`, đường loss |
| PI 3.2 | Bảng/biểu đồ so sánh, nhận xét trade-off |
| PI 4.1–4.2 | Ảnh UI, video demo, 25 test và benchmark pipeline |

Không thay số liệu mẫu bằng kết quả thực nghiệm. Baseline COCO chỉ dùng để chứng minh
pipeline hoạt động; mAP dùng trong kết luận phải được đo từ model fine-tune trên test độc lập.
