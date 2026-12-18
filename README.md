# Nhận diện & phân loại phương tiện giao thông thời gian thực (YOLO)

Web app: tải video / nhập URL luồng / dùng webcam → YOLOv8 + ByteTrack → hiển thị bounding box, nhãn loại xe, độ tin cậy, FPS và số xe đếm được.

Năm lớp nhận diện gồm xe đạp, ô tô, xe máy, xe buýt và xe tải.

Kho có sẵn bốn bộ trọng số trong `models/`. Giao diện mặc định dùng `vn5_v8n_e50.pt` với kích thước 480 và ngưỡng 0,40. Có thể chạy nhận diện ngay sau khi cài thư viện. Bộ ảnh huấn luyện và video riêng không đi kèm.

## Tính năng
- Nguồn: tải video, URL luồng (RTSP/HTTP/**YouTube**), webcam. Bắt đầu/Dừng, thống kê FPS và số xe theo loại.
- Thông báo lỗi trên giao diện: nguồn không hợp lệ, mất kết nối (tự thử lại 3 lần), lỗi xử lý.
- Tải **video kết quả** (đã vẽ khung/nhãn/độ tin cậy) và **CSV thống kê** từng khung hình.
- Dùng được mô hình COCO lẫn mô hình đã fine-tune 5 lớp.
- Xem `docs/THIET_KE_HE_THONG.md` (kiến trúc, API, đối chiếu PI, kế hoạch kiểm thử).

## Chạy trên Windows với VS Code

1. Tải dự án bằng `git clone https://github.com/khiemError/traffic-ai.git` rồi mở thư mục `traffic-ai` bằng **File → Open Folder**.
2. Mở terminal tích hợp bằng <kbd>Ctrl</kbd> + <kbd>`</kbd>.
3. Tạo môi trường và cài thư viện trong lần đầu. Những lần sau chỉ cần chạy dòng cuối.

```powershell
python -m venv venv
.\venv\Scripts\pip.exe install -r requirements.txt
.\venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
```

4. Giữ terminal đang chạy rồi mở [http://127.0.0.1:8000](http://127.0.0.1:8000).

Dừng server bằng <kbd>Ctrl</kbd> + <kbd>C</kbd>. Không mở trực tiếp `static/index.html`
hoặc dùng Live Server, vì giao diện cần API FastAPI ở cổng `8000`.

## Cấu trúc
- `app/detector.py` – bọc YOLO, theo dõi, vẽ khung, thống kê
- `app/main.py` – API: `POST /api/source`, `GET /api/stream/{id}` (MJPEG), `GET /api/stats/{id}`, `POST /api/stop/{id}`, `WS /ws/webcam`
- `static/index.html` – giao diện
- `models/` – giao diện hiển thị tên dễ đọc cho bốn mô hình chính. Trọng số mới đặt trực tiếp ở đây sẽ hiện theo tên tệp. Ba bản thử nghiệm cũ (`vn5_label_review.pt`, `vn5_minibus_v8n.pt`, `vn5_ua_detrac39.pt`) được ẩn. Thư mục `models/archive/` chỉ lưu trên máy và không xuất hiện trong danh sách.

## Kết quả thực nghiệm VN5
YOLOv8s đạt mAP50–95 cao nhất trên [tập kiểm thử](results/comparison_colab.md) ở kích thước 640 (20,17%). YOLOv8n tinh chỉnh đạt 23,32 FPS trên [năm video](results/real_videos_eval.md) ở kích thước 480 trên CPU. Xem thêm [điểm từng lớp](results/test_per_class_colab.md) và [tốc độ theo kích thước ảnh](results/benchmark_colab_cpu.md).

## Huấn luyện & đánh giá (thư mục `training/`)
1. Chuẩn bị dữ liệu (định dạng YOLO, có `data.yaml`) → về 5 lớp:
   `python training/prepare_dataset.py --src <thư_mục_dữ_liệu> --dst datasets/vn5`
2. Huấn luyện (GPU: `--device 0`): `python training/train.py --data datasets/vn5/data.yaml --model yolov8n.pt --epochs 50 --name vn5_v8n`
   → tự chép `best.pt` thành `models/vn5_v8n.pt`.
3. So sánh: `python training/evaluate.py --data datasets/vn5/data.yaml --models vn5_v8n.pt vn5_v8s.pt vn5_v8m.pt`
   → `results/comparison.md` (mAP50, mAP50-95, Precision, Recall, FPS, số tham số).
- Không có GPU: dùng `training/colab_train.ipynb` trên Google Colab (T4 miễn phí).
- Khi so sánh với mô hình COCO, dùng `training/evaluate.py` để ánh xạ các lớp về VN5.

## Kiểm thử & đo hiệu năng
```bash
.\venv\Scripts\pip.exe install -r requirements-dev.txt
.\venv\Scripts\playwright.exe install chromium
.\venv\Scripts\python.exe -m pytest tests -q
.\venv\Scripts\python.exe training\benchmark_pipeline.py --video traffic.mp4 --models yolov8n.pt --imgsz 320 480 640
```

Đã xác minh tại máy phát triển: **21 API/pipeline/dữ liệu tests + 4 UI tests đều đạt**.
Kết quả baseline pipeline và cấu hình đo có trong
[docs/KET_QUA_BASELINE.md](docs/KET_QUA_BASELINE.md). Các số liệu mAP/Precision/Recall
để đưa vào báo cáo chỉ được lấy sau khi fine-tune và đánh giá trên dataset độc lập;
xem [docs/THUC_NGHIEM_VA_DU_LIEU.md](docs/THUC_NGHIEM_VA_DU_LIEU.md).
