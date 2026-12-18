# Kết quả baseline pipeline

## Phạm vi

Đây là benchmark end-to-end cho bản ứng dụng hiện tại: đọc khung hình, YOLOv8n,
ByteTrack, vẽ bounding box/nhãn và mã hóa JPEG. Đây **không phải** là đánh giá mAP:
`yolov8n.pt` là trọng số COCO gốc, chưa fine-tune trên dataset năm lớp của đề tài.

## Cấu hình tái lập

| Thành phần | Giá trị |
| --- | --- |
| Hệ điều hành | Windows 10 10.0.19045 |
| Python | 3.14.2 |
| PyTorch | 2.15.0+cpu, CUDA không khả dụng |
| Ultralytics | 8.4.216 |
| OpenCV | 5.1.0 |
| Mô hình | `yolov8n.pt` COCO, confidence 0.40 |
| Video benchmark | 1280 × 720, 444 khung, 29.6 FPS |
| Số khung đo | 100, sau một lần warm-up |
| Ngưỡng thời gian thực | 15 FPS; đạt nếu FPS pipeline ≥ `min(FPS nguồn, 15)` |

Lệnh đã chạy:

```powershell
.\venv\Scripts\python.exe training\benchmark_pipeline.py `
  --video uploads\014b9927a4.mp4 `
  --models yolov8n.pt `
  --imgsz 320 480 640 --max-frames 100 --target-fps 15
```

## Kết quả

| Model | imgsz | FPS pipeline | Latency TB (ms) | p95 (ms) | Kết luận |
| --- | ---: | ---: | ---: | ---: | --- |
| YOLOv8n COCO | 320 | 37.6 | 26.6 | 28.9 | Đạt |
| YOLOv8n COCO | 480 | 24.9 | 40.2 | 41.4 | Đạt |
| YOLOv8n COCO | 640 | 17.9 | 56.0 | 58.3 | Đạt |

## Nhận xét

- Trên CPU của máy đo, cả ba kích thước đều vượt ngưỡng 15 FPS; `640` chỉ còn biên
  hiệu năng nhỏ, nên `480` là cấu hình mặc định hợp lý nếu cần cân bằng tốc độ/chi tiết.
- Những số liệu này chỉ chứng minh khả năng xử lý thời gian thực của baseline. Không
  dùng chúng để so sánh độ chính xác với trọng số đã fine-tune.
- Sau khi có dataset và các trọng số `vn5_v8n/vn5_v8s/vn5_v8m`, chạy lại benchmark
  với cùng video và cập nhật bảng cùng `results/benchmark.csv`.
