# Quy trình dữ liệu và thực nghiệm

Tài liệu này tạo chuỗi bằng chứng tái lập được cho PI 1.2, 1.4, 2.2, 3.1 và 3.2
trong đề cương: dữ liệu, fine-tune, đánh giá trên tập độc lập và so sánh mô hình.

## 1. Dữ liệu cần có

Chọn một tập dữ liệu có giấy phép sử dụng phù hợp, ảnh/video giao thông và nhãn
bounding box. Sau khi chuẩn hóa, chỉ giữ năm lớp theo đúng thứ tự sau:

| ID | Lớp chuẩn | Nhãn hiển thị |
| --- | --- | --- |
| 0 | `bicycle` | Xe đạp |
| 1 | `car` | Ô tô |
| 2 | `motorcycle` | Xe máy |
| 3 | `bus` | Xe buýt |
| 4 | `truck` | Xe tải |

Nguồn dữ liệu phải có `data.yaml` và cấu trúc YOLO như một trong hai dạng được
`training/prepare_dataset.py` hỗ trợ. Không đưa ảnh của tập test vào train hoặc val.
Ghi lại trong báo cáo: tên/nguồn/giấy phép dataset, tổng số ảnh và số bounding box
theo từng lớp, quy tắc tách train/val/test, điều kiện ánh sáng-góc quay và các hạn chế.

## 2. Chuẩn hóa

```powershell
.\venv\Scripts\python.exe training\prepare_dataset.py `
  --src D:\du_lieu\nguon `
  --dst datasets\vn5 `
  --keep-empty
```

Kiểm tra `datasets\vn5\data.yaml`, số ảnh/nhãn của từng split trước khi train.
Nếu dataset nguồn không có test, tự giữ lại một tập test độc lập trước khi chạy script;
không dùng val để thay thế cho test khi viết kết luận cuối cùng.

Chạy kiểm tra tự động trước khi train:

```powershell
.\venv\Scripts\python.exe training\inspect_dataset.py --data datasets\vn5\data.yaml
```

Script sẽ chặn split trống, nhãn thiếu/sai định dạng, class id ngoài 0..4 và tên ảnh
trùng giữa train/val/test. Việc này không thay thế kiểm tra thủ công các bounding box.

## 3. Fine-tune và so sánh công bằng

Huấn luyện các cấu hình trên **cùng dataset, cùng split, số epoch, ảnh đầu vào và
thiết bị**. Với GPU NVIDIA đầu tiên dùng `--device 0`; trên CPU dùng `--device cpu`.

```powershell
.\venv\Scripts\python.exe training\train.py --data datasets\vn5\data.yaml --model yolov8n.pt --epochs 50 --imgsz 640 --batch 16 --device 0 --name vn5_v8n
.\venv\Scripts\python.exe training\train.py --data datasets\vn5\data.yaml --model yolov8s.pt --epochs 50 --imgsz 640 --batch 16 --device 0 --name vn5_v8s
.\venv\Scripts\python.exe training\train.py --data datasets\vn5\data.yaml --model yolov8m.pt --epochs 50 --imgsz 640 --batch 16 --device 0 --name vn5_v8m
```

Mỗi lần chạy sẽ chép `best.pt` vào `models/` với tên tương ứng. Lưu cả biểu đồ loss,
confusion matrix và seed/cấu hình vào `runs/` để đối chiếu khi viết báo cáo.

## 4. Đánh giá và benchmark

Đánh giá các trọng số đã fine-tune trên **test độc lập**:

```powershell
.\venv\Scripts\python.exe training\evaluate.py `
  --data datasets\vn5\data.yaml `
  --models vn5_v8n.pt vn5_v8s.pt vn5_v8m.pt `
  --split test --imgsz 640 --device 0
```

Lệnh tạo `results/comparison.csv` và `results/comparison.md` gồm Precision, Recall,
mAP50, mAP50-95, thời gian/ảnh, FPS, số tham số và dung lượng.

Đo tốc độ end-to-end trên một video giao thông không thuộc train/val/test:

```powershell
.\venv\Scripts\python.exe training\benchmark_pipeline.py `
  --video D:\du_lieu\demo_giao_thong.mp4 `
  --models vn5_v8n.pt vn5_v8s.pt vn5_v8m.pt `
  --imgsz 320 480 640 --target-fps 15
```

Ghi rõ CPU/GPU, RAM, hệ điều hành, Python, Ultralytics, kích thước ảnh và ngưỡng
confidence. Chỉ kết luận “thời gian thực” khi FPS pipeline đáp ứng ngưỡng video gốc
hoặc ngưỡng mục tiêu đã công bố.

## 5. Tiêu chí chọn model triển khai

Ưu tiên model có mAP50-95/Recall phù hợp và FPS end-to-end đạt mục tiêu trên phần cứng
demo. Không so sánh trực tiếp mAP của trọng số COCO gốc với model five-class fine-tune:
không gian nhãn khác nhau. Dùng model chiến thắng làm lựa chọn mặc định của website,
nhưng giữ `yolov8n.pt` làm baseline để minh họa hoạt động ban đầu.
