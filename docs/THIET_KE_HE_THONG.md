# Thiết kế hệ thống & đối chiếu đề cương

## 1. Kiến trúc tổng thể

```mermaid
flowchart LR
    subgraph Browser["Trình duyệt (Frontend HTML/JS)"]
        UI["Giao diện: chọn nguồn, Bắt đầu/Dừng,<br/>thống kê, thông báo lỗi, tải kết quả"]
        CAM["Webcam (getUserMedia)"]
    end
    subgraph Server["Backend FastAPI"]
        SRC["/api/source<br/>kiểm tra nguồn"]
        STR["/api/stream/{id}<br/>MJPEG đã vẽ khung"]
        STA["/api/stats /api/stop<br/>/api/result /api/log"]
        WS["/ws/webcam"]
        DET["VehicleDetector<br/>YOLOv8 + ByteTrack"]
        REC["Ghi video kết quả<br/>+ log từng khung"]
    end
    SRCV["Video tải lên / URL RTSP-HTTP / YouTube"]
    UI -- "file hoặc URL" --> SRC
    SRCV --> STR
    STR --> DET --> REC
    STR -- "MJPEG" --> UI
    UI -- "poll 0.4 s" --> STA
    CAM -- "khung JPEG" --> WS --> DET
    WS -- "JSON: box, nhãn, conf" --> UI
```

**Luồng xử lý một khung hình:** đọc khung (OpenCV) → YOLO suy luận + ByteTrack gán id → lọc 5 lớp xe → vẽ khung/nhãn/độ tin cậy → ghi vào video kết quả → mã hóa JPEG → đẩy ra trình duyệt. Số liệu (FPS, ms/khung, số xe theo loại) cập nhật vào `Stats` để giao diện hỏi định kỳ.

**Quyết định thiết kế chính**
- Mỗi phiên có một `VehicleDetector` riêng để bộ theo dõi không bị lẫn giữa các phiên.
- Lớp xe được xác định theo *tên lớp* của mô hình, nên dùng được cả mô hình COCO (80 lớp) lẫn mô hình đã fine-tune 5 lớp.
- Video file được phát đúng nhịp gốc (`pace=true`); luồng trực tiếp xử lý theo tốc độ máy bắt kịp.
- Mất kết nối luồng mạng: thử lại 3 lần (cách nhau 2 giây) rồi mới báo lỗi.
- Webcam chạy qua WebSocket: chỉ gửi khung mới khi khung trước đã có kết quả, tránh dồn hàng đợi gây trễ.

## 2. API

| Phương thức | Đường dẫn | Chức năng |
|---|---|---|
| GET | `/api/health` | Danh sách mô hình và lớp xe |
| POST | `/api/source` | Đăng ký nguồn (file hoặc URL/YouTube), kiểm tra hợp lệ, trả `id` |
| GET | `/api/stream/{id}` | Luồng MJPEG đã vẽ kết quả (`model`, `conf`, `imgsz`, `pace`) |
| GET | `/api/stats/{id}` | Trạng thái, FPS, ms/khung, số xe, sự kiện/thông báo |
| POST | `/api/stop/{id}` | Dừng xử lý |
| GET | `/api/result/{id}` | Tải video kết quả (MP4) |
| GET | `/api/log/{id}` | Tải thống kê từng khung (CSV) |
| WS | `/ws/webcam` | Webcam: nhận khung JPEG, trả JSON phát hiện |

Mã lỗi: 400 nguồn không hợp lệ, 404 không có phiên/kết quả, 413 file quá lớn.

## 3. Thông báo lỗi (theo đề cương: nguồn không hợp lệ, mất kết nối, lỗi xử lý)

| Tình huống | Hành vi |
|---|---|
| Sai định dạng file / file quá lớn | Chặn ngay ở trình duyệt, báo rõ lý do |
| File hỏng, URL sai giao thức, URL không truy cập được | Backend trả 400 kèm lý do, giao diện hiện thông báo đỏ |
| Mất kết nối luồng đang chạy | Báo vàng "đang thử kết nối lại (k/3)"; thành công thì báo xanh, thất bại thì báo lỗi |
| Lỗi trong lúc xử lý | Trạng thái "Lỗi" kèm nội dung |
| Mất kết nối tới server | Báo sau 3 lần hỏi thất bại liên tiếp |
| Webcam bị từ chối / không có / đang bận | Thông báo riêng cho từng trường hợp |

## 4. Đối chiếu PI trong đề cương

| PI | Yêu cầu | Hạng mục trong dự án | Trạng thái |
|---|---|---|---|
| 1.1 | Phạm vi, đầu vào/ra, quy ước 5 lớp | [Đặc tả PI 1.1–1.4](PI_1_BAI_TOAN_DU_LIEU_TIEU_CHI.md) | Đã lập đặc tả |
| 1.2 | Nguồn dữ liệu, số ảnh/khung, phân tách và yêu cầu người dùng | [Đặc tả PI 1.1–1.4](PI_1_BAI_TOAN_DU_LIEU_TIEU_CHI.md) | Đã lập đặc tả |
| 1.3 | Biểu diễn bài toán, giả thiết và cấu hình thực tế | [Đặc tả PI 1.1–1.4](PI_1_BAI_TOAN_DU_LIEU_TIEU_CHI.md) | Đã lập đặc tả |
| 1.4 | Chỉ số, phương pháp kiểm chứng và quy tắc chọn cấu hình | [Đặc tả PI 1.1–1.4](PI_1_BAI_TOAN_DU_LIEU_TIEU_CHI.md) | Đã lập đặc tả |
| 2.1 | Chọn mô hình, sơ đồ kiến trúc | YOLOv8 (n/s/m) | Cần viết phân tích so sánh vào báo cáo |
| 2.2 | Huấn luyện, fine-tune | `training/train.py`, `training/colab_train.ipynb` | Cần chạy trên GPU với dataset thật |
| 3.1 | Đánh giá trên tập kiểm thử độc lập | `evaluate.py --split test` | Cần dataset có tập test |
| 3.2 | So sánh các phiên bản | `evaluate.py --models ...` → `results/comparison.md` | Cần chạy |
| 4.1 | Kiến trúc web, tích hợp YOLO | FastAPI + frontend HTML/JS (mục 1, 2) | Đã có |
| 4.2 | Kiểm thử, ổn định, không giật lag | `tests/` (19 test: API, lỗi, giao diện thật), `benchmark_pipeline.py` | Đã có test; cần đo trên máy bảo vệ |

## 5. Kiểm thử

Chạy: `pip install -r requirements-dev.txt && playwright install chromium && pytest tests -q`

| Nhóm | Nội dung kiểm tra | File |
|---|---|---|
| API | health, trang chủ, 404, từ chối file sai đuôi/hỏng/URL sai/URL không truy cập | `tests/test_api.py` |
| Luồng đầy đủ | Tải video → đủ 30/30 khung → nhận ra xe buýt → tải được video kết quả và CSV | `tests/test_api.py` |
| Dừng giữa chừng | Bấm Dừng khi đang chạy, vẫn lưu được phần đã xử lý (server thật) | `tests/test_api.py` |
| Webcam | WebSocket trả phát hiện đúng; mô hình sai thì báo lỗi | `tests/test_api.py` |
| Giao diện | Trình duyệt thật: tải video, theo dõi, Dừng, các thông báo lỗi | `tests/test_ui.py` |

Test dùng video tổng hợp từ ảnh mẫu (`tests/assets/bus.jpg`) nên chạy được không cần Internet.

## 6. Hạn chế đã biết
- Video kết quả ghi bằng codec `mp4v`: trình duyệt không phát trực tiếp được, nhưng tải về mở bằng VLC/Windows Media Player.
- Luồng YouTube phụ thuộc `yt-dlp`; YouTube có thể chặn hoặc đổi cách phát, khi đó cần `pip install -U yt-dlp`.
- Không có GPU thì FPS thấp ở kích thước ảnh lớn (xem `benchmark_pipeline.py` để chọn `imgsz` phù hợp).
- Frontend hiện là HTML/JS thuần; đề cương PI 4.1 nêu Streamlit hoặc ReactJS, cần xác nhận với giảng viên hướng dẫn.
