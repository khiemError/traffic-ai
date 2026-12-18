# Kiểm thử trên năm video giao thông

CPU, imgsz 480, ngưỡng tin cậy 0,40. Mỗi mô hình xử lý 100 khung liên tiếp ở giữa mỗi video trong `D:/Videos/test`. Cột start_frame trong CSV tính từ 0. Mỗi lượt chạy có bộ theo dõi riêng và khởi động bằng khung ngay trước đoạn đo.

## Tổng hợp trên 500 khung mỗi mô hình

| Mô hình | Video | Khung | Xe đạp | Ô tô | Xe máy | Xe buýt | Xe tải | Lượt | Tin cậy TB (%) | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vn5_v8n_e50.pt | ALL | 500 | 3 | 1679 | 1272 | 139 | 16 | 3109 | 74.47 | 23.32 |
| vn5_v8s_e50.pt | ALL | 500 | 0 | 1999 | 1486 | 160 | 10 | 3655 | 74.79 | 12.92 |
| vn5_y11n_e50.pt | ALL | 500 | 0 | 1816 | 1231 | 137 | 0 | 3184 | 74.05 | 24.84 |

Mỗi khung bao sau ByteTrack tính một lượt. Cùng một xe có thể xuất hiện ở nhiều khung. Độ tin cậy trung bình tính trên tất cả lượt phát hiện. Các đoạn này chưa có nhãn đối chiếu đầy đủ để tính độ chính xác.

FPS bằng tổng số khung chia tổng thời gian đọc, cắt viền, nhận diện, theo dõi, cập nhật thống kê, vẽ và mã hóa JPEG chất lượng 80. Phép đo loại trừ khởi động, ghi MP4, truyền mạng và hiển thị trình duyệt.

## Chi tiết theo video

| Mô hình | Video | Khung | Xe đạp | Ô tô | Xe máy | Xe buýt | Xe tải | Lượt | Tin cậy TB (%) | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vn5_v8n_e50.pt | traffic.mp4 | 100 | 0 | 463 | 0 | 2 | 5 | 470 | 71.16 | 19.66 |
| vn5_v8n_e50.pt | test.mp4 | 100 | 0 | 131 | 1180 | 0 | 0 | 1311 | 67.76 | 23.38 |
| vn5_v8n_e50.pt | istockphoto-1213768728-640_adpp_is.mp4 | 100 | 0 | 269 | 0 | 0 | 0 | 269 | 74.91 | 21.62 |
| vn5_v8n_e50.pt | istockphoto-610455574-640_adpp_is.mp4 | 100 | 0 | 289 | 0 | 76 | 8 | 373 | 83.83 | 26.98 |
| vn5_v8n_e50.pt | istockphoto-931502136-640_adpp_is.mp4 | 100 | 3 | 527 | 92 | 61 | 3 | 686 | 84.32 | 26.73 |
| vn5_v8s_e50.pt | traffic.mp4 | 100 | 0 | 628 | 0 | 0 | 0 | 628 | 69.92 | 11.55 |
| vn5_v8s_e50.pt | test.mp4 | 100 | 0 | 165 | 1449 | 10 | 0 | 1624 | 67.8 | 12.42 |
| vn5_v8s_e50.pt | istockphoto-1213768728-640_adpp_is.mp4 | 100 | 0 | 315 | 0 | 0 | 0 | 315 | 78.74 | 13.86 |
| vn5_v8s_e50.pt | istockphoto-610455574-640_adpp_is.mp4 | 100 | 0 | 309 | 0 | 78 | 0 | 387 | 87.59 | 13.68 |
| vn5_v8s_e50.pt | istockphoto-931502136-640_adpp_is.mp4 | 100 | 0 | 582 | 37 | 72 | 10 | 701 | 86.54 | 13.39 |
| vn5_y11n_e50.pt | traffic.mp4 | 100 | 0 | 517 | 0 | 0 | 0 | 517 | 64.16 | 20.12 |
| vn5_y11n_e50.pt | test.mp4 | 100 | 0 | 164 | 1159 | 0 | 0 | 1323 | 68.43 | 23.3 |
| vn5_y11n_e50.pt | istockphoto-1213768728-640_adpp_is.mp4 | 100 | 0 | 250 | 0 | 0 | 0 | 250 | 73.92 | 28.12 |
| vn5_y11n_e50.pt | istockphoto-610455574-640_adpp_is.mp4 | 100 | 0 | 308 | 0 | 78 | 0 | 386 | 86.37 | 28.01 |
| vn5_y11n_e50.pt | istockphoto-931502136-640_adpp_is.mp4 | 100 | 0 | 577 | 72 | 59 | 0 | 708 | 85.09 | 26.75 |
