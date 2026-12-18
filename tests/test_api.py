"""Kiểm thử tích hợp (End-to-end) cho backend: luồng bình thường và các kịch bản lỗi."""
import json
import time

import cv2
import pytest

from app.detector import VehicleDetector


# ---------- Cơ bản ----------
def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    j = r.json()
    assert "yolov8n.pt" in j["models"] and "Ô tô" in j["classes"]


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "Nhận diện" in r.text


def test_unknown_session_404(client):
    for path in ("/api/stats/nope", "/api/stream/nope", "/api/result/nope", "/api/log/nope"):
        assert client.get(path).status_code == 404


# ---------- Nguồn không hợp lệ: phải trả lỗi rõ ràng ----------
def test_reject_bad_extension(client, bus_image):
    r = client.post("/api/source", files={"file": ("anh.jpg", bus_image.read_bytes())})
    assert r.status_code == 400 and "Định dạng không hỗ trợ" in r.json()["detail"]


def test_reject_corrupt_video(client):
    r = client.post("/api/source", files={"file": ("hong.mp4", b"day khong phai video" * 100)})
    assert r.status_code == 400 and "Không mở được" in r.json()["detail"]


def test_reject_bad_url_scheme(client):
    r = client.post("/api/source", data={"url": "ftp://abc/x.mp4"})
    assert r.status_code == 400 and "URL phải bắt đầu" in r.json()["detail"]


def test_reject_unreachable_url(client):
    t = time.time()
    r = client.post("/api/source", data={"url": "http://127.0.0.1:9/khong_co.mp4"})
    assert r.status_code == 400
    assert time.time() - t < 20, "không được treo lâu khi URL không phản hồi"


def test_reject_empty_request(client):
    assert client.post("/api/source").status_code == 400


# ---------- Luồng xử lý đầy đủ ----------
def _upload(client, video):
    r = client.post("/api/source", files={"file": ("bus.mp4", video.read_bytes())})
    assert r.status_code == 200, r.text
    return r.json()


def test_full_pipeline(client, test_video):
    info = _upload(client, test_video)
    sid = info["id"]
    assert info["frames"] == 30 and info["width"] == 640 and info["height"] == 480

    n = 0
    with client.stream("GET", f"/api/stream/{sid}?pace=false&conf=0.4&imgsz=320") as r:
        assert r.status_code == 200 and "multipart/x-mixed-replace" in r.headers["content-type"]
        data = b"".join(r.iter_bytes())
        n = data.count(b"--frame")
    assert n == 30

    s = client.get(f"/api/stats/{sid}").json()
    assert s["status"] == "finished" and s["frame"] == 30 and s["error"] is None
    assert s["unique"].get("Xe buýt", 0) >= 1, "phải nhận ra xe buýt trong video mẫu"
    assert s["fps"] > 0 and s["inference_ms"] > 0
    assert any("Hoàn tất" in e["msg"] for e in s["events"])
    assert s["result_ready"] is True

    # video kết quả tải về mở được và đủ số khung
    res = client.get(f"/api/result/{sid}")
    assert res.status_code == 200 and len(res.content) > 1000
    p = test_video.parent / "ketqua.mp4"
    p.write_bytes(res.content)
    cap = cv2.VideoCapture(str(p))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 30
    cap.release()

    # file thống kê CSV
    lg = client.get(f"/api/log/{sid}")
    lines = lg.content.decode("utf-8-sig").strip().splitlines()
    assert lines[0].startswith("frame,time_s,fps,inference_ms") and len(lines) == 31


def test_stop_midway(live_server, test_video):
    """Dùng server thật (TestClient không phát từng khung nên không mô phỏng được việc bấm Dừng)."""
    import httpx
    base = live_server
    sid = httpx.post(f"{base}/api/source", files={"file": ("bus.mp4", test_video.read_bytes())}).json()["id"]
    with httpx.stream("GET", f"{base}/api/stream/{sid}?pace=true&imgsz=320", timeout=60) as r:
        it = r.iter_bytes()
        next(it)                                    # nhận khung đầu tiên rồi bấm Dừng
        assert httpx.post(f"{base}/api/stop/{sid}").json()["ok"]
        for _ in it:
            pass
    time.sleep(0.5)
    s = httpx.get(f"{base}/api/stats/{sid}").json()
    assert s["status"] == "stopped" and 1 <= s["frame"] < 30
    assert s["result_ready"] is True                # dừng giữa chừng vẫn lưu được video phần đã xử lý


def test_invalid_model_rejected(client, test_video):
    sid = _upload(client, test_video)["id"]
    assert client.get(f"/api/stream/{sid}?model=khong_co.pt").status_code == 400


def test_result_not_ready_before_processing(client, test_video):
    sid = _upload(client, test_video)["id"]
    assert client.get(f"/api/result/{sid}").status_code == 404


# ---------- Webcam (WebSocket) ----------
def test_websocket_detects_bus(client, bus_image):
    with client.websocket_connect("/ws/webcam?conf=0.4&imgsz=320") as ws:
        ws.send_bytes(bus_image.read_bytes())
        j = json.loads(ws.receive_text())
    assert j["w"] == 810 and j["h"] == 1080
    assert any(d["label"] == "Xe buýt" for d in j["dets"])


def test_websocket_invalid_model(client):
    with client.websocket_connect("/ws/webcam?model=khong_co.pt") as ws:
        assert "error" in json.loads(ws.receive_text())


# ---------- Mô hình ----------
def test_class_mapping_coco():
    det = VehicleDetector("yolov8n.pt")
    assert det.class_map == {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


# ---------- Tự cắt dải đen (video quay dọc) ----------
def test_autocrop_black_bars(client, bus_image, tmp_path):
    import cv2, numpy as np
    img = cv2.resize(cv2.imread(str(bus_image)), (360, 480))
    p = tmp_path / "doc.mp4"
    wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 480))
    for _ in range(10):
        canvas = np.zeros((480, 640, 3), np.uint8); canvas[:, 140:500] = img; wr.write(canvas)
    wr.release()
    sid = client.post("/api/source", files={"file": ("doc.mp4", p.read_bytes())}).json()["id"]
    with client.stream("GET", f"/api/stream/{sid}?pace=false&imgsz=320") as r:
        b"".join(r.iter_bytes())
    s = client.get(f"/api/stats/{sid}").json()
    assert any("cắt dải đen" in e["msg"] for e in s["events"])
    out = tmp_path / "kq.mp4"; out.write_bytes(client.get(f"/api/result/{sid}").content)
    cap = cv2.VideoCapture(str(out))
    assert abs(cap.get(cv2.CAP_PROP_FRAME_WIDTH) - 360) <= 2        # video kết quả đã được cắt
