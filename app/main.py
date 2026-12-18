"""Backend FastAPI: tải video / kết nối luồng, suy luận YOLO, phát lại kết quả theo thời gian thực."""
from __future__ import annotations

import csv
import io
import json
import re
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .detector import VEHICLE_META, Stats, VehicleDetector, available_models, draw, find_content_box, update_stats

ROOT = Path(__file__).resolve().parent.parent
UPLOAD_DIR = ROOT / "uploads"
OUTPUT_DIR = ROOT / "outputs"
STATIC_DIR = ROOT / "static"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
ALLOWED_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_UPLOAD_MB = 500
MAX_RECORD_FRAMES = 20000          # giới hạn độ dài video kết quả được ghi lại
RECONNECT_TRIES, RECONNECT_WAIT = 3, 2.0
LABELS = [v[0] for v in VEHICLE_META.values()]
VALID_IMGSZ = (320, 480, 640, 800, 960)

app = FastAPI(title="Nhận diện & phân loại phương tiện giao thông (YOLO)")

# sid -> {"source", "kind", "stats", "stop"}
SESSIONS: dict[str, dict] = {}


def open_capture(source: str, kind: str) -> cv2.VideoCapture:
    """Mở nguồn video; với luồng mạng đặt thời gian chờ để không treo khi URL không phản hồi."""
    if kind == "stream" or source.lower().startswith(("http://", "https://")):
        return cv2.VideoCapture(source, cv2.CAP_FFMPEG,
                                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000])
    return cv2.VideoCapture(source)


def _is_youtube(url: str) -> bool:
    host = urlparse(url).hostname or ""
    return host in {"youtube.com", "youtu.be"} or host.endswith(".youtube.com")


def _resolve_youtube(url: str) -> tuple[str, str]:
    """Lấy link phát trực tiếp từ YouTube (tối đa 720p). Trả về (link, 'file' nếu video thường, 'stream' nếu livestream)."""
    try:
        from yt_dlp import YoutubeDL
        opts = {"quiet": True, "noplaylist": True, "socket_timeout": 10,
                "format": "best*[vcodec!=none][height<=720][ext=mp4][protocol=https]/best*[vcodec!=none][height<=720]/best*[vcodec!=none]"}
        with YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
        return info["url"], ("stream" if info.get("is_live") else "file")
    except Exception as e:
        detail = re.sub(r"\x1b\[[0-9;]*m", "", str(e))
        raise HTTPException(400, f"Không lấy được video YouTube: {detail[:200]}")


def _probe(source: str, kind: str) -> dict:
    cap = open_capture(source, kind)
    try:
        if not cap.isOpened():
            raise HTTPException(400, "Không mở được nguồn video: file hỏng, định dạng không đọc được hoặc URL không truy cập được")
        ok, _ = cap.read()
        if not ok:
            raise HTTPException(400, "Mở được nguồn nhưng không đọc được khung hình nào")
        return {"frames": max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 0), "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), "fps": cap.get(cv2.CAP_PROP_FPS)}
    finally:
        cap.release()


@app.get("/api/health")
def health():
    return {"status": "ok", "models": available_models(), "classes": LABELS}


@app.post("/api/source")
async def create_source(file: UploadFile | None = File(None), url: str | None = Form(None)):
    """Đăng ký nguồn: file video tải lên hoặc URL luồng (RTSP/HTTP/MJPEG/YouTube). Trả về id phiên."""
    sid = uuid.uuid4().hex[:10]
    if file is not None and file.filename:
        ext = Path(file.filename).suffix.lower()
        if ext not in ALLOWED_EXT:
            raise HTTPException(400, f"Định dạng không hỗ trợ ({ext or 'không có đuôi file'}). Chấp nhận: {', '.join(sorted(ALLOWED_EXT))}")
        dest = UPLOAD_DIR / f"{sid}{ext}"
        size = 0
        with dest.open("wb") as f:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_MB * 1024 * 1024:
                    f.close(); dest.unlink(missing_ok=True)
                    raise HTTPException(413, f"File quá lớn (tối đa {MAX_UPLOAD_MB} MB)")
                f.write(chunk)
        source, kind = str(dest), "file"
    elif url:
        url = url.strip()
        if not url.lower().startswith(("rtsp://", "http://", "https://", "rtmp://")):
            raise HTTPException(400, "URL phải bắt đầu bằng rtsp://, rtmp://, http:// hoặc https://")
        source, kind = url, "stream"
        if _is_youtube(url):
            source, kind = await run_in_threadpool(_resolve_youtube, url)
        elif urlparse(url).hostname in {"pexels.com", "www.pexels.com"}:
            match = re.search(r"/(?:video|download/video)/(?:[^/]*-)?(\d+)/?$", urlparse(url).path)
            if not match:
                raise HTTPException(400, "Hãy dán link trang của một video Pexels hoặc link MP4 trực tiếp.")
            source, kind = f"https://www.pexels.com/download/video/{match[1]}/", "file"
        elif Path(urlparse(url).path).suffix.lower() in ALLOWED_EXT:
            kind = "file"
    else:
        raise HTTPException(400, "Cần tải lên file video hoặc cung cấp URL luồng")

    try:
        info = await run_in_threadpool(_probe, source, kind)
    except HTTPException:
        if file is not None and file.filename:
            Path(source).unlink(missing_ok=True)   # bỏ file hỏng vừa tải lên
        raise
    SESSIONS[sid] = {"source": source, "kind": kind, "stats": None, "stop": threading.Event()}
    return {"id": sid, "kind": kind, **info}


def _mjpeg(sid: str, model: str, conf: float, imgsz: int, pace: bool, autocrop: bool = True):
    sess = SESSIONS[sid]
    sess["stop"].clear()
    stats = Stats(status="running")
    sess["stats"] = stats
    kind = sess["kind"]
    out_path = OUTPUT_DIR / f"{sid}.mp4"
    writer = None
    cap = open_capture(sess["source"], kind)
    stats.total_frames = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 0) if kind == "file" else 0
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    src_fps = src_fps if 1 < src_fps < 120 else 25.0
    crop = None                      # vùng ảnh thật (cắt dải đen), xác định ở khung đầu tiên
    end_status = "stopped"           # nếu client ngắt giữa chừng / bấm Dừng
    try:
        det = VehicleDetector(model, conf, imgsz)
        t_start = t_prev = time.perf_counter()
        ema = 0.0
        while not sess["stop"].is_set():
            t_frame = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                if kind == "file":
                    if stats.frame == 0:
                        raise RuntimeError("Không đọc được khung hình nào từ video (file có thể bị hỏng)")
                    end_status = "finished"; break
                # Luồng mạng: thử kết nối lại vài lần trước khi báo lỗi
                frame = None
                for k in range(1, RECONNECT_TRIES + 1):
                    stats.status = "reconnecting"
                    stats.add_event("warn", f"Mất kết nối với nguồn video, đang thử kết nối lại ({k}/{RECONNECT_TRIES})…")
                    if sess["stop"].wait(RECONNECT_WAIT):
                        break
                    cap.release()
                    cap = open_capture(sess["source"], kind)
                    ok2, fr2 = cap.read() if cap.isOpened() else (False, None)
                    if ok2:
                        frame = fr2; stats.status = "running"
                        stats.add_event("info", "Đã kết nối lại với nguồn video")
                        break
                if frame is None:
                    if sess["stop"].is_set():
                        break
                    raise ConnectionError(f"Mất kết nối với nguồn video sau {RECONNECT_TRIES} lần thử lại")

            if stats.frame == 0 and autocrop:
                crop = find_content_box(frame)
                if crop:
                    stats.add_event("info", "Đã tự động cắt dải đen của video để nhận diện chính xác hơn")
            if crop:
                frame = frame[crop[1]:crop[3], crop[0]:crop[2]].copy()
            dets, ms = det.detect(frame, track=True)
            update_stats(stats, dets, ms)
            stats.frame += 1
            out = draw(frame, dets)

            if stats.frame <= MAX_RECORD_FRAMES:      # ghi video kết quả
                if writer is None:
                    h, w = out.shape[:2]
                    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
                writer.write(out)

            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                continue
            if pace and kind == "file":               # phát đúng nhịp gốc của video
                wait = 1.0 / src_fps - (time.perf_counter() - t_frame)
                if wait > 0:
                    time.sleep(wait)
            now = time.perf_counter()
            inst = 1.0 / max(now - t_prev, 1e-6)
            t_prev = now
            ema = inst if ema == 0 else 0.9 * ema + 0.1 * inst
            stats.fps = ema
            if len(stats.log) < 200000:
                stats.log.append([stats.frame, round(now - t_start, 3), round(ema, 2), round(ms, 1)]
                                 + [stats.current.get(n, 0) for n in LABELS])
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
    except Exception as e:                            # báo lỗi cho giao diện thay vì để luồng chết im lặng
        end_status = "error"
        stats.error = str(e)
        stats.add_event("error", f"Lỗi xử lý: {e}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        stats.result_ready = out_path.exists() and stats.frame > 0
        if end_status == "finished":
            stats.add_event("info", f"Hoàn tất xử lý {stats.frame} khung hình")
        stats.status = end_status


@app.get("/api/stream/{sid}")
def stream(sid: str, model: str = "yolov8n.pt", conf: float = 0.4, imgsz: int = 640, pace: bool = True, autocrop: bool = True):
    if sid not in SESSIONS:
        raise HTTPException(404, "Không tìm thấy phiên")
    if model not in available_models():
        raise HTTPException(400, "Mô hình không có sẵn")
    conf = min(max(conf, 0.05), 0.95)
    imgsz = imgsz if imgsz in VALID_IMGSZ else 640
    return StreamingResponse(_mjpeg(sid, model, conf, imgsz, pace, autocrop),
                             media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@app.get("/api/stats/{sid}")
def get_stats(sid: str):
    s = SESSIONS.get(sid)
    if not s:
        raise HTTPException(404, "Không tìm thấy phiên")
    return (s["stats"] or Stats()).to_dict()


@app.post("/api/stop/{sid}")
def stop(sid: str):
    s = SESSIONS.get(sid)
    if s:
        s["stop"].set()
    return {"ok": True}


@app.get("/api/result/{sid}")
def result_video(sid: str):
    """Tải video kết quả (đã vẽ khung, nhãn, độ tin cậy). Định dạng MP4 (mp4v): mở bằng VLC/Windows Media Player."""
    s = SESSIONS.get(sid)
    p = OUTPUT_DIR / f"{sid}.mp4"
    if not s or not s["stats"] or not s["stats"].result_ready or not p.exists():
        raise HTTPException(404, "Chưa có video kết quả (hãy đợi xử lý xong hoặc bấm Dừng)")
    return FileResponse(p, media_type="video/mp4", filename=f"ket_qua_{sid}.mp4")


@app.get("/api/log/{sid}")
def log_csv(sid: str):
    """Thống kê từng khung hình (FPS, thời gian suy luận, số xe theo loại) dạng CSV để đưa vào báo cáo."""
    s = SESSIONS.get(sid)
    if not s or not s["stats"] or not s["stats"].log:
        raise HTTPException(404, "Chưa có dữ liệu thống kê")
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["frame", "time_s", "fps", "inference_ms"] + LABELS)
    w.writerows(s["stats"].log)
    return Response(buf.getvalue().encode("utf-8-sig"), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="thong_ke_{sid}.csv"'})


@app.websocket("/ws/webcam")
async def ws_webcam(ws: WebSocket, model: str = "yolov8n.pt", conf: float = 0.4, imgsz: int = 640):
    """Webcam: trình duyệt gửi từng khung JPEG, server trả JSON các phát hiện để trình duyệt tự vẽ."""
    await ws.accept()
    try:
        if model not in available_models():
            await ws.send_text(json.dumps({"error": "Mô hình không có sẵn"})); await ws.close(code=1008); return
        det = await run_in_threadpool(VehicleDetector, model, min(max(conf, 0.05), 0.95),
                                      imgsz if imgsz in VALID_IMGSZ else 640)
        while True:
            data = await ws.receive_bytes()
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            h, w = frame.shape[:2]
            dets, ms = await run_in_threadpool(det.detect, frame, True)
            await ws.send_text(json.dumps({"w": w, "h": h, "ms": round(ms, 1), "dets": dets}))
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await ws.send_text(json.dumps({"error": f"Lỗi xử lý: {e}"})); await ws.close(code=1011)
        except Exception:
            pass


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
