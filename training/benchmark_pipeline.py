"""Đo khả năng đáp ứng thời gian thực của toàn bộ pipeline (đọc khung -> YOLO + ByteTrack -> vẽ -> mã hóa JPEG).

Khác evaluate.py (đo suy luận thuần trên ảnh tĩnh), script này đo đúng đường đi của ứng dụng web trên một video thật.
Ví dụ:
  python training/benchmark_pipeline.py --video traffic.mp4 --models yolov8n.pt vn5_v8n.pt --imgsz 320 480 640
Kết quả: bảng FPS trung bình, độ trễ trung bình/p95 mỗi khung, và kết luận có đạt thời gian thực
(FPS >= FPS gốc của video, hoặc >= --target-fps) hay không. Ghi ra results/benchmark.md và results/benchmark.csv.
"""
import argparse
import csv
import statistics as st
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.detector import VehicleDetector, draw  # noqa: E402


def run(video: str, model: str, imgsz: int, conf: float, max_frames: int):
    det = VehicleDetector(model, conf, imgsz)
    cap = cv2.VideoCapture(video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    lat, n = [], 0
    ok, f = cap.read()
    det.detect(f, True)                       # khởi động (không tính)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    t_all = time.perf_counter()
    while n < max_frames:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        dets, _ = det.detect(frame, True)
        cv2.imencode(".jpg", draw(frame, dets), [cv2.IMWRITE_JPEG_QUALITY, 80])
        lat.append((time.perf_counter() - t0) * 1000)
        n += 1
    total = time.perf_counter() - t_all
    cap.release()
    lat.sort()
    return {"model": model, "imgsz": imgsz, "frames": n, "src_fps": round(src_fps, 1),
            "fps": round(n / total, 1), "latency_ms_avg": round(st.mean(lat), 1),
            "latency_ms_p95": round(lat[int(0.95 * (len(lat) - 1))], 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--models", nargs="+", default=["yolov8n.pt"])
    ap.add_argument("--imgsz", nargs="+", type=int, default=[320, 640])
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--max-frames", type=int, default=300)
    ap.add_argument("--target-fps", type=float, default=15, help="ngưỡng 'thời gian thực' tối thiểu")
    ap.add_argument("--stem", default="benchmark", help="Tên bảng kết quả trong results/")
    a = ap.parse_args()

    rows = []
    for m in a.models:
        for s in a.imgsz:
            print(f"-> {m} @ {s}px ...", flush=True)
            r = run(a.video, m, s, a.conf, a.max_frames)
            r["real_time"] = "Đạt" if r["fps"] >= min(r["src_fps"], a.target_fps) else "Không đạt"
            rows.append(r)

    out = ROOT / "results"; out.mkdir(exist_ok=True)
    keys = list(rows[0])
    with (out / f"{a.stem}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)] + ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    (out / f"{a.stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))
    print(f"\n'Đạt' khi FPS >= min(FPS gốc của video, {a.target_fps}). Đã ghi {out / (a.stem + '.md')}")


if __name__ == "__main__":
    main()
