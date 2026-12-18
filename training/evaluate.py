"""Đánh giá và so sánh nhiều mô hình: mAP50, mAP50-95, Precision, Recall, FPS, số tham số, dung lượng.

Ví dụ:
  python training/evaluate.py --data datasets/vn5/data.yaml --models yolov8n.pt yolov8s.pt models/vn5_v8n.pt --split val
Kết quả ghi ra results/comparison.csv và results/comparison.md (dán thẳng vào báo cáo chương 3).
Các mô hình có không gian nhãn khác dataset được đối chiếu theo tên lớp.
"""
import argparse
import csv
import time
from pathlib import Path

import yaml
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator

ROOT = Path(__file__).resolve().parent.parent


class AlignedValidator(DetectionValidator):
    """Project post-NMS detections into dataset class order before scoring."""

    def init_metrics(self, model):
        super().init_metrics(model)
        target = self.data["names"]
        source = {name: idx for idx, name in model.names.items()}
        self.lookup = torch.full((len(source),), -1, device=self.device)
        for idx, name in target.items():
            self.lookup[source[name]] = idx
        self.metrics.names = target

    def postprocess(self, preds):
        aligned = []
        for pred in super().postprocess(preds):
            cls = self.lookup[pred["cls"].long()]
            keep = cls >= 0
            selected = {key: value[keep] for key, value in pred.items()}
            selected["cls"] = cls[keep].to(pred["cls"].dtype)
            aligned.append(selected)
        return aligned


def measure_fps(model, data_yaml: str, split: str, imgsz: int, device, n: int = 40):
    """Đo tốc độ suy luận thuần (ms/ảnh và FPS) trên n ảnh của tập đánh giá, sau khi khởi động."""
    cfg = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    d = Path(cfg["path"]) / cfg.get(split, cfg["val"])
    imgs = sorted(p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})[:n]
    for p in imgs[:3]:
        model.predict(str(p), imgsz=imgsz, device=device, verbose=False)
    t0 = time.perf_counter()
    for p in imgs:
        model.predict(str(p), imgsz=imgsz, device=device, verbose=False)
    ms = (time.perf_counter() - t0) / max(len(imgs), 1) * 1000
    return ms, 1000 / ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--stem", default="comparison")
    ap.add_argument("--per-class-model", help="Tên tệp trọng số cần xuất AP từng lớp")
    a = ap.parse_args()

    rows = []
    for m in a.models:
        path = m if Path(m).exists() else (str(ROOT / "models" / m) if (ROOT / "models" / m).exists() else m)
        print(f"\n=== {m} ===")
        model = YOLO(path)
        r = model.val(validator=AlignedValidator, data=a.data, split=a.split, imgsz=a.imgsz, device=a.device, verbose=False, plots=False)
        if Path(m).name == a.per_class_model:
            lines = [f"# {a.split} · {a.per_class_model} · imgsz {a.imgsz}", "",
                     "| Lớp | Số khung bao | Precision | Recall | AP50 | AP50–95 |",
                     "|---|---:|---:|---:|---:|---:|"]
            for i, cls in enumerate(r.box.ap_class_index):
                values = " | ".join(f"{v:.4f}" for v in r.box.class_result(i))
                lines.append(f"| {r.names[cls]} | {r.nt_per_class[cls]} | {values} |")
            out = Path(a.out)
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{a.split}_per_class.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        ms, fps = measure_fps(model, a.data, a.split, a.imgsz, a.device)
        params = sum(p.numel() for p in model.model.parameters()) / 1e6
        rows.append({
            "model": Path(m).name, "precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4),
            "mAP50": round(float(r.box.map50), 4), "mAP50-95": round(float(r.box.map), 4),
            "ms_per_img": round(ms, 1), "FPS": round(fps, 1),
            "params_M": round(params, 2), "size_MB": round(Path(path).stat().st_size / 1e6, 1) if Path(path).exists() else "",
        })

    out = Path(a.out); out.mkdir(exist_ok=True)
    keys = list(rows[0])
    with (out / f"{a.stem}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    (out / f"{a.stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
