"""Fine-tune YOLO trên tập 5 lớp phương tiện và chép best.pt vào models/ để web dùng.

Ví dụ:
  python training/train.py --data datasets/vn5/data.yaml --model yolov8n.pt --epochs 50 --name vn5_v8n
GPU: thêm --device 0   (CPU: --device cpu)
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolov8n.pt", help="trọng số khởi tạo (pretrained COCO)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr0", type=float, default=0.01, help="learning rate ban đầu")
    ap.add_argument("--patience", type=int, default=20, help="dừng sớm nếu không cải thiện")
    ap.add_argument("--device", default=None, help="0 = GPU đầu tiên, cpu = CPU")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--name", default="vn5")
    a = ap.parse_args()

    model = YOLO(str(ROOT / "models" / a.model) if (ROOT / "models" / a.model).exists() else a.model)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, lr0=a.lr0,
                patience=a.patience, device=a.device, workers=a.workers,
                project=str(ROOT / "runs"), name=a.name, exist_ok=True)

    best = ROOT / "runs" / a.name / "weights" / "best.pt"
    if best.exists():
        dst = ROOT / "models" / f"{a.name}.pt"
        shutil.copy2(best, dst)
        print(f"\nĐã chép {best} -> {dst}\nKhởi động lại web, mô hình sẽ xuất hiện trong danh sách chọn.")


if __name__ == "__main__":
    main()
