"""Kiểm tra dataset YOLO 5 lớp trước khi fine-tune.

Phát hiện các lỗi thường làm kết quả mAP không đáng tin cậy: split trống,
ảnh thiếu nhãn, class id ngoài 0..4 và trùng tên ảnh giữa các split.

Ví dụ:
  python training/inspect_dataset.py --data datasets/vn5/data.yaml
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# PowerShell Windows có thể dùng code page cp1252/cp437; thông báo tiếng Việt
# phải luôn in được để script không lỗi ngay cả khi gọi --help.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")


def image_dir(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def inspect_split(name: str, images: Path, expected_classes: int) -> tuple[set[str], Counter, list[str]]:
    stems: set[str] = set()
    counts: Counter = Counter()
    problems: list[str] = []
    if not images.is_dir():
        return stems, counts, [f"Không có thư mục ảnh cho split '{name}': {images}"]

    labels = images.parent.parent / "labels" / images.name
    files = [p for p in images.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
    if not files:
        problems.append(f"Split '{name}' không có ảnh.")
    for image in files:
        stems.add(image.stem)
        label = labels / f"{image.stem}.txt"
        if not label.exists():
            problems.append(f"Thiếu nhãn: {label}")
            continue
        for line_no, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
            cells = line.split()
            if not cells:
                continue
            try:
                class_id = int(float(cells[0]))
            except ValueError:
                problems.append(f"Nhãn không hợp lệ: {label}:{line_no}")
                continue
            if len(cells) != 5 or not 0 <= class_id < expected_classes:
                problems.append(f"Nhãn ngoài chuẩn YOLO 5 lớp: {label}:{line_no}")
                continue
            counts[class_id] += 1
    print(f"{name}: {len(files)} ảnh, {sum(counts.values())} bounding box, "
          + ", ".join(f"class {i}={counts[i]}" for i in range(expected_classes)))
    return stems, counts, problems


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path, help="đường dẫn data.yaml của dataset đã chuẩn hóa")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    root = Path(cfg.get("path", args.data.parent))
    if not root.is_absolute():
        root = (args.data.parent / root).resolve()
    names = cfg.get("names", {})
    class_count = len(names)
    if class_count != 5:
        raise SystemExit(f"Dataset phải có đúng 5 lớp, hiện có {class_count}: {names}")

    all_stems: dict[str, set[str]] = {}
    problems: list[str] = []
    for split in ("train", "val", "test"):
        if split not in cfg:
            if split == "test":
                print("test: chưa cấu hình (cần bổ sung để đánh giá độc lập)")
                continue
            problems.append(f"Thiếu split bắt buộc '{split}' trong data.yaml")
            continue
        stems, _, split_problems = inspect_split(split, image_dir(root, cfg[split]), class_count)
        all_stems[split] = stems
        problems.extend(split_problems)

    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        duplicate = all_stems.get(left, set()) & all_stems.get(right, set())
        if duplicate:
            problems.append(f"Rò rỉ dữ liệu: {len(duplicate)} tên ảnh trùng giữa {left}/{right} (ví dụ {sorted(duplicate)[:3]}).")

    if problems:
        print("\nLỖI DATASET:")
        print("\n".join(f"- {problem}" for problem in problems[:30]))
        if len(problems) > 30:
            print(f"- ... và {len(problems) - 30} lỗi khác")
        raise SystemExit(1)
    print("\nDataset hợp lệ để train. Lưu kết quả kiểm tra này vào nhật ký thực nghiệm.")


if __name__ == "__main__":
    main()
