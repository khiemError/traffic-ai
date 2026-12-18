"""Chuẩn hóa một tập dữ liệu định dạng YOLO về đúng 5 lớp phương tiện của đề tài.

Hỗ trợ cả hai cách tổ chức thư mục:
  A) src/images/{train,val,test} + src/labels/{train,val,test}   (kiểu Ultralytics/COCO)
  B) src/{train,valid,test}/images + src/{train,valid,test}/labels (kiểu Roboflow)
Nhãn nguồn được ánh xạ theo tên lớp (đọc từ data.yaml của nguồn); lớp không phải xe bị bỏ.
Nếu nguồn không có tập val thì tự tách 20% từ train.

Ví dụ:
  python training/prepare_dataset.py --src D:/data/vn_traffic --dst datasets/vn5
"""
import argparse
import random
import shutil
import unicodedata
from pathlib import Path

import yaml

TARGET = ["bicycle", "car", "motorcycle", "bus", "truck"]  # id 0..4
ALIASES = {
    "bicycle": "bicycle", "bike": "bicycle", "cycle": "bicycle", "xe dap": "bicycle", "xedap": "bicycle",
    "car": "car", "o to": "car", "oto": "car", "sedan": "car", "taxi": "car", "van": "car", "suv": "car",
    "motorcycle": "motorcycle", "motorbike": "motorcycle", "motor bike": "motorcycle", "motor": "motorcycle", "xe may": "motorcycle", "xemay": "motorcycle",
    "bus": "bus", "xe buyt": "bus", "xebuyt": "bus",
    "truck": "truck", "lorry": "truck", "xe tai": "truck", "xetai": "truck",
}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_NAMES = {"train": ["train", "train2017"], "val": ["val", "valid", "validation", "val2017"], "test": ["test"]}


def norm(s: str) -> str:
    """Chuẩn hóa tên lớp, kể cả nhãn tiếng Việt có dấu từ dataset nguồn."""
    # ``đ``/``Đ`` không phân rã thành ``d`` qua NFD, nên xử lý riêng trước.
    source = str(s).replace("đ", "d").replace("Đ", "D")
    plain = unicodedata.normalize("NFD", source).encode("ascii", "ignore").decode()
    return " ".join(plain.lower().replace("_", " ").replace("-", " ").split())


def find_split(src: Path, split: str):
    """Trả về (thư mục ảnh, thư mục nhãn) của một split, hoặc None."""
    for nm in SPLIT_NAMES[split]:
        for imgs, lbls in ((src / "images" / nm, src / "labels" / nm), (src / nm / "images", src / nm / "labels")):
            if imgs.is_dir() and lbls.is_dir():
                return imgs, lbls
    return None


def build_map(src: Path) -> dict[int, int]:
    ycfg = next(iter(list(src.glob("data.yaml")) + list(src.glob("*.yaml"))), None)
    if ycfg is None:
        raise SystemExit("Không thấy file data.yaml trong thư mục nguồn (cần để biết tên các lớp).")
    names = yaml.safe_load(ycfg.read_text(encoding="utf-8"))["names"]
    items = names.items() if isinstance(names, dict) else enumerate(names)
    mapping = {}
    for i, n in items:
        t = ALIASES.get(norm(n))
        if t:
            mapping[int(i)] = TARGET.index(t)
    print("Ánh xạ lớp nguồn -> đích:", {names[i] if not isinstance(names, dict) else names[i]: TARGET[j] for i, j in mapping.items()})
    if not mapping:
        raise SystemExit("Không lớp nào của nguồn khớp 5 lớp xe. Hãy bổ sung bảng ALIASES trong script.")
    return mapping


def convert(pairs, mapping, out_img: Path, out_lbl: Path, keep_empty: bool):
    out_img.mkdir(parents=True, exist_ok=True); out_lbl.mkdir(parents=True, exist_ok=True)
    kept = boxes = 0
    for img, lbl in pairs:
        lines = []
        if lbl.exists():
            for ln in lbl.read_text().splitlines():
                p = ln.split()
                if len(p) >= 5 and int(float(p[0])) in mapping:
                    coords = p[1:]
                    if len(coords) > 4:
                        if len(coords) < 6 or len(coords) % 2:
                            raise ValueError(f"Invalid polygon in {lbl}")
                        xs = list(map(float, coords[::2]))
                        ys = list(map(float, coords[1::2]))
                        left, right = min(xs), max(xs)
                        top, bottom = min(ys), max(ys)
                        coords = [str(v) for v in ((left + right) / 2, (top + bottom) / 2,
                                                   right - left, bottom - top)]
                    lines.append(" ".join([str(mapping[int(float(p[0]))])] + coords))
        if not lines and not keep_empty:
            continue
        shutil.copy2(img, out_img / img.name)
        (out_lbl / (img.stem + ".txt")).write_text("\n".join(lines))
        kept += 1; boxes += len(lines)
    return kept, boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--dst", default=Path("datasets/vn5"), type=Path)
    ap.add_argument("--keep-empty", action="store_true", help="giữ cả ảnh không có xe (làm ảnh nền)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    mapping = build_map(a.src)
    splits = {s: find_split(a.src, s) for s in SPLIT_NAMES}
    if splits["train"] is None:
        raise SystemExit("Không tìm thấy thư mục train (images/ + labels/).")

    def pairs_of(sp):
        imgs, lbls = sp
        return [(p, lbls / (p.stem + ".txt")) for p in sorted(imgs.iterdir()) if p.suffix.lower() in IMG_EXT]

    data = {s: pairs_of(sp) for s, sp in splits.items() if sp}
    if "val" not in data:
        random.Random(a.seed).shuffle(data["train"])
        k = max(1, int(0.2 * len(data["train"])))
        data["val"], data["train"] = data["train"][:k], data["train"][k:]
        print(f"Nguồn không có val: tách {k} ảnh từ train.")

    for s, pr in data.items():
        n, b = convert(pr, mapping, a.dst / "images" / s, a.dst / "labels" / s, a.keep_empty)
        print(f"{s}: {n} ảnh, {b} khung")

    cfg = {"path": str(a.dst.resolve()), "train": "images/train", "val": "images/val",
           "names": {i: n for i, n in enumerate(TARGET)}}
    if "test" in data:
        cfg["test"] = "images/test"
    (a.dst / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print("Đã ghi", a.dst / "data.yaml")


if __name__ == "__main__":
    main()
