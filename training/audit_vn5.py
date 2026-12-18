"""Audit the current vn5 snapshot from the project root. Run with the project venv."""
import hashlib
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np


def provenance(stem):
    prefix, _, rest = stem.partition("_")
    if prefix in {"coco128", "cocostreet", "rare17"}:
        return prefix, f"COCO:{int(rest)}"
    if prefix == "uad2":
        return "UA-DETRAC", rest.split("_img")[0]
    if prefix in {"minibus", "road"}:
        if rest.startswith("49702cd2b4_"):
            return "video_49702cd2b4", "video:49702cd2b4"
        return "user_photo", None
    if prefix.startswith(("train", "val", "test")) and prefix[-2:].isdigit():
        return "VN_Roboflow", f"VN:{prefix}"
    raise ValueError(f"Unknown source: {stem}")


def main():
    root = Path(__file__).resolve().parents[1] / "datasets/vn5"
    groups = defaultdict(set)
    signatures = defaultdict(list)
    counts = defaultdict(Counter)
    for split in ("train", "val", "test"):
        for p in sorted((root / "images" / split).iterdir()):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            source, group = provenance(p.stem)
            if group:
                groups[split].add(group)
            count = counts[split, source]
            count["images"] += 1
            for row in (root / "labels" / split / (p.stem + ".txt")).read_text().splitlines():
                cls, *coords = row.split()
                x, y, w, h = map(float, coords)
                if (int(cls) not in range(5) or not (w > 0 and h > 0)
                        or not all(-1e-6 <= v <= 1 + 1e-6 for v in
                                   (x-w/2, y-h/2, x+w/2, y+h/2))):
                    raise ValueError(f"{p.stem}: {row}")
                count[int(cls)] += 1
            gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
            dhash = int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")
            signatures[split].append((hashlib.sha256(p.read_bytes()).digest(), dhash))
    print("split source images bicycle car motorcycle bus truck")
    for (split, source), c in counts.items():
        print(split, source, c["images"], *(c[i] for i in range(5)))
    for a, b in combinations(signatures, 2):
        pairs = [(pa, pb) for pa in signatures[a] for pb in signatures[b]]
        print(a, b, "exact pairs:", sum(x[0] == y[0] for x, y in pairs),
              "near pairs:", sum((x[1] ^ y[1]).bit_count() <= 4 for x, y in pairs),
              "shared known groups:", sorted(groups[a] & groups[b]))


if __name__ == "__main__":
    main()
