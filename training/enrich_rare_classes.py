"""Supplement vn5 train/val with annotated COCO road scenes. Run from project root."""
import hashlib
import json
import random
from collections import defaultdict
from http.client import HTTPException
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

DATA = Path("datasets/vn5")
CACHE = Path("datasets/raw/rare_vehicles")
CLASSES = {2: 0, 3: 1, 4: 2, 6: 3, 8: 4}


def signature(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")


def fetch(im):
    name = im["file_name"]
    assert name == f"{im['id']:012d}.jpg"
    path = CACHE / name
    if not path.exists():
        try:
            with urlopen("https://s3.amazonaws.com/images.cocodataset.org/val2017/" + name, timeout=12) as resp:
                blob = resp.read()
        except (OSError, HTTPException):
            return None
        image = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
        assert image.shape[:2] == (im["height"], im["width"])
        path.write_bytes(blob)
    return path


def main():
    source = json.loads(Path("datasets/raw/instances_val2017.json").read_bytes())
    groups = defaultdict(list)
    for ann in source["annotations"]:
        if ann["category_id"] in CLASSES:
            groups[ann["image_id"]].append(ann)
    CACHE.mkdir(exist_ok=True)
    photos = sorted(source["images"], key=lambda im: im["id"])
    random.Random(20261201).shuffle(photos)
    existing = list((DATA / "images").glob("*/*.jpg"))
    seen = [signature(cv2.imread(str(p))) for p in existing if not p.name.startswith("rare17_")]
    used = {int(p.stem.split("_")[-1]) for p in existing if p.name.startswith(("cocostreet_", "coco128_"))}
    records = []
    used.add(295809)  # Bicycle pictogram painted on the road.
    if any(p.name.startswith("rare17_") for p in existing):
        raise SystemExit("Supplement already present; inspect the manifest before reimporting.")
    for category, limit in [(2, 64), (6, 40), (8, 18)]:
        candidates = []
        for im in photos:
            anns = groups[im["id"]]
            categories = {a["category_id"] for a in anns}
            if im["id"] in used or not categories.intersection({3, 4, 6, 8} - {category}):
                continue
            if any(a["iscrowd"] for a in anns):
                continue
            if any(a["category_id"] == category and min(a["bbox"][2:]) >= 20 for a in anns):
                candidates.append(im)
        selected = candidates[:limit]
        with ThreadPoolExecutor(6) as pool:
            staged = list(pool.map(fetch, selected))
        count = 0
        for im, path in zip(selected, staged):
            if path is None:
                continue
            sig = signature(cv2.imread(str(path)))
            if any((sig ^ other).bit_count() <= 3 for other in seen):
                continue
            seen.append(sig)
            used.add(im["id"])
            w, h = im["width"], im["height"]
            rows = []
            for a in groups[im["id"]]:
                x, y, bw, bh = a["bbox"]
                x1, y1, x2, y2 = max(x,0), max(y,0), min(x+bw,w), min(y+bh,h)
                assert x2 > x1 and y2 > y1
                rows.append(f"{CLASSES[a['category_id']]} {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}")
            split = "val" if count % 4 == 0 else "train"
            name = "rare17_" + path.stem
            blob = path.read_bytes()
            (DATA/"images"/split/(name+".jpg")).write_bytes(blob)
            (DATA/"labels"/split/(name+".txt")).write_text("\n".join(rows)+"\n")
            records.append(dict(image=im, split=split, sha256=hashlib.sha256(blob).hexdigest()))
            count += 1
        print(category, count, flush=True)
    (CACHE/"manifest.json").write_text(json.dumps(dict(licenses=source["licenses"], images=records),indent=2))


if __name__ == "__main__":
    main()
