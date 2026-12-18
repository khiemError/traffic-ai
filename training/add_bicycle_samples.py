"""Add bicycle-positive COCO128 images to vn5 and produce a visual label sample."""
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import hashlib

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/vn5"
IDS = {1: 0, 2: 1, 3: 2, 5: 3, 7: 4}
NAMES = ["bicycle", "car", "motorcycle", "bus", "truck"]


def main():
    selected = []
    seen = {hashlib.sha256(p.read_bytes()).digest() for p in (DATA / "images").glob("*/*")
            if not p.name.startswith("coco128_")}
    with ZipFile(ROOT / "datasets/raw/coco128.zip") as archive:
        for label in sorted(archive.namelist()):
            if "/labels/" not in label or not label.endswith(".txt"):
                continue
            boxes = []
            for line in archive.read(label).decode().splitlines():
                cls, *coords = line.split()
                if int(cls) in IDS:
                    boxes.append(" ".join([str(IDS[int(cls)]), *coords]))
            if not any(box.startswith("0 ") for box in boxes):
                continue
            image = archive.read(label.replace("/labels/", "/images/")[:-4] + ".jpg")
            digest = hashlib.sha256(image).digest()
            if digest not in seen:
                seen.add(digest)
                selected.append(("coco128_" + Path(label).stem, image, boxes))
    counts = Counter()
    for i, (stem, image, boxes) in enumerate(selected):
        split = "val" if i % 4 == 0 else "train"
        (DATA / "images" / split / (stem + ".jpg")).write_bytes(image)
        (DATA / "labels" / split / (stem + ".txt")).write_text("\n".join(boxes) + "\n")
        counts[split] += 1
    print("COCO128 images:", counts)
    tiles = []
    for split in ("train", "val", "test"):
        paths = sorted((DATA / "images" / split).glob("*.jpg"))
        originals = [p for p in paths if not p.name.startswith("coco128_")]
        examples = [originals[len(originals)//2], next((p for p in paths if p.name.startswith("coco128_")), originals[-1])]
        for path in examples:
            img = cv2.resize(cv2.imread(str(path)), (384, 320))
            for line in (DATA / "labels" / split / (path.stem + ".txt")).read_text().splitlines():
                c, x, y, w, h = map(float, line.split())
                a, b = int((x-w/2)*384), int((y-h/2)*320)
                cv2.rectangle(img, (a,b), (int((x+w/2)*384),int((y+h/2)*320)), (0,255,0),1)
                cv2.putText(img,NAMES[int(c)],(a,max(b,12)),0,0.38,(0,255,255),1)
            tiles.append(img)
    cv2.imwrite(str(DATA / "label_preview.jpg"), np.vstack([np.hstack(tiles[i:i+2]) for i in (0,2,4)]))


if __name__ == "__main__":
    main()
