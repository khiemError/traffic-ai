"""Stage COCO val2017 candidates for visual review, then import selected image IDs."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from urllib.request import urlopen

import cv2
import numpy as np

root = Path(__file__).resolve().parents[1] / "datasets"
cache = root / "raw/street_bicycles"
ids = {2: 0, 3: 1, 4: 2, 6: 3, 8: 4}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--select", nargs="+", type=int)
    args = parser.parse_args()
    data = json.loads((root / "raw/instances_val2017.json").read_bytes())
    cache.mkdir(exist_ok=True)
    groups = defaultdict(list)
    for a in data["annotations"]:
        if a["category_id"] in ids:
            groups[a["image_id"]].append(a)
    candidates = []
    for im in sorted(data["images"], key=lambda im: im["id"]):
        anns = groups[im["id"]]
        if (any(a["category_id"] == 2 and min(a["bbox"][2:]) >= 22 for a in anns)
            and any(a["category_id"] in (3,4,6,8) for a in anns)
            and not any(a["iscrowd"] for a in anns)):
            candidates.append(im)
    candidates = candidates[:32]
    def download(im):
        p = cache / im["file_name"]
        if not p.exists():
            with urlopen("https://s3.amazonaws.com/images.cocodataset.org/val2017/" + p.name, timeout=30) as r:
                blob = r.read()
            p.write_bytes(blob)
        return p
    panels = []
    records = []
    for im,p in zip(candidates, ThreadPoolExecutor(6).map(download,candidates)):
        img = cv2.imread(str(p))
        h,w = img.shape[:2]
        assert (h,w) == (im["height"], im["width"])
        labels = []
        for a in groups[im["id"]]:
            x,y,bw,bh = a["bbox"]
            x1,y1,x2,y2 = max(0,x),max(0,y),min(w,x+bw),min(h,y+bh)
            assert x2>x1 and y2>y1
            cls = ids[a["category_id"]]
            labels.append(f"{cls} {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}")
            cv2.rectangle(img,(int(x1),int(y1)),(int(x2),int(y2)),(0,255,0) if cls==0 else (255,180,0),2)
        tile=cv2.resize(img,(210,145))
        cv2.putText(tile,str(im["id"]),(2,18),0,.55,(0,0,255),2)
        panels.append(tile)
        if args.select and im["id"] in args.select:
            split = "val" if args.select.index(im["id"]) % 4 == 0 else "train"
            name = "cocostreet_" + p.stem
            (root/"vn5/images"/split/(name+".jpg")).write_bytes(p.read_bytes())
            (root/"vn5/labels"/split/(name+".txt")).write_text("\n".join(labels)+"\n")
            records.append(dict(image=im,split=split,license=next(v for v in data["licenses"] if v["id"]==im["license"])))
    if records:
        (cache/"manifest.json").write_text(json.dumps(records,indent=2))
    while len(panels)%4:
        panels.append(np.zeros_like(panels[0]))
    cv2.imwrite(str(cache/"review.jpg"),np.vstack([np.hstack(panels[i:i+4]) for i in range(0,len(panels),4)]))


if __name__ == "__main__":
    main()
