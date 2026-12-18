"""Evaluate manually selected targets on held-out clips, from the repository root."""
import argparse
import csv
from pathlib import Path

import cv2
from ultralytics import YOLO


# Zero-based frame numbers and visible vehicle boxes on a 640 x 360 reference view.
# Only these targets are scored. Other traffic in these frames is unannotated.
TARGETS = {
    "16905141_3840_2160_25fps.mp4": {
        80: [("motorcycle", 295, 186, 397, 253), ("motorcycle", 520, 186, 640, 275)],
        200: [("motorcycle", 365, 116, 433, 162)],
        326: [("bus", 0, 0, 331, 360), ("truck", 327, 82, 566, 196),
              ("motorcycle", 440, 167, 569, 254)],
        450: [("bus", 123, 154, 261, 205), ("truck", 340, 148, 472, 211),
              ("motorcycle", 248, 185, 309, 234)],
        560: [("bus", 0, 161, 68, 205), ("truck", 101, 158, 199, 202),
              ("motorcycle", 277, 216, 403, 290), ("motorcycle", 440, 222, 640, 345)],
    },
    "12494506_3840_2160_50fps.mp4": {
        25: [("bicycle", 60, 248, 137, 316), ("bicycle", 204, 253, 315, 347)],
        65: [("bicycle", 164, 258, 262, 343), ("bicycle", 360, 276, 522, 360)],
        109: [("bicycle", 328, 269, 482, 360), ("motorcycle", 109, 238, 174, 290),
              ("motorcycle", 185, 232, 242, 277), ("motorcycle", 259, 228, 314, 274)],
        150: [("motorcycle", 179, 238, 234, 285), ("motorcycle", 303, 248, 405, 319),
              ("motorcycle", 459, 246, 545, 300)],
        190: [("motorcycle", 298, 249, 384, 310), ("motorcycle", 407, 248, 502, 306)],
    },
}


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = w * h
    return intersection / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection)


def evaluate(weights, videos):
    model = YOLO(str(weights))
    classes = [k for k, v in model.names.items() if v in {"bus", "truck", "bicycle", "motorcycle", "car"}]
    for filename, frames in TARGETS.items():
        capture = cv2.VideoCapture(str(videos / filename))
        try:
            for frame_number, targets in frames.items():
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                ok, image = capture.read()
                if not ok:
                    raise ValueError(f"Cannot read {filename} frame {frame_number}")
                result = model.predict(image, conf=0.4, imgsz=960, classes=classes, verbose=False)[0]
                boxes = result.boxes
                coords = (boxes.xyxyn.cpu().numpy() * [640, 360, 640, 360]).tolist()
                pairs = sorted(((iou(target[1:], box), i, j) for i, target in enumerate(targets)
                                for j, box in enumerate(coords)), reverse=True)
                matches, used = {}, set()
                for overlap, i, j in pairs:
                    if overlap >= 0.5 and i not in matches and j not in used:
                        matches[i] = (j, overlap)
                        used.add(j)
                for i, (truth, *bounds) in enumerate(targets):
                    label, conf, overlap = "miss", "", ""
                    if i in matches:
                        j, overlap = matches[i]
                        label = model.names[int(boxes.cls[j])]
                        conf = round(float(boxes.conf[j]), 4)
                        overlap = round(overlap, 4)
                    yield [weights.stem, filename, frame_number, *bounds, truth, label, conf, overlap]
        finally:
            capture.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("weights", type=Path, nargs="+")
    args = parser.parse_args()
    rows = [row for weights in args.weights for row in evaluate(weights, args.videos)]
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow("model video frame x1 y1 x2 y2 expected predicted confidence iou".split())
        writer.writerows(rows)
