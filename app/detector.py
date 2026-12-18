"""Lớp bọc mô hình YOLO: phát hiện + theo dõi (tracking) phương tiện giao thông."""
from __future__ import annotations

import time
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

# Tên lớp -> (nhãn tiếng Việt, nhãn không dấu, màu BGR)
VEHICLE_META = {
    "bicycle": ("Xe đạp", "Bicycle", (0, 200, 255)),
    "car": ("Ô tô", "Car", (80, 200, 60)),
    "motorcycle": ("Xe máy", "Motorbike", (255, 140, 40)),
    "bus": ("Xe buýt", "Bus", (60, 60, 255)),
    "truck": ("Xe tải", "Truck", (200, 60, 200)),
}
CLASS_ALIASES = {
    "bicycle": "bicycle", "bike": "bicycle", "cycle": "bicycle", "xe dap": "bicycle",
    "car": "car", "automobile": "car", "auto": "car", "o to": "car",
    "motorcycle": "motorcycle", "motorbike": "motorcycle", "motor bike": "motorcycle", "xe may": "motorcycle",
    "bus": "bus", "xe buyt": "bus",
    "truck": "truck", "lorry": "truck", "xe tai": "truck",
}
# Giữ tên cũ cho phần còn lại của ứng dụng (thứ tự: theo id COCO)
VEHICLE_CLASSES = {1: VEHICLE_META["bicycle"], 2: VEHICLE_META["car"], 3: VEHICLE_META["motorcycle"],
                   5: VEHICLE_META["bus"], 7: VEHICLE_META["truck"]}


def _normalise_class_name(name: object) -> str:
    """Chuẩn hóa tên lớp từ COCO, Roboflow hoặc nhãn tiếng Việt."""
    source = str(name).replace("đ", "d").replace("Đ", "D")
    ascii_name = unicodedata.normalize("NFD", source).encode("ascii", "ignore").decode()
    return " ".join(ascii_name.lower().replace("_", " ").replace("-", " ").split())


def class_map_from_names(names: dict | list) -> dict[int, str]:
    """Lập ánh xạ ``class id -> khóa phương tiện`` từ metadata của trọng số.

    YOLO COCO dùng các id 1/2/3/5/7, trong khi mô hình fine-tune năm lớp
    thường dùng 0..4. Vì vậy chỉ tên lớp mới là nguồn đáng tin cậy.
    """
    items = names.items() if isinstance(names, dict) else enumerate(names)
    return {
        int(class_id): key
        for class_id, name in items
        if (key := CLASS_ALIASES.get(_normalise_class_name(name))) is not None
    }


RETIRED_MODELS = {"vn5_label_review.pt", "vn5_minibus_v8n.pt", "vn5_ua_detrac39.pt"}


def available_models() -> list[str]:
    """Ưu tiên YOLOv8n đã học 50 epoch, bỏ qua bản thử nghiệm còn ở máy cũ."""
    local = sorted(
        (p.name for p in MODEL_DIR.glob("*.pt") if p.is_file() and p.name not in RETIRED_MODELS),
        key=lambda name: (name != "vn5_v8n_e50.pt", name),
    )
    return local or ["yolov8n.pt"]


def load_model(name: str) -> YOLO:
    path = MODEL_DIR / name
    if not path.exists():
        path = name  # Ultralytics tự tải nếu là tên chuẩn (cần Internet)
    return YOLO(str(path))


@dataclass
class Stats:
    """Số liệu và sự kiện của một phiên xử lý, được front-end hỏi định kỳ."""
    status: str = "idle"            # idle | running | reconnecting | finished | error | stopped
    error: str | None = None
    frame: int = 0
    total_frames: int = 0
    fps: float = 0.0
    inference_ms: float = 0.0
    current: dict = field(default_factory=dict)   # số xe trong khung hình hiện tại theo loại
    unique: dict = field(default_factory=dict)    # tổng số xe duy nhất (theo track id) theo loại
    avg_conf: float = 0.0
    result_ready: bool = False
    events: list = field(default_factory=list)    # [{"n":1,"level":"warn|error|info","msg":"..."}]
    _seen: dict = field(default_factory=dict, repr=False)
    log: list = field(default_factory=list, repr=False)   # mỗi dòng: thống kê của 1 khung hình

    @property
    def running(self) -> bool:
        return self.status in ("running", "reconnecting")

    def add_event(self, level: str, msg: str):
        self.events.append({"n": len(self.events) + 1, "level": level, "msg": msg})

    def to_dict(self) -> dict:
        return {
            "status": self.status, "running": self.running, "finished": not self.running and self.status != "idle",
            "error": self.error, "frame": self.frame, "total_frames": self.total_frames,
            "fps": round(self.fps, 1), "inference_ms": round(self.inference_ms, 1),
            "current": self.current, "unique": self.unique, "avg_conf": round(self.avg_conf, 3),
            "result_ready": self.result_ready, "events": self.events[-20:],
        }


class VehicleDetector:
    """Mỗi phiên dùng một đối tượng riêng để bộ theo dõi (ByteTrack) không bị lẫn."""

    def __init__(self, model_name: str = "yolov8n.pt", conf: float = 0.4, imgsz: int = 640):
        self.model = load_model(model_name)
        self.conf = conf
        self.imgsz = imgsz
        # Xác định các id lớp xe theo TÊN lớp của mô hình (đúng cho cả mô hình COCO lẫn mô hình 5 lớp đã fine-tune)
        self.class_map = class_map_from_names(self.model.names)
        if not self.class_map:
            raise ValueError("Mô hình không có lớp phương tiện nào (bicycle/car/motorcycle/bus/truck)")

    def detect(self, frame: np.ndarray, track: bool = True):
        """Trả về danh sách phát hiện [{cls, key, label, conf, box:[x1,y1,x2,y2], id}] và thời gian suy luận (ms)."""
        t0 = time.perf_counter()
        kw = dict(conf=self.conf, imgsz=self.imgsz, classes=list(self.class_map), verbose=False)
        if track:
            res = self.model.track(frame, persist=True, tracker="bytetrack.yaml", **kw)[0]
        else:
            res = self.model.predict(frame, **kw)[0]
        ms = (time.perf_counter() - t0) * 1000

        dets = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else [None] * len(clss)
            for b, c, k, i in zip(xyxy, confs, clss, ids):
                key = self.class_map[int(k)]
                dets.append({"cls": int(k), "key": key, "label": VEHICLE_META[key][0], "conf": float(c),
                             "box": [float(v) for v in b], "id": None if i is None else int(i)})
        return dets, ms


def find_content_box(frame: np.ndarray, thr: float = 8.0, min_gain: float = 0.08):
    """Tìm vùng ảnh thật khi video có dải đen hai bên/trên dưới (video quay dọc, letterbox).
    Trả về (x0, y0, x1, y1) nếu cắt được ít nhất `min_gain` diện tích, ngược lại None."""
    cols = np.where(frame.mean(axis=(0, 2)) > thr)[0]
    rows = np.where(frame.mean(axis=(1, 2)) > thr)[0]
    if len(cols) == 0 or len(rows) == 0:
        return None
    x0, x1, y0, y1 = int(cols[0]), int(cols[-1]) + 1, int(rows[0]), int(rows[-1]) + 1
    H, W = frame.shape[:2]
    if (x1 - x0) * (y1 - y0) < 0.2 * W * H or 1 - (x1 - x0) * (y1 - y0) / (W * H) < min_gain:
        return None
    return x0, y0, x1, y1


# ---------- Vẽ kết quả lên khung hình (nhãn tiếng Việt có dấu bằng Pillow) ----------
@lru_cache(maxsize=8)
def _font(size: int):
    from PIL import ImageFont
    import matplotlib
    candidates = [Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf",
                  Path("C:/Windows/Fonts/arial.ttf"), Path("/System/Library/Fonts/Supplemental/Arial.ttf")]
    for p in candidates:
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return None


@lru_cache(maxsize=1024)
def _label_patch(text: str, color: tuple, size: int):
    """Ảnh nhỏ (BGR) chứa nhãn chữ trên nền màu; None nếu không có phông chữ."""
    from PIL import Image, ImageDraw
    f = _font(size)
    if f is None:
        return None
    l, t, r, b = f.getbbox(text)
    w, h = r - l + 8, b - t + 8
    im = Image.new("RGB", (w, h), (color[2], color[1], color[0]))
    ImageDraw.Draw(im).text((4 - l, 4 - t), text, font=f, fill=(255, 255, 255))
    return np.ascontiguousarray(np.asarray(im)[:, :, ::-1])


def draw(frame: np.ndarray, dets: list[dict]) -> np.ndarray:
    """Vẽ bounding box + nhãn loại xe + độ tin cậy lên khung hình."""
    H, W = frame.shape[:2]
    size = round(1.2 * max(10, min(24, W // 50)))
    th = max(2, W // 400)
    for d in dets:
        x1, y1, x2, y2 = map(int, d["box"])
        vi, ascii_, color = VEHICLE_META[d["key"]]
        id_ = f"#{d['id']} " if d["id"] is not None else ""
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, th)
        patch = _label_patch(f"{id_}{vi} {d['conf']*100:.0f}%", color, size)
        if patch is not None:
            ph, pw = patch.shape[:2]
            y0 = max(y1 - ph, 0); x0 = min(max(x1, 0), max(W - pw, 0))
            frame[y0:y0 + ph, x0:x0 + pw] = patch[:min(ph, H - y0), :min(pw, W - x0)]
        else:  # không có phông: dùng nhãn không dấu của OpenCV
            tag = f"{id_}{ascii_} {d['conf']*100:.0f}%"
            (tw, tth), bl = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            yt = max(y1 - tth - bl - 4, 0)
            cv2.rectangle(frame, (x1, yt), (x1 + tw + 6, yt + tth + bl + 4), color, -1)
            cv2.putText(frame, tag, (x1 + 3, yt + tth + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def update_stats(stats: Stats, dets: list[dict], ms: float):
    stats.current = {}
    for d in dets:
        stats.current[d["label"]] = stats.current.get(d["label"], 0) + 1
        if d["id"] is not None:
            stats._seen.setdefault(d["label"], set()).add(d["id"])
    stats.unique = {k: len(v) for k, v in stats._seen.items()}
    stats.avg_conf = float(np.mean([d["conf"] for d in dets])) if dets else 0.0
    stats.inference_ms = ms
