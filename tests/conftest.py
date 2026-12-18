from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app

ASSETS = Path(__file__).parent / "assets"


@pytest.fixture(scope="session")
def client():
    return TestClient(app)


@pytest.fixture(scope="session")
def bus_image():
    return ASSETS / "bus.jpg"


@pytest.fixture(scope="session")
def test_video(tmp_path_factory, bus_image):
    """Video 30 khung: ảnh xe buýt trượt ngang (không cần Internet)."""
    img = cv2.imread(str(bus_image))
    h, w = img.shape[:2]
    p = tmp_path_factory.mktemp("vid") / "bus.mp4"
    wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 480))
    for i in range(30):
        M = np.float32([[1, 0, -i * 2], [0, 1, 0]])
        wr.write(cv2.resize(cv2.warpAffine(img, M, (w, h)), (640, 480)))
    wr.release()
    return p


@pytest.fixture(scope="session")
def live_server():
    """Chạy uvicorn thật ở cổng ngẫu nhiên trong một luồng riêng."""
    import socket, threading, time
    import uvicorn
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0)); port = sk.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True); th.start()
    for _ in range(100):
        if server.started: break
        time.sleep(0.1)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True; th.join(timeout=5)
