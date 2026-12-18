"""Kiểm thử giao diện bằng trình duyệt thật (Playwright). Bỏ qua nếu chưa cài playwright/chromium."""
import os

import pytest

pw = pytest.importorskip("playwright.sync_api")
SHOT = os.environ.get("UI_SHOTS")   # đặt thư mục để lưu ảnh chụp màn hình


@pytest.fixture()
def page(live_server):
    with pw.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception:
            pytest.skip("chưa cài chromium (playwright install chromium)")
        pg = b.new_page(viewport={"width": 1440, "height": 820})
        pg.goto(live_server)
        yield pg
        b.close()


def shot(pg, name):
    if SHOT:
        pg.screenshot(path=os.path.join(SHOT, name))


def test_model_menu(page):
    page.wait_for_selector("#model option", state="attached")
    menu = page.locator("#model")
    assert menu.input_value() == "vn5_v8n_e50.pt"
    expected = {
        "vn5_v8n_e50.pt": "YOLOv8n – Cân bằng (Mặc định)",
        "vn5_v8s_e50.pt": "YOLOv8s – Độ chính xác cao",
        "vn5_y11n_e50.pt": "YOLO11n – Tốc độ cao",
        "yolov8n.pt": "YOLOv8n – COCO gốc",
    }
    for filename, label in expected.items():
        assert menu.select_option(label=label) == [filename]


def test_upload_and_process(page, test_video):
    page.wait_for_function("document.querySelector('#model').options.length > 0")
    page.set_input_files("#fileInput", str(test_video))
    page.select_option("#imgsz", "320")
    page.click("#startBtn")
    page.wait_for_function("document.querySelector('#badge').textContent === 'Đang xử lý'", timeout=20000)
    shot(page, "1_dang_xu_ly.png")
    page.wait_for_function("document.querySelector('#badge').textContent === 'Hoàn tất'", timeout=60000)
    shot(page, "2_hoan_tat.png")
    assert page.is_visible("#dl")
    assert "Xe buýt" in page.inner_text("#rows")
    assert page.inner_text("#kFrame").endswith("30/30")
    assert page.get_attribute("#dlVideo", "href").startswith("/api/result/")
    assert page.is_enabled("#startBtn") and page.is_disabled("#stopBtn")


def test_stop_button(page, test_video):
    page.wait_for_function("document.querySelector('#model').options.length > 0")
    page.set_input_files("#fileInput", str(test_video))
    page.click("#startBtn")
    page.wait_for_function("document.querySelector('#badge').textContent === 'Đang xử lý'", timeout=20000)
    page.click("#stopBtn")
    page.wait_for_function("document.querySelector('#badge').textContent === 'Đã dừng'", timeout=10000)
    assert page.is_enabled("#startBtn")


def test_error_notifications(page):
    # 1) chưa chọn file
    page.wait_for_function("document.querySelector('#model').options.length > 0")
    page.click("#startBtn")
    page.wait_for_selector(".toast.warn")
    assert "chọn một file" in page.inner_text(".toast.warn")
    # 2) URL không hợp lệ
    page.click("[data-tab=url]")
    page.fill("#urlInput", "ftp://sai-giao-thuc")
    page.click("#startBtn")
    page.wait_for_selector(".toast.error")
    assert "URL phải bắt đầu" in page.inner_text(".toast.error")
    shot(page, "3_thong_bao_loi.png")
    # 3) URL không truy cập được
    page.fill("#urlInput", "http://127.0.0.1:9/khong_co.mp4")
    page.click("#startBtn")
    page.wait_for_function("document.querySelectorAll('.toast.error').length >= 2", timeout=30000)
    assert page.is_enabled("#startBtn")


def test_reject_wrong_file_type(page, bus_image):
    page.set_input_files("#fileInput", str(bus_image))
    page.wait_for_selector(".toast.error")
    assert "không được hỗ trợ" in page.inner_text(".toast.error")
