"""Browser integration against a real synthetic FastAPI/LightGBM service.

Run explicitly: python -m pytest -q tests/browser_workbench.py
"""
import json
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, sleep
from urllib.request import urlopen

import pytest
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def server():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    process = subprocess.Popen([sys.executable, "-m", "backend.main", "--demo", "--port", str(port)],
                               cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = monotonic() + 45
        while monotonic() < deadline:
            if process.poll() is not None:
                pytest.fail("Demo process exited")
            try:
                with urlopen(origin + "/health/live", timeout=1) as response:
                    if response.status == 200:
                        break
            except OSError:
                sleep(0.25)
        else:
            pytest.fail("Demo service failed to start")
        yield origin
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def test_workbench_real_replay_trace_and_request_lifecycle(server):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 960}, accept_downloads=True)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(server)
        standard = page.locator('[data-scenario="standard"]')
        expect(standard).to_be_enabled(timeout=60000)
        expect(page.locator("#timeline li")).to_have_count(0)
        standard.click()
        expect(page.locator("#status")).to_have_text("研判完成", timeout=60000)
        expect(page.locator("#timeline > li")).to_have_count(4)
        expect(page.locator("#evidence")).to_contain_text("LightGBM")
        expect(page.locator("#evidence")).to_contain_text("诊断与校准依据")
        expect(page.locator("#forecast-data")).to_be_visible()
        page.locator("#forecast-data summary").click()
        expect(page.locator("#forecast-table tbody tr")).to_have_count(48)
        trace = page.locator("#trace-id").input_value()
        assert trace
        with page.expect_download() as event:
            page.locator("#export-result").click()
        data = json.loads(Path(event.value.path()).read_text(encoding="utf-8"))
        assert data["trace_id"] == trace and data["route"] == "standard"
        assert len(data["prediction"]["values"]) == 48
        # Structured input reaches the real API and produces the requested route.
        page.locator(".task-parameters summary").click()
        page.locator("#query").fill("预测未来24小时 PM2.5")
        page.locator("#target-city").select_option("郑州")
        page.locator("#target-time").fill("2024-12-16T08:00")
        page.locator("#target-hours").select_option("24")
        page.locator("#target-fault").select_option("high_missing")
        page.locator("#query-form [type=submit]").click()
        expect(page.locator("#status")).to_have_text("研判完成", timeout=60000)
        expect(page.locator("#route")).to_have_text("高缺失鲁棒")
        expect(page.locator("#forecast-table tbody tr")).to_have_count(24)
        # Restore the first result, with the original version and forecast.
        page.locator("#trace-id").fill(trace)
        page.locator('#trace-form button[type="submit"]').click()
        expect(page.locator("#request-note")).to_contain_text("已恢复")
        expect(page.locator("#route")).to_have_text("常规")
        expect(page.locator("#forecast-table tbody tr")).to_have_count(48)
        # Simulate a network failure, then a delayed fetch that ignores abort.
        page.route("**/api/scenarios/high-missing", lambda route: route.fulfill(
            status=503, content_type="application/json", body='{"detail":"测试连接异常"}'))
        page.locator('[data-scenario="high-missing"]').click()
        expect(page.locator("#status")).to_have_text("上次结果")
        expect(page.locator("#request-note")).to_contain_text("测试连接异常")
        expect(page.locator("#result-identity")).to_contain_text(trace)
        page.unroute("**/api/scenarios/high-missing")
        page.evaluate("""() => {
          const original = window.fetch.bind(window);
          window.fetch = (path, options) => String(path).includes('/api/scenarios/high-missing')
            ? new Promise(resolve => { window.releaseDelayed = () => original(path, {...options, signal: undefined}).then(resolve); })
            : original(path, options);
        }""")
        page.locator('[data-scenario="high-missing"]').click()
        expect(page.locator("#cancel-run")).to_be_visible()
        page.locator("#cancel-run").click()
        expect(page.locator("#status")).to_have_text("上次结果")
        page.locator('[data-scenario="sensor-fault"]').click()
        expect(page.locator("#status")).to_have_text("研判完成", timeout=60000)
        expect(page.locator("#route")).to_have_text("故障清洗")
        with page.expect_response("**/api/scenarios/high-missing"):
            page.evaluate("window.releaseDelayed()")
        # Drain the obsolete promise; it must not replace the newer result.
        page.wait_for_timeout(250)
        expect(page.locator("#route")).to_have_text("故障清洗")
        page.locator('[data-scenario="out-of-scope"]').click()
        expect(page.locator("#status")).to_have_text("超出覆盖", timeout=60000)
        expect(page.locator("#timeline > li")).to_have_count(1)
        expect(page.locator("#forecast-data")).to_be_hidden()
        page.set_viewport_size({"width": 390, "height": 844})
        # ResizeObserver updates the chart asynchronously after a viewport change.
        page.wait_for_function("document.documentElement.scrollWidth <= window.innerWidth + 1", timeout=5000)
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
        standard.click()
        expect(page.locator("#status")).to_have_text("研判完成", timeout=60000)
        page.wait_for_function("document.documentElement.scrollWidth <= window.innerWidth + 1", timeout=5000)
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
        assert errors == []
        browser.close()
