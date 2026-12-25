"""Exercise the Pages demos in Chromium and compare their predictions with ORT."""
import argparse
import hashlib
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from playwright.sync_api import expect, sync_playwright

from model_zoo import MODELS
from oracle import reference

ROOT = Path(__file__).resolve().parents[1] / "docs"
MODEL = ROOT / "demo" / "mnist-12.onnx"
PAGES = "https://spinualexandru.github.io/onnxrt-blood/"


def local(route):
    # Exercise relative URLs under a repository subpath without a web server.
    relative = urlparse(route.request.url).path.removeprefix("/onnxrt-blood/")
    file = (ROOT / relative).resolve()
    if file.is_dir():
        file = (file / "index.html").resolve()
    if not file.is_relative_to(ROOT) or not file.is_file():
        route.fulfill(status=404, body="Missing asset")
    else:
        route.fulfill(path=file)


def check_scores(page, digit):
    expect(page.locator("#digit")).to_have_text(str(digit))
    expect(page.locator(".winner span:first-child")).to_have_text(str(digit))
    # Observe the real worker messages without replacing any computation.
    result = page.evaluate("window.prediction")
    pixels = np.array(result["input"], dtype=np.float32).reshape(1, 1, 28, 28)
    assert 0 <= pixels.min() < pixels.max() <= 1.00001
    logits, = reference(MODEL, [pixels])
    scores = np.exp(logits[0] - logits.max())
    scores /= scores.sum()
    assert int(np.argmax(scores)) == result["digit"] == digit
    np.testing.assert_allclose(result["scores"], scores, atol=1e-5, rtol=1e-4)
    assert result["ms"] >= 0


def observe(page):
    page.add_init_script("""
        const Worker = window.Worker;
        window.Worker = class extends Worker {
          constructor(...args) {
            super(...args);
            this.addEventListener("message", ({data}) => {
              if (data.mask) {
                window.framesReceived = (window.framesReceived || 0) + 1;
                window.portrait = { input: this.input, mask: Array.from(data.mask), ms: data.ms };
              }
              if (data.scores) window.prediction = {
                digit: data.digit, ms: data.ms,
                input: this.input, scores: Array.from(data.scores)
              };
            });
          }
          postMessage(data, ...args) {
            this.input = Array.from(data.pixels);
            super.postMessage(data, ...args);
          }
        };
    """)


def verify(browser, live):
    ctx = browser.new_context(viewport={"width": 1366, "height": 768})
    if not live:
        ctx.route("**/*", local)
    errors, requests = [], []
    ctx.on("request", lambda r: requests.append((r.method, r.url)))
    page = ctx.new_page()
    page.on("pageerror", lambda e: errors.append(str(e)))
    observe(page)
    page.goto(PAGES)
    check_scores(page, 6)
    assert page.locator("a[href='./portrait/']").count() == 1
    assert not any(url.endswith("/selfie.onnx") for _, url in requests)
    page.evaluate("document.fonts.ready")
    assert page.evaluate("document.querySelector('.art img').naturalWidth > 0")
    assert all(method == "GET" and url.startswith(PAGES) for method, url in requests), requests
    count = len(requests)
    for digit in range(10):
        page.get_by_role("button", name=f"Try {digit}").click()
        check_scores(page, digit)
    print("All ten drawings and their probability vectors match ONNX Runtime")
    page.locator("#pixels").click()
    expect(page.locator(".resolution")).to_be_visible()
    pad = page.locator("#pad").bounding_box()
    x, y = pad["x"] + pad["width"] / 2, pad["y"]
    page.mouse.move(x, y + pad["height"] * 0.18)
    page.mouse.down()
    page.mouse.move(x, y + pad["height"] * 0.82, steps=12)
    page.mouse.up()
    expect(page.locator("#draw")).to_have_attribute("aria-pressed", "true")
    check_scores(page, 1)
    page.locator("#undo-stroke").click()
    expect(page.locator("#digit")).to_have_text("–")
    page.keyboard.press("2")
    check_scores(page, 2)
    page.locator("#clear").click()
    expect(page.locator(".guide")).to_be_visible()
    expect(page.locator(".winner")).to_have_count(0)
    page.locator("#about").click()
    expect(page.locator("dialog")).to_be_visible()
    assert page.locator('dialog a[href="./watch/"]').count() == 1
    page.keyboard.press("Escape")
    expect(page.locator("dialog")).to_be_hidden()
    assert len(requests) == count, requests[count:]
    assert not errors, errors
    link = page.locator("figcaption a")
    assert link.get_attribute("download") is not None
    if live:
        # Chromium downloads bypass the local request interceptor.
        with page.expect_download() as downloading:
            link.click()
        payload = downloading.value.path().read_bytes()
    else:
        payload = bytes(link.evaluate("async a => Array.from(new Uint8Array(await (await fetch(a.href)).arrayBuffer()))"))
    assert payload == MODEL.read_bytes()
    print("Freehand input, undo, keyboard, clear, dialog and model link passed")
    ctx.close()

    mobile = browser.new_context(viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True)
    if not live:
        mobile.route("**/*", local)
    page = mobile.new_page()
    observe(page)
    page.goto(PAGES)
    check_scores(page, 6)
    touch = mobile.new_cdp_session(page)
    pad = page.locator("#pad").bounding_box()
    for i in range(11):
        point = {"x": pad["x"] + pad["width"] / 2, "y": pad["y"] + pad["height"] * (.2 + .06 * i)}
        touch.send("Input.dispatchTouchEvent", {"type": "touchMove" if i else "touchStart", "touchPoints": [point]})
    touch.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    check_scores(page, 1)
    page.locator("#clear").tap()
    expect(page.locator("#digit")).to_have_text("–")
    for width in [320, 390, 768, 1024, 1440]:
        page.set_viewport_size({"width": width, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
    print("Touch input and responsive layout passed")
    mobile.close()


def portrait(browser, live):
    ctx = browser.new_context(viewport={"width": 1366, "height": 768}, has_touch=True)
    if not live:
        ctx.route("**/*", local)
    errors, requests = [], []
    ctx.on("request", lambda r: requests.append((r.method, r.url)))
    page = ctx.new_page()
    page.on("pageerror", lambda e: errors.append(str(e)))
    observe(page)
    # Test the camera lifecycle without requesting access to a real camera.
    page.add_init_script("""
        navigator.mediaDevices.getUserMedia = async options => {
          if (options.audio || window.deny) throw new DOMException("Denied", "NotAllowedError");
          const canvas = document.createElement('canvas');
          canvas.width = canvas.height = 512;
          const paint = () => canvas.getContext("2d").drawImage(document.querySelector("#sample img"), 0, 0, 512, 512);
          paint();
          window.media = canvas.captureStream(10);
          const timer = setInterval(() => media.active ? paint() : clearInterval(timer), 100);
          return media;
        };
    """)
    page.goto(PAGES + "portrait/")
    expect(page.locator("#save")).to_be_enabled(timeout=15000)
    assert page.locator('dialog a[href="../watch/"]').count() == 1
    expect(page.locator("#problem")).to_be_hidden()
    assert all(method == "GET" and url.startswith(PAGES) for method, url in requests)
    assert not any(url.endswith("mnist-12.onnx") for _, url in requests)
    assert sum(url.endswith("/selfie.onnx") for _, url in requests) == 1
    count = len(requests)
    result = page.evaluate("window.portrait")
    rgb = np.array(result["input"], np.float32).reshape(1, 3, 256, 256)
    mask = np.array(result["mask"], np.float32)
    assert result["ms"] >= 0 and mask.min() >= 0 and mask.max() <= 1
    assert 0.3 < (mask > .5).mean() < 0.85
    expected, = reference(ROOT / "demo/selfie.onnx", [rgb])
    np.testing.assert_allclose(mask, expected.flatten(), atol=1e-4, rtol=1e-4)
    print("All 65,536 browser mask values match ONNX Runtime")

    def save(name, side):
        with page.expect_download() as downloading:
            page.locator("#save").click()
        item = downloading.value
        assert item.suggested_filename == "blood-" + name + ".png"
        data = item.path().read_bytes()
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        assert int.from_bytes(data[16:20], "big") == int.from_bytes(data[20:24], "big") == side
        return data

    # Comparison must never crop the export or change the processed pixels.
    initial = save("print", 1024)
    page.locator("#reveal").press("Home")
    expect(page.locator("#divider")).to_be_hidden()
    assert save("print", 1024) == initial
    page.locator("#compare").click()
    expect(page.locator("#divider")).to_be_visible()
    page.locator("[data-view=mask]").click()
    save("mask", 256)
    page.locator("[data-view=cutout]").click()
    save("cutout", 1024)
    assert page.evaluate("""() => {
        const c = document.querySelector("#output").getContext('2d');
        return c.getImageData(10,10,1,1).data[3] === 0 && c.getImageData(512,512,1,1).data[3] === 255;
    }""")
    page.locator("[data-print=etching]").click()
    page.locator("[data-ink=lagoon]").click()
    page.locator("#exposure").press("ArrowRight")
    expect(page.locator("#value")).to_have_text("+1")
    etched = save("print", 1024)
    page.locator("[data-print=stencil]").click()
    assert len({initial, etched, save("print", 1024)}) == 3
    page.locator("#reset").click()
    assert save("print", 1024) == initial
    assert page.evaluate("framesReceived") == 1

    page.locator("#file").set_input_files({"name": "bad.png", "mimeType": "image/png", "buffer": b"invalid"})
    expect(page.locator("#problem")).to_be_visible()
    page.locator("#file").set_input_files({"name": "local.png", "mimeType": "image/png", "buffer": initial})
    page.wait_for_function("framesReceived >= 2")
    page.locator("#sample").click()
    page.wait_for_function("framesReceived >= 3")
    page.locator("#capture").click()
    page.wait_for_function("framesReceived >= 5")
    expect(page.locator("#capture")).to_contain_text("freeze")
    page.locator("#capture").click()
    assert page.evaluate("!media.active")
    page.evaluate("window.deny = true")
    page.locator("#capture").click()
    expect(page.locator("#problem")).to_contain_text("Camera unavailable")
    expect(page.locator("#save")).to_be_enabled()
    for width in [320, 390, 768, 834, 1024, 1440]:
        page.set_viewport_size({"width": width, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
    page.set_viewport_size({"width": 390, "height": 844})
    page.locator("[data-view=mask]").tap()
    expect(page.locator("#save")).to_contain_text("save mask")
    # Chromium can report object URLs for the two local photo reads as
    # requests on Pages. They never touch the network.
    for method, url in requests[count:]:
        assert method == "GET" and urlparse(url).scheme == "blob", (method, url)
    assert not errors, errors
    ctx.close()
    print("Comparison, three styles, PNG exports, local files, camera, privacy and responsive layout passed")


def showcase(browser, live):
    context = browser.new_context()
    if not live:
        context.route("**/*", local)
    page = context.new_page()
    requests = []
    page.on("request", lambda r: requests.append(urlparse(r.url).path))
    page.goto(PAGES + "watch/")
    page.evaluate("document.fonts.ready")
    source = page.locator("video source").evaluate("s => s.src")
    assert source == page.locator("a[download]").evaluate("a => a.href")
    assert source == PAGES + "demo/showcase.mp4"
    assert (ROOT / "demo/showcase.mp4").is_file()
    assert page.locator("nav a").evaluate_all("aa => aa.map(a => a.href)") == [PAGES, PAGES + "portrait/"]
    page.locator("summary").click()
    expect(page.locator("#description")).to_be_visible()
    for width in [320, 390, 844, 1440]:
        page.set_viewport_size({"width": width, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
    assert any(p.endswith("/poster.jpg") for p in requests)
    assert not any(p.endswith((".onnx", ".wasm", ".mp4")) for p in requests)
    context.close()
    print("Watch page, on-demand loading and demo links passed")


def portrait_retry(browser):
    context = browser.new_context()
    context.route("**/*", local)
    context.route("**/selfie.onnx", lambda r: r.fulfill(status=503, body="offline"), times=1)
    page = context.new_page()
    page.goto(PAGES + "portrait/")
    expect(page.locator("#retry")).to_be_visible()
    page.locator("#retry").click()
    expect(page.locator("#save")).to_be_enabled(timeout=15000)
    expect(page.locator("#problem")).to_be_hidden()
    print("Portrait model retry passed")
    context.close()


def retry(browser):
    context = browser.new_context()
    context.route("**/*", local)
    context.route("**/mnist-12.onnx", lambda r: r.fulfill(status=503, body="offline"), times=1)
    page = context.new_page()
    page.goto(PAGES)
    expect(page.locator("#failure")).to_be_visible()
    page.locator("#retry").click()
    expect(page.locator("#digit")).to_have_text("6")
    expect(page.locator("#failure")).to_be_hidden()
    print("Recovery from a failed model download passed")
    context.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="check the public GitHub Pages deployment")
    args = parser.parse_args()
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == MODELS["mnist/model/mnist-12.onnx"]
    with sync_playwright() as playwright:
        chromium = playwright.chromium.launch()
        verify(chromium, args.live)
        portrait(chromium, args.live)
        showcase(chromium, args.live)
        if not args.live:
            retry(chromium)
            portrait_retry(chromium)
        chromium.close()
