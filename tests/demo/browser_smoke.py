"""Chromium smoke for the shared API/demo wire protocol."""

import argparse
from contextlib import nullcontext
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]


def fake_server(directory, port):
    import numpy as np
    from aiohttp import web
    from edgeinstant.server.app import add_demo
    from edgeinstant.server.realtime import DuplexEndpoint
    from edgeinstant.runtime.timing import CameraSettings
    from tests.runtime.support import timing

    class Channel:
        failed = False
        realtime_work = staticmethod(nullcontext)
        camera = CameraSettings(fps=2, max_pixels=147456, max_frames=33)
        tool_deadline = None

        def __init__(self, path):
            self.turn = 0
            self.session = self
            self.path = path
            self.sent_tail = False

        def audio(self, start, end):
            return {"type": "audio", "turn": self.turn, "rate": 24000, "sample_start": start,
                    "sample_end": end, "pcm": np.full(end - start, 0.03, dtype=np.float32)}

        def ready(self):
            return False

        def execute(self, action, payload):
            with self.path.open("a") as stream:
                stream.write(json.dumps(dict(action=action)) + "\n")
            if action == "message":
                text, image = payload
                assert text and image is not None
                return [{"type": "conversation.item.created", "item": {
                    "type": "message", "role": "user", "content": [{"type": "input_text", "text": text}],
                }}]
            if action == "respond":
                self.turn += 1
                self.sent_tail = False
                return [
                    {"type": "start", "turn": self.turn},
                    {"type": "text", "turn": self.turn, "text": "The image is red."},
                    self.audio(0, 3840),
                ]
            if action == "ack":
                if payload[1] >= 3120 and not self.sent_tail:
                    self.sent_tail = True
                    return [self.audio(3840, 5760)]
                if payload[1] == 5760:
                    return [{"type": "end", "turn": self.turn, "text": "The image is red.", "played_samples": 5760}]
            return []

        def close(self):
            return []

    app = web.Application()
    add_demo(app, DuplexEndpoint(lambda sid: Channel(directory / (sid + ".jsonl")), timing(), 24000))
    web.run_app(app, host="127.0.0.1", port=port, access_log=None)


def browser(url, screenshot=None, *, mic=True, check_schedule=False):
    from PIL import Image
    from playwright.sync_api import sync_playwright, expect

    raw = BytesIO()
    Image.new("RGB", (160, 112), "#ed1010").save(raw, format="PNG")
    errors, received, sent = [], [], []
    scheduling = None
    with sync_playwright() as playwright:
        chromium = playwright.chromium.launch(args=["--no-sandbox", "--use-fake-device-for-media-stream",
                                                     "--use-fake-ui-for-media-stream"])
        context = chromium.new_context(locale="zh-CN", permissions=["microphone", "camera"])
        page = context.new_page()
        if check_schedule:
            page.add_init_script("""(() => {
              window.playbackStarts = [];
              const start = AudioBufferSourceNode.prototype.start;
              AudioBufferSourceNode.prototype.start = function (at, ...rest) {
                window.playbackStarts.push({at, now: this.context.currentTime, duration: this.buffer.duration});
                return start.call(this, at, ...rest);
              };
            })();""")
        page.on("pageerror", lambda error: (errors.append(str(error)), print("PAGE ERROR", error, flush=True)))

        def websocket(ws):
            def packet(payload):
                if isinstance(payload, str):
                    received.append(json.loads(payload))
            ws.on("framereceived", packet)
            ws.on("framesent", lambda payload: isinstance(payload, bytes) and sent.append(payload))

        page.on("websocket", websocket)
        page.goto(url, wait_until="networkidle")
        page.locator("#connect").click()
        expect(page.locator("#status")).to_have_text("已连接 · 1 路", timeout=20000)
        page.locator("#camera").click()
        expect(page.locator("#snapshot")).to_be_visible(timeout=10000)
        for _ in range(100):
            if page.locator("#cameraView").evaluate("(video) => video.videoWidth"):
                break
            page.wait_for_timeout(50)
        else:
            raise RuntimeError("Camera never emitted a frame")
        page.locator("#snapshot").click()
        expect(page.locator("#preview")).to_be_visible()
        page.locator("#remove").click()
        # A real drop event sends a local file through the same attachment widget.
        transfer = page.evaluate_handle("""data => {
            const transfer = new DataTransfer();
            transfer.items.add(new File([Uint8Array.from(data)], "red.png", {type:"image/png"}));
            return transfer;
        }""", list(raw.getvalue()))
        page.locator("#conversation").dispatch_event("drop", {"dataTransfer": transfer})
        expect(page.locator("#preview")).to_be_visible()
        page.locator("#text").fill("What color is the image? Answer in one short sentence.")
        page.locator("#send").click()
        expect(page.locator(".assistant").last).to_contain_text("red", ignore_case=True, timeout=30000)
        expect(page.locator(".assistant small").last).to_contain_text("首音", timeout=30000)
        expect(page.locator("#stop")).to_be_disabled(timeout=30000)
        if check_schedule:
            scheduling = page.evaluate("window.playbackStarts")
            first, second = scheduling
            assert .020 <= first["at"] - first["now"] <= .036, first
            assert abs(second["at"] - max(first["at"] + first["duration"], second["now"])) < .008, second
        if mic:
            page.locator("#mic").click()
            expect(page.locator("#mic")).to_have_text("关闭麦克风", timeout=10000)
            page.wait_for_timeout(1100)
            page.locator("#mic").click()
            # Through speakers the page sends silence while a reply plays, then the microphone again.
            sent.clear()
            page.locator("#speaker").click()
            page.wait_for_timeout(500)
            page.locator("#text").fill("Once more.")
            page.locator("#conversation").dispatch_event("drop", {"dataTransfer": transfer})
            page.locator("#send").click()
            page.wait_for_timeout(3000)
            page.locator("#mic").click()
            # The fake device beeps every 160 ms; the reply and its half-second echo last longer than any gap in that.
            heard = "".join("1" if any(frame) else "0" for frame in sent)
            assert "0" * 8 in heard and heard.rindex("1") > heard.index("0" * 8), heard
        page.locator("#camera").click()
        if screenshot:
            page.screenshot(path=str(screenshot))
        page.locator("#connect").click()
        expect(page.locator("#status")).to_have_text("已断开")
        chromium.close()
    assert not errors, errors
    assert any(item.get("type") == "response.output_audio.delta" for item in received)
    assert any(item.get("type") == "response.done" and item["response"]["status"] == "completed"
               for item in received)
    return dict(status="PASS", types=sorted({item["type"] for item in received}),
                errors=errors, used_fake_browser_devices=mic, playback_schedule=scheduling)


def main(args):
    if args.url:
        result = browser(args.url, args.screenshot, check_schedule=args.verify_playback)
    else:
        with TemporaryDirectory(prefix="edgeinstant-browser-") as folder:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT),
                       PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
            port = args.cpu_port
            url = f"http://127.0.0.1:{port}"
            server = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--stub", folder, "--cpu-port", str(port)],
                                      env=env)
            try:
                until = time.monotonic()+90
                while True:
                    if server.poll() is not None:
                        raise RuntimeError(f"CPU stub exited with {server.returncode}")
                    try:
                        urlopen(url, timeout=2).close()
                        break
                    except OSError:
                        if time.monotonic() > until:
                            raise
                        time.sleep(.25)
                result = browser(url, args.screenshot, check_schedule=True)
                events = [json.loads(line) for event in Path(folder).glob("*.jsonl")
                          for line in event.read_text().splitlines()]
                assert [e["action"] for e in events if e["action"] in ("message", "respond")] == ["message", "respond"]
                assert any(item.get("action") == "feed" for item in events), events
                assert sum(item.get("action") == "camera" for item in events) >= 2, events
                assert any(item.get("action") == "ack" for item in events), events
                result["camera_frames"] = sum(item.get("action") == "camera" for item in events)
            finally:
                server.terminate()
                server.wait(timeout=20)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stub", type=Path)
    parser.add_argument("--cpu-port", type=int, default=18617)
    parser.add_argument("--url")
    parser.add_argument("--verify-playback", action="store_true", help="Check the two-packet stub playback schedule")
    parser.add_argument("--screenshot", type=Path)
    args = parser.parse_args()
    if args.stub:
        fake_server(args.stub, args.cpu_port)
    else:
        main(args)
