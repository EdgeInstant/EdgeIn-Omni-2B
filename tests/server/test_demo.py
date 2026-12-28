"""CPU checks for the published browser app and wire protocol."""

import base64
from contextlib import nullcontext
from io import BytesIO
import json
from threading import Event
from types import SimpleNamespace
from unittest import TestCase, IsolatedAsyncioTestCase
from unittest.mock import patch

from aiohttp import WSMessage, WSMsgType, WSServerHandshakeError
from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image

from edgeinstant.server.app import configure_cuda, create_app, main
from edgeinstant.server.inputs import IMAGE_TYPES, RequestError, data_url, image
from edgeinstant.server.realtime import Channel, Protocol, decode_command
from edgeinstant.runtime.timing import CameraSettings
from tests.runtime.support import timing


class ServerStartup(TestCase):
    def test_server_preserves_existing_allocator(self):
        for reserved, env in (
            (1, {}),
            (0, {"PYTORCH_ALLOC_CONF": "backend:cudaMallocAsync"}),
            (0, {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False"}),
        ):
            with (
                self.subTest(reserved=reserved, env=env),
                patch.dict("os.environ", env, clear=True),
                patch("torch.cuda.device_count", return_value=2),
                patch("torch.cuda.memory_reserved", side_effect=[0, reserved]),
                patch("edgeinstant.runtime.cuda_execution.allocator_settings") as settings,
            ):
                configure_cuda()
                settings.assert_not_called()

    def test_device_selection_and_cuda_policy(self):
        for available, options, device in ((True, [], "cuda:0"), (False, [], "cpu"), (True, ["--device", "cpu"], "cpu")):
            with (
                self.subTest(available=available, options=options),
                patch.dict("os.environ", {}, clear=True),
                patch("torch.set_num_threads"), patch("torch.set_num_interop_threads"),
                patch("torch.cuda.is_available", return_value=available),
                patch("torch.cuda.device_count", return_value=1),
                patch("torch.cuda.memory_reserved", return_value=0),
                patch("torch.backends.cuda.enable_cudnn_sdp") as attention,
                patch("edgeinstant.runtime.cuda_execution.allocator_settings") as settings,
                patch("edgeinstant.server.app.load", side_effect=StopIteration) as load,
                patch("edgeinstant.server.app.create_app", side_effect=lambda **kw: kw["loader"]()),
                patch("sys.stderr") as stderr,
            ):
                with self.assertRaises(StopIteration):
                    main(["--bundle", ".", *options])
                self.assertEqual(load.call_args.args[1], device)
                attention.assert_not_called()
                if device == "cuda:0":
                    settings.return_value.assert_called_once_with("expandable_segments:True")
                else:
                    settings.assert_not_called()
                    if not available:
                        self.assertIn("WARNING: CUDA unavailable", str(stderr.write.call_args_list))

    def test_host_defaults_to_loopback(self):
        for options, host in (([], "127.0.0.1"), (["--host", "0.0.0.0"], "0.0.0.0")):
            with (
                self.subTest(options=options),
                patch("torch.set_num_threads"), patch("torch.set_num_interop_threads"),
                patch("edgeinstant.server.app.create_app") as create,
                patch("edgeinstant.server.app.web.run_app") as run,
            ):
                main(["--bundle", ".", "--device", "cpu", *options])
                self.assertIs(run.call_args.args[0], create.return_value)
                self.assertEqual(run.call_args.kwargs["host"], host)
                self.assertIsNone(run.call_args.kwargs["print"])  # The CLI prints its own start and Ready lines.

    def test_cli_prints_loading_steps_and_a_ready_line(self):
        def fake_load(path, device, progress, sessions):
            self.assertEqual(sessions, 1)
            progress("Loading the model on cpu")
            return "runtime"

        with (
            patch("torch.set_num_threads"), patch("torch.set_num_interop_threads"),
            patch("edgeinstant.server.app.load", side_effect=fake_load),
            patch("edgeinstant.server.app.optimize_gc"),
            patch("edgeinstant.server.app.create_app", side_effect=lambda **kw: kw["loader"]()),
            patch("edgeinstant.server.app.web.run_app"),
            patch("sys.stderr") as stderr,
        ):
            main(["--bundle", "pkg", "--device", "cpu", "--host", "0.0.0.0", "--port", "9000"])
        lines = "".join(call.args[0] for call in stderr.write.call_args_list)
        self.assertIn("Loading the model on cpu", lines)
        self.assertIn("Ready: http://localhost:9000", lines)


def protocol(frame_samples=4):
    return Protocol("sess_test", frame_samples=frame_samples, input_rate=16000, output_rate=24000, details={})


def command(message, playing, frame_samples, proto=None):
    (decoded,), _ = (proto or protocol(frame_samples)).decode(message, playing)
    return decoded


def text(payload):
    return WSMessage(WSMsgType.TEXT, json.dumps(payload), "")


class Commands(TestCase):
    def test_microphone_frame(self):
        self.assertEqual(command(WSMessage(WSMsgType.BINARY, b"\0" * 4, ""), True, 2),
                         ("feed", (b"\0" * 4, True)))
        with self.assertRaises(RequestError):
            command(WSMessage(WSMsgType.BINARY, b"\0", ""), False, 2)

    def test_appended_audio_is_cut_into_frames_and_resampled_from_24_khz(self):
        proto = protocol(frame_samples=4)
        ramp = (np.arange(18, dtype="<i2") * 100).tobytes()
        append = {"type": "input_audio_buffer.append", "audio": base64.b64encode(ramp).decode()}
        commands, _ = proto.decode(text(append), False)
        self.assertEqual([len(data[0]) for _, data in commands], [8, 8, 8])  # 18 samples at 24 kHz -> 12 at 16 kHz
        update = {"type": "session.update", "session": {"audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}}}}
        proto.decode(text(update), False)
        commands, _ = proto.decode(text(append), False)
        self.assertEqual(commands[0], ("feed", (ramp[:8], False)))
        self.assertEqual(len(commands), 4)  # 18 samples -> four frames of four, two left in the buffer
        with self.assertRaises(RequestError):
            proto.decode(text({"type": "input_audio_buffer.append", "audio": "not base64!"}), False)

    def test_commit_is_ignored_and_noted_once(self):
        # Clients written for client-side turn detection send it before response.create; it must not be an error.
        proto = protocol()
        commit = text({"type": "input_audio_buffer.commit"})
        commands, notices = proto.decode(commit, False)
        self.assertEqual(commands, [])
        self.assertEqual([(n["type"], n["client_event"]) for n in notices],
                         [("edgeinstant.client_event.ignored", "input_audio_buffer.commit")])
        self.assertEqual(proto.decode(commit, False), ([], []))

    def test_message_validation(self):
        message = {"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": " hello "}]}}
        for payload, expected in (
            ({"type": "edgeinstant.camera.stop"}, ("camera_stop", None)),
            ({"type": "response.cancel"}, ("cancel", None)),
            ({"type": "response.create"}, ("respond", None)),
            # Deprecated 2.0.0 report: the same correction as conversation.item.truncate.
            ({"type": "edgeinstant.playback.stopped", "turn": 2, "sample_end": 64}, ("truncate", (2, 64))),
            (message, ("message", ("hello", None))),
        ):
            with self.subTest(payload=payload):
                self.assertEqual(command(text(payload), False, 4), expected)
        for old in ({"type": "edgeinstant.playback.state", "playing": True},
                    {"type": "edgeinstant.playback.ack", "turn": 2, "sample_end": 64}):
            with self.subTest(old=old):  # Deprecated 2.0.0 reports are accepted and change nothing.
                self.assertEqual(protocol(4).decode(text(old), False), ([], []))
        for payload in ("{", "[]", '{"type":"input.text","text":"old"}',
                        '{"type":"conversation.item.create","item":{"type":"message","role":"assistant","content":[]}}'):
            with self.subTest(payload=payload), self.assertRaises(RequestError):
                command(WSMessage(WSMsgType.TEXT, payload, ""), False, 4)

    def test_truncate_names_the_assistant_item(self):
        proto = protocol()
        created, added = proto.encode([{"type": "start", "turn": 3}])
        truncate = {"type": "conversation.item.truncate", "item_id": added["item"]["id"], "content_index": 0,
                    "audio_end_ms": 500}
        self.assertEqual(command(text(truncate), False, 4, proto), ("truncate", (3, 12000)))
        # A response that already finished has nothing to cut; Realtime clients may still send it.
        self.assertEqual(proto.decode(text(dict(truncate, item_id="item_gone")), False), ([], []))

    def test_a_calling_response_can_be_truncated_until_its_turn_ends(self):
        # The calling response closes when its generation does, while its preamble may still be playing.
        proto = protocol()
        _, added = proto.encode([{"type": "start", "turn": 3}])
        truncate = {"type": "conversation.item.truncate", "item_id": added["item"]["id"], "content_index": 0,
                    "audio_end_ms": 500}
        list(proto.encode([{"type": "tool_calls_generated", "turn": 3}]))
        self.assertEqual(command(text(truncate), False, 4, proto), ("truncate", (3, 12000)))
        list(proto.encode([{"type": "end", "turn": 3, "text": "", "played_samples": 0}]))
        self.assertEqual(proto.decode(text(truncate), False), ([], []))

    def test_errors_are_nested_and_every_event_has_an_id(self):
        proto = protocol()
        error, = proto.encode([{"type": "error", "code": "invalid_input", "message": "Bad"}])
        self.assertEqual(error["error"], {"type": "invalid_request_error", "code": "invalid_input", "message": "Bad"})
        # A response.create during an active reply is reported as the Realtime API reports it.
        created, _ = proto.encode([{"type": "start", "turn": 1}])
        busy, = proto.encode([{"type": "error", "code": "turn_busy", "message": "Busy"}])
        self.assertEqual(busy["error"]["code"], "conversation_already_has_active_response")
        self.assertIn(created["response"]["id"], busy["error"]["message"])
        self.assertTrue(error["event_id"].startswith("event_"))
        own, = proto.encode([{"type": "decision", "frame": 1, "action": "ignore"}])
        self.assertEqual(own["type"], "edgeinstant.decision")

    def test_camera_uses_the_same_image_decoder(self):
        stream = BytesIO()
        Image.new("RGB", (4, 2)).save(stream, "PNG")
        encoded = base64.b64encode(stream.getvalue()).decode()
        payload = {"type": "edgeinstant.camera.frame", "image": f"data:image/png;base64,{encoded}"}
        parsed = command(text(payload), False, 4)
        received = []
        channel = Channel(SimpleNamespace(stage_camera_frame=lambda frame, **_: received.append(frame) or []))
        self.assertEqual(decode_command(channel, *parsed), [])
        self.assertEqual((received[0].mode, received[0].size), ("RGB", (4, 2)))
        self.assertEqual(decode_command(channel, "camera", "not an image")[0]["code"], "invalid_request")

    def test_inline_still_image(self):
        stream = BytesIO()
        Image.new("RGBA", (3, 2), (255, 0, 0, 255)).save(stream, "PNG")
        encoded = base64.b64encode(stream.getvalue()).decode()
        mime, raw = data_url({"url": f"data:image/png;base64,{encoded}"}, IMAGE_TYPES)
        self.assertEqual((mime, raw), ("image/png", stream.getvalue()))
        decoded = image(mime, raw)
        self.assertEqual((decoded.mode, decoded.size, decoded.getpixel((0, 0))), ("RGB", (3, 2), (255, 0, 0)))
        with self.assertRaises(RequestError):
            image("image/jpeg", raw)
        for source in ("https://example.org/image", "data:image/png;base64,!", "data:image/png;base64,"):
            with self.subTest(source=source), self.assertRaises(RequestError):
                data_url(source, IMAGE_TYPES)


class App(IsolatedAsyncioTestCase):
    async def test_health_and_readiness(self):
        for path in ("/healthz", "/readyz"):
            with self.subTest(path=path):
                async with self.client.get(path) as response:
                    self.assertEqual(response.status, 200)

    async def test_health_during_warmup(self):
        release = Event()

        def load():
            release.wait(timeout=10)
            return self.runtime

        app = create_app(loader=load)
        async with TestClient(TestServer(app)) as client:
            try:
                for path, expected in (("/healthz", 200), ("/readyz", 503), (self.path, 503)):
                    async with client.get(path) as response:
                        self.assertEqual(response.status, expected)
            finally:
                release.set()

    async def asyncSetUp(self):
        timing_spec = timing(frame_ms=80)
        runtime = SimpleNamespace(
            timing=timing_spec,
            components=SimpleNamespace(codec=SimpleNamespace(sample_rate=24000)),
            backchannels=dict,
            session=lambda **_: SimpleNamespace(ready=lambda: False, close=list, realtime_work=nullcontext,
                                               camera=CameraSettings(fps=2, max_pixels=147456, max_frames=33),
                                               tool_deadline=None),
        )
        self.runtime = runtime
        self.client = TestClient(TestServer(create_app(runtime, channels=1)))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)
        self.path = "/v1/realtime"
        self.origin = str(self.client.make_url("/").origin())

    async def test_origin_and_static_page(self):
        async with self.client.get("/") as response:
            self.assertEqual(response.status, 200)
            self.assertIn("app.js", await response.text())
        with self.assertRaises(WSServerHandshakeError) as error:
            await self.client.ws_connect(self.path, headers={"Origin": "https://example.org"})
        self.assertEqual(error.exception.status, 403)
        async with self.client.ws_connect(self.path, protocols=("edgeinstant.duplex.v1",), headers={"Origin": self.origin}) as ws:
            self.assertEqual(ws.protocol, "edgeinstant.duplex.v1")  # Deprecated, still selected for 2.0.0 clients.
            created = await ws.receive_json(timeout=2)
            details = created["session"]["edgeinstant"]
            self.assertEqual((created["type"], details["input_rate"], details["frame_samples"]),
                             ("session.created", 16000, 1280))
            self.assertEqual(details["camera"], {"fps": 2, "max_pixels": 147456, "max_frames": 33})

    async def test_busy_channel_is_rejected(self):
        async with self.client.ws_connect(self.path) as ws:
            self.assertEqual((await ws.receive_json(timeout=2))["session"]["edgeinstant"]["channels"], 1)
            with self.assertRaises(WSServerHandshakeError) as error:
                await self.client.ws_connect(self.path)
            self.assertEqual(error.exception.status, 503)
