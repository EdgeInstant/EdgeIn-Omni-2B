"""Exercise the public HTTP route through real video upload validation."""

from base64 import b64encode
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer
import av
import numpy as np
import torch

from edgeinstant.runtime import ModelExecutor
from edgeinstant.server.app import create_app
from edgeinstant.server.engine import Engine
from tests.runtime.support import timing


def video_url():
    buffer = BytesIO()
    with av.open(buffer, "w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=8)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for value in (0, 255):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), value, dtype=np.uint8), format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    data = b64encode(buffer.getvalue()).decode("ascii")
    return f"data:video/mp4;base64,{data}"


class VideoChat(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.prompt_calls = []

        def prompt(messages, *, use_audio_in_video, **options):
            video, question = messages[0]["content"]
            path = Path(video["video"])
            self.assertEqual(video["type"], "video")
            self.assertEqual(question["text"], "What changes?")
            self.assertEqual(path.read_bytes()[4:8], b"ftyp")
            self.prompt_calls.append((path, use_audio_in_video))
            return {}

        tokenizer = SimpleNamespace(all_special_ids=[0], convert_tokens_to_ids=lambda _: None)
        processor = SimpleNamespace(apply_chat_template=prompt, tokenizer=tokenizer)
        codec = SimpleNamespace(sample_rate=24000)
        config = SimpleNamespace(qa_prompt="Answer the question.")
        heads = SimpleNamespace(cfg={"reply_prompt": "Be helpful."})
        runtime = SimpleNamespace(timing=timing(), model=SimpleNamespace(config=config), processor=processor,
                                  settings=SimpleNamespace(max_new_tokens=128), backchannels=dict,
                                  components=SimpleNamespace(codec=codec, heads=heads))
        chat = SimpleNamespace(processor=processor, stop_tokens={0}, backend=SimpleNamespace(executor=ModelExecutor()))
        output = SimpleNamespace(logits=torch.zeros(1, 1, 1))
        launch = patch.object(Engine, "_launch", return_value=(chat, output, 12))
        launch.start()
        self.addCleanup(launch.stop)
        self.client = TestClient(TestServer(create_app(runtime)))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def ask(self, url, *, options=None, stream=False):
        body = {"messages": [{"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": url}},
            {"type": "text", "text": "What changes?"},
        ]}], "stream": stream}
        if options is not None:
            body["mm_processor_kwargs"] = options
        return await self.client.post("/v1/chat/completions", json=body)

    async def test_video_defaults_to_frames_and_can_include_sound(self):
        url = video_url()
        async with await self.ask(url) as response:
            self.assertEqual(response.status, 200)
            result = await response.json()
            self.assertEqual(result["usage"]["prompt_tokens"], 12)
        async with await self.ask(url, stream=True, options={"use_audio_in_video": True}) as response:
            self.assertEqual(response.status, 200)
            self.assertIn("data: [DONE]", await response.text())
        self.assertEqual([track for _, track in self.prompt_calls], [False, True])
        self.assertFalse(any(path.exists() for path, _ in self.prompt_calls))

    async def test_local_video_url_rejected_before_processor(self):
        async with await self.ask("http://127.0.0.1/clip.mp4") as response:
            self.assertEqual(response.status, 400)
            self.assertIn("public IP addresses", (await response.json())["error"]["message"])
        self.assertEqual(self.prompt_calls, [])

    async def test_invalid_video_or_audio_option_rejected_before_processor(self):
        async with await self.ask("data:video/mp4;base64,YWJj") as response:
            self.assertEqual(response.status, 400)
            self.assertIn("MP4 container", (await response.json())["error"]["message"])
        async with await self.ask(video_url(), options={"use_audio_in_video": "true"}) as response:
            self.assertEqual(response.status, 400)
            self.assertIn("must be Boolean", (await response.json())["error"]["message"])
        self.assertEqual(self.prompt_calls, [])
