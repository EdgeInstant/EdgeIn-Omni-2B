"""One shared EdgeInstant model with request-owned runtime conversations."""

from dataclasses import dataclass
from io import BytesIO
import subprocess
import wave

import torch
from jinja2 import TemplateError

from edgeinstant.runtime.conversation import ReplyDecoder
from edgeinstant.server.inputs import RequestError

from .inference import InferenceRequest, PromptBackend
from .media import decode_messages
from .protocol import tool_calls
from edgeinstant.runtime.audio_ring import pcm16
from edgeinstant.runtime.backend import InvalidInput


def wav_bytes(pcm, rate):
    target = BytesIO()
    with wave.open(target, "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        out.writeframes(pcm)
    return target.getvalue()


@dataclass(frozen=True)
class ReplySettings:
    reply_prompt: str
    audio_prompt: str
    max_new_tokens: int


class Engine:
    def __init__(self, runtime):
        self.runtime = runtime
        self.timing = runtime.timing
        self.rate = runtime.components.codec.sample_rate

    def inference_request(self):
        return InferenceRequest()

    def config_defaults(self):
        return dict(reply_prompt=self.runtime.components.heads.cfg["reply_prompt"],
                    audio_prompt=self.runtime.model.config.qa_prompt, max_new_tokens=self.runtime.settings.max_new_tokens)

    def _prompt(self, messages, tools, video_audio):
        try:
            with decode_messages(messages) as decoded:
                return self.runtime.processor.apply_chat_template(
                    decoded, tools=tools or None, use_audio_in_video=video_audio,
                    decode_timeout=10,
                )
        except (ValueError, TemplateError, OSError, subprocess.SubprocessError) as error:
            if isinstance(error, RequestError):
                raise
            raise RequestError("Chat template or media processor rejected the request") from error

    def _launch(self, inputs, reserve, *, audio_prompt):
        try:
            return self.runtime.prompt(inputs, reserve, audio_prompt=audio_prompt, wrap_backend=PromptBackend)
        except InvalidInput as error:
            raise RequestError(str(error), 413) from error

    def complete(self, messages, tools, schemas, limit, temperature, speech,
                 *, settings, video_audio=False):
        if speech and messages[0]["role"] != "system":
            messages = [{"role": "system", "content": settings.reply_prompt}, *messages]
        chat, output, prompt_length = self._launch(self._prompt(messages, tools, video_audio), limit,
                                                   audio_prompt=settings.audio_prompt)
        voice = self.runtime.voice(chat) if speech else None
        executor = chat.backend.executor

        def select(step):
            return executor.run("select_token", select_token, step.logits, temperature)

        decoder = ReplyDecoder(chat, output, limit, voice=voice, select=select, include_thinking=not speech)
        emitted = ""
        while not decoder.done:
            if decoder.next() is None:
                continue
            if decoder.text.startswith(emitted) and decoder.text != emitted:
                yield "text", decoder.text[len(emitted):]
                emitted = decoder.text
            if voice:
                yield from (("audio", pcm16(frame)) for frame in voice.frames())
        reason, raw = decoder.reason, decoder.raw
        if raw.startswith(emitted) and raw != emitted:
            yield "text", raw[len(emitted):]
        if decoder.tool_ids:
            reason = "stop"
            calls = tool_calls(decoder.tool_markup, schemas) if schemas else []
            if calls:
                yield "tool_calls", calls
                reason = "tool_calls"
        if voice:
            yield from (("audio", pcm16(frame)) for frame in voice.frames())
        yield "finish", (reason, prompt_length, decoder.generated)

def select_token(logits, temperature):
    scores = logits[0, -1]
    if not temperature:
        return int(scores.argmax())
    return int(torch.multinomial((scores.float() / temperature).softmax(-1), 1))
