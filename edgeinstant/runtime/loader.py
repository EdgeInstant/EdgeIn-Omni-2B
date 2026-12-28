"""Load resident weights and open independent sessions."""

from dataclasses import dataclass, fields
import json
from math import isqrt
from pathlib import Path
import warnings

import numpy as np
import torch

from .audio_ring import pcm16
from .backend import InvalidInput
from .components import load_components
from .conversation import CameraFrame, Conversation, ReplyDecoder
from .duplex import Backchannels, DuplexSession
from .hf import HFBackend, load_release
from .timing import CameraSettings, RuntimeSettings, Timing


@dataclass(frozen=True)
class Runtime:
    model: object
    processor: object
    backend_factory: object
    components: object
    timing: Timing
    settings: RuntimeSettings
    context_tokens: int
    camera: CameraSettings | None = None

    def conversation(self, **options):
        budget = options.pop("token_budget", self.context_tokens)
        if budget > self.context_tokens:
            raise ValueError(f"Conversation budget exceeds the package limit of {self.context_tokens} tokens")
        options.setdefault("media_budget_bytes", self.model.config.duplex_config["limits"]["media_bytes"])
        return Conversation(self.backend_factory(), self.processor, timing=self.timing, token_budget=budget, **options)

    def session(self, *, event_sink=None, backchannels=None, max_new_tokens=None, **prompt):
        parts = self.components
        return DuplexSession(
            self.conversation(**prompt), parts.detector(self.timing, self.settings), parts.decision, parts.voice,
            event_sink=event_sink, max_new_tokens=max_new_tokens, backchannels=backchannels, camera=self.camera,
        )

    def prompt(self, inputs, reserve, *, audio_prompt=None, wrap_backend=None):
        """Open a conversation on one rendered prompt. `wrap_backend` can schedule its prefill."""
        chat = self.conversation(system_prompt="", audio_prompt=audio_prompt)
        if wrap_backend is not None:
            chat.backend = wrap_backend(chat.backend)
        length = inputs["input_ids"].shape[-1]
        if length + reserve > chat.token_budget:
            raise InvalidInput(f"Prompt, media and output exceed the {chat.token_budget}-token context budget")
        chat.append_user(chat.backend.prepare(inputs))
        return chat, chat.start_reply(), length

    def voice(self, chat, *, seed=None, buffered=False):
        parts = self.components
        return parts.voice(chat, timing=self.timing, seed=self.settings.seed if seed is None else seed,
                           buffered=buffered)

    def speak(self, text, *, reply_prompt=None, audio_prompt=None, seed=None):
        """Use the silent-audio conditioning expected by the standalone Talker."""
        if reply_prompt is None:
            reply_prompt = self.model.config.duplex_config["reply_prompt"]
        if audio_prompt is None:
            audio_prompt = self.model.config.qa_prompt
        inputs = self.processor.apply_chat_template([
            {"role": "system", "content": reply_prompt},
            {"role": "user", "content": [
                {"type": "audio", "audio": np.zeros(self.timing.sample_rate, dtype=np.float32),
                 "sampling_rate": self.timing.sample_rate},
                {"type": "text", "text": self.processor.media_question(audio_prompt)},
            ]},
        ])
        chat, _, _ = self.prompt(inputs, self.settings.max_speech_tokens, audio_prompt=audio_prompt)
        yield from self.force_speech(chat, text, seed=seed, buffered=True)

    def force_speech(self, chat, text, *, seed=None, buffered=False):
        """Speak fixed text with the reply rules: whitespace at either end is not voiced."""
        limit = self.settings.max_speech_tokens
        tokens = chat.encode(text)
        script = iter([*tokens, chat.eos])
        decoder = ReplyDecoder(chat, None, len(tokens) + 1, select=lambda _: next(script))
        if len(tokens) > limit or any(token in decoder.special or token in decoder.markup for token in tokens):
            raise InvalidInput(f"Speech input exceeds {limit} tokens or includes a reserved token or tag")
        voice = decoder.voice = self.voice(chat, seed=seed, buffered=buffered)
        while not decoder.done:
            decoder.next()
            yield from voice.frames()

    def backchannels(self):
        acoustic = self.model.config.duplex_config["acoustic"]
        rate = self.components.codec.sample_rate
        cutoff = round(rate * acoustic["backchannel_seconds"])
        clips = {user_language: pcm16(np.concatenate(list(self.speak(text)))[:cutoff])
                 for user_language, text in acoustic["backchannel_text"].items()}
        return Backchannels(clips, rate, acoustic["backchannel_threshold"], acoustic["english_threshold"]) if clips else None

    def warmup(self):
        """Initialize the configured audio, camera, decision and speech paths before serving."""
        chat = self.conversation()
        timing = self.timing
        decision = self.components.decision
        detector = self.components.detector(timing, self.settings)
        frame = np.zeros(timing.frame_samples, dtype=np.float32)
        window = self.components.heads.state_features(detector.ring.state_window(), timing)
        self.components.state_executor.warmup(window, tuple(detector.flags))
        stopped = detector.feed(frame, False)
        playing = detector.feed(frame, True)
        self.components.executor.run("residual_warmup", self.components.residual_frames.warmup)
        self.components.executor.run("codec_warmup", self.components.codec_frames.warmup)
        if self.camera is not None:
            side = isqrt(self.camera.max_pixels)
            still = CameraFrame(0, np.zeros((side, side, 3), dtype=np.uint8))
            chat.encode_camera_pair(still, still, self.camera)
        audio = chat.encode_audio(np.zeros(timing.piece_frames * timing.frame_samples, dtype=np.float32),
                                  timing.sample_rate)
        tap = chat.append_audio(audio, first=True, layers=decision.layers)
        candidate = chat.candidate(tap, tap, layers=decision.layers)
        decision.evaluate(candidate, stopped, playing=False)
        decision.evaluate(candidate, playing, playing=True)
        before_reply = chat.snapshot()
        for text in ("你好。", "Hello."):
            chat.restore(before_reply)
            chat.start_reply()
            if not sum(map(len, self.force_speech(chat, text))):
                raise RuntimeError("Speech warmup produced no PCM")


CPU_FALLBACK = "CUDA unavailable. Using CPU. Real-time audio may be slow."
KERNEL_FALLBACK = ("The CUDA kernels could not be compiled, so speech runs several times slower and may not keep up with "
                   "playback. Install a C++ compiler and the CUDA Toolkit.")


DECISION_KEYS = frozenset({"architecture", "weights", "trigger", "minimum_answer", "playback_trigger"})


def check_package(path):
    """Packages and the runtime are released together; say so when a package's settings do not match."""
    duplex = json.loads((Path(path) / "config.json").read_text())["duplex_config"]
    problems = []
    for section, expected in (("runtime", {field.name for field in fields(RuntimeSettings)}),
                              ("decision", DECISION_KEYS)):
        present = set(duplex.get(section, {}))
        problems += [f"duplex_config.{section} has no {key}" for key in sorted(expected - present)]
        problems += [f"duplex_config.{section} has an unknown {key}" for key in sorted(present - expected)]
    if problems:
        age = "older" if all(" has no " in problem for problem in problems) else "not built for"
        relation = f"{age} than this runtime" if age == "older" else "not built for this runtime"
        raise ValueError(f"This package is {relation} ({'; '.join(problems)}). "
                         "Use the package released with this version of edgeinstant.")


def default_device():
    """CUDA when available, otherwise CPU. load() and edgeinstant-server both use this; each warns on CPU."""
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def bf16_kernels(device, dtype, kernel_cache=None):
    """The CUDA kernels for BF16 weights, or None where they do not apply or cannot be compiled."""
    device = torch.device(device)
    if device.type != "cuda" or dtype != torch.bfloat16:
        return None
    from ._cuda_kernels import load_kernels

    try:
        return load_kernels(device, kernel_cache)
    except (RuntimeError, OSError, ImportError) as error:
        reason = str(error).strip().splitlines()[-1] if str(error).strip() else type(error).__name__
        warnings.warn(f"{KERNEL_FALLBACK} ({reason[:200]})", RuntimeWarning, stacklevel=3)
        return None


def load(path, device=None, *, decision=None, dtype=torch.bfloat16, kernel_cache=None, max_length=None,
         progress=None, sessions=None):
    """Load a release and warm the configured action policy. `device` defaults to CUDA when available.

    `progress`, if given, is called with a short description before each loading step. `sessions` is the number of
    conversations that will run at the same time. Setting it saves GPU memory when that number is small.
    """
    progress = progress or (lambda step: None)
    path = Path(path)
    check_package(path)
    if device is None:
        device = default_device()
        if device == "cpu":
            warnings.warn(CPU_FALLBACK, RuntimeWarning, stacklevel=2)
    packed = (path / "quantization.json").is_file()
    if packed:
        from .quantized import load_packed_bundle

        progress(f"Loading the INT8 model, decision head, Talker and codec on {device}")
        model, make_backend, processor, components = load_packed_bundle(
            path, device=device, kernel_cache=kernel_cache, max_length=max_length, decision=decision,
            sessions=sessions,
        )
    else:
        progress(f"Loading the model on {device}")
        kernels = bf16_kernels(device, dtype, kernel_cache)
        place = None
        if kernels is not None:
            from ._cuda_decoder import place_model as place
        model, processor, executor = load_release(path, device=device, dtype=dtype, place=place)
        progress("Loading the decision head, Talker and codec")
        components = load_components(path, model, processor, executor, decision=decision, kernels=kernels,
                                     sessions=sessions)
        if kernels is None:
            def make_backend():
                return HFBackend(model, executor)
        else:
            from ._cuda_decoder import CudaDecoder
            from .quantized import CudaBackend

            decoder = executor.run("bind_thinker", lambda: CudaDecoder(
                model.thinker.model.language_model, kernels, gated=True,
                capacity=model.config.duplex_config["limits"]["context_tokens"]))

            def make_backend():
                return CudaBackend(model, executor, decoder)

    duplex = model.config.duplex_config
    limits = duplex["limits"]
    context = limits["context_tokens"]
    if packed and max_length is not None:
        context = min(context, max_length)
    timing = Timing(**duplex["timing"])
    camera = CameraSettings(**duplex["camera"]) if "camera" in duplex else None
    runtime = Runtime(model, processor, make_backend, components, timing, RuntimeSettings(**duplex["runtime"]), context, camera)
    progress("Warming up")
    release = torch.cuda.empty_cache if torch.device(device).type == "cuda" else lambda: None
    release()  # Return what loading left behind before the warmup takes its share.
    runtime.warmup()
    release()
    return runtime
