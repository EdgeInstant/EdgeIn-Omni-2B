"""The session boundary between conversation transactions and model execution."""

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Iterator, Protocol


@dataclass(frozen=True)
class PreparedInput:
    """Unpadded batch-one tokens with backend-native media and positions."""

    token_ids: Any
    embeddings: Any = None
    rotary_positions: Any = None
    rotary_length: int | None = None
    camera: Any = None
    without_video: Any = None

    @property
    def media_bytes(self):
        cached = 0 if self.camera is None else self.camera.media_bytes
        if self.without_video is not None:
            cached += self.without_video.media_bytes
        return cached + sum(getattr(value, "nbytes", 0) for value in (self.embeddings, self.rotary_positions))

    @property
    def length(self):
        return self.token_ids.shape[-1]

    def fragments(self, size):
        """Slice packed inputs without moving the M-RoPE origin between fragments."""
        for start in range(0, self.length, size):
            stop = min(start + size, self.length)
            rows = slice(start, stop)
            embeddings = None if self.embeddings is None else self.embeddings[:, rows]
            positions, advance = self.rotary_positions, None
            if positions is not None:
                positions = positions[..., rows]
                span = self.length if self.rotary_length is None else self.rotary_length
                advance = span if stop == self.length else 0
            yield PreparedInput(self.token_ids[:, rows], embeddings, positions, advance)


@dataclass(frozen=True)
class Step:
    logits: Any
    hidden: dict[int, Any]

    def read_hidden(self, layer, position=-1):
        """Read a captured row relative to the returned capture."""
        return self.hidden[layer][:, position]

    def select(self, positions):
        return Step(self.logits, {layer: value[:, list(positions)] for layer, value in self.hidden.items()})

    def greedy(self):
        return int(self.logits[0, -1].argmax())


class InvalidInput(ValueError):
    """The caller can correct a rejected conversation or playback command."""


class Executor(Protocol):
    """Schedule model work with realtime priority."""

    @property
    def device(self) -> Any: ...

    def state_executor(self, forward, *, sizes) -> "StateExecutor": ...

    def rebuild_history(self, replay) -> None: ...

    def realtime(self) -> AbstractContextManager: ...

    def urgent_playback(self) -> AbstractContextManager: ...

    def run(self, operation: str, call, *args, **kwargs): ...


class StateExecutor(Protocol):
    """Read acoustic windows and warm the supported batch sizes."""

    def reader(self, prepare, timing): ...

    def read(self, features, playing, flags, since): ...

    def warmup(self, features, flags) -> None: ...


class Processor(Protocol):
    """Render conversation inputs and expose the model's tokenizer and boundaries."""

    tokenizer: Any
    audio_pad_id: int
    reply_end_ids: tuple[int, ...]
    state_prefix_ids: tuple[int, ...]

    def apply_chat_template(self, messages, **options): ...

    def text_ids(self, text: str): ...

    def system_ids(self, text: str, *, tools=None): ...

    def tool_response_ids(self, outputs): ...

    def microphone_audio(self, wave, sampling_rate: int): ...

    def microphone_token_count(self, samples: int, sampling_rate: int) -> int: ...

    def microphone_chunk(self, count: int, *, first: bool): ...

    def media_question(self, text: str) -> str: ...

    def microphone_suffix(self, audio_prompt: str, image_grid=None): ...

    def still_image(self, image): ...

    def camera_vision(self, frames, *, fps, max_pixels): ...

    def camera_reserve(self, camera) -> tuple[int, int]: ...

    def camera_turn(self, clip, blocks, times, tensors, *, image_grid=None, text=None): ...


class Backend(Protocol):
    """One batch-one KV and recurrent session, with one writer.

    Media positions are block-local on three rotary axes. The backend applies
    its rotary cursor, tracks physical causal positions separately, and saves
    both with all mutable KV and recurrent state. Restore a snapshot after an
    unsuccessful append. Snapshots are reusable only in their owning session.

    Captures use block-local token positions in the requested order, every
    position when `positions` is None. Layer 0 is the embedding and the last
    layer tap includes the final norm.
    """

    executor: Executor
    reply_prompt: str
    audio_prompt: str
    feature_layers: tuple[int, ...]
    length: int
    embedding_bytes: int

    def encode_media(self, inputs) -> dict[str, Any]: ...

    def prepare(self, inputs, *, media=None) -> PreparedInput: ...

    def tokens(self, ids) -> PreparedInput: ...

    def prefill(
        self, inputs: PreparedInput, *, layers=(), positions=None, all_logits=False, skip_logits=False,
    ) -> Step: ...

    def replay_history(self, blocks, *, block_tokens: int) -> Iterator[None]: ...

    def decode_step(self, token_id: int, *, layers=()) -> Step: ...

    def snapshot(self) -> object: ...

    def restore(self, snapshot: object) -> None: ...
