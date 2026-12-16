"""Append-only history and KV transactions for one conversation."""

from collections import deque
from dataclasses import dataclass, replace
from functools import cached_property
import math

import numpy as np
from PIL import Image, ImageOps
import torch

from edgeinstant.hf.media_inputs import RATE, rgb_image
from edgeinstant.hf.video_media import CAMERA_HISTORY_SECONDS, CameraAudio, camera_history_start, video_token_block

from .backend import Backend, InvalidInput, PreparedInput, Processor, Step
from .policy import Candidate, decision_taps
from .timing import Timing

THINK_TAG, TOOL_CALL_TAG, TOOL_RESPONSE_TAG = "think", "tool_call", "tool_response"


@dataclass(frozen=True)
class AudioPiece:
    count: int
    vectors: object
    samples: int = 0

    @property
    def media_bytes(self):
        return self.vectors.nbytes

    @classmethod
    def join(cls, pieces):
        return cls(sum(piece.count for piece in pieces), torch.cat([piece.vectors for piece in pieces]),
                   sum(piece.samples for piece in pieces))


@dataclass(frozen=True)
class StillImage:
    picture: object
    grid: object
    vectors: object


@dataclass(frozen=True)
class CameraFrame:
    sample: int
    image: object


@dataclass(frozen=True)
class CameraPair:
    start: int
    sample: int
    grid: object
    vectors: object


@dataclass(frozen=True)
class CameraMedia:
    clip: object
    blocks: tuple[str, ...]
    times: tuple[float, ...]
    grid: object
    video: object
    audio: object
    image: StillImage | None = None
    text: str | None = None

    @property
    def media_bytes(self):
        total = sum(value.nbytes for value in (self.audio, self.video) if value is not None)
        return total + (0 if self.image is None else self.image.vectors.nbytes)

    def select(self, indices):
        if not indices:
            return replace(self, blocks=(), times=(), grid=None, video=None)
        if len(self.grid) == 1:
            rows = self.video.reshape(len(self.blocks), -1, self.video.shape[-1])
            video = rows[list(indices)].flatten(0, 1)
            grid = self.grid.clone()
            grid[0, 0] = len(indices)
        else:
            pad = "<|video_pad|>"
            rows = self.video.split([block.count(pad) for block in self.blocks])
            video = torch.cat([rows[i] for i in indices])
            grid = self.grid[list(indices)]
        return replace(
            self, blocks=tuple(self.blocks[i] for i in indices), times=tuple(self.times[i] for i in indices),
            grid=grid, video=video,
        )


@dataclass(frozen=True)
class _Snapshot:
    backend: object
    records: tuple[PreparedInput, ...]
    pending: Step | None
    turn_ends: tuple[tuple[int, int], ...]
    epoch: int
    reply_start: "_Snapshot | None"
    user_start: "_Snapshot | None"


def greedy(step):
    return step.greedy()


class ReplyDecoder:
    """Decode one assistant reply into Thinker history and hand its spoken tokens to an optional voice.

    `select(step)` picks each next token: greedy by default, sampled for HTTP, or a fixed script for
    standalone speech. Markup and leading or separator whitespace stay in history but are not spoken.
    """

    def __init__(self, conversation, output, limit, *, voice=None, select=greedy, include_thinking=False):
        self.chat = conversation
        self.output = output
        self.limit = limit
        self.voice = voice
        self.select = select
        self.tokenizer = tokenizer = conversation.processor.tokenizer
        self.special = frozenset(tokenizer.all_special_ids)
        self._closing = {}
        self._thinking = self._tool_end = None
        for tag in (THINK_TAG, TOOL_CALL_TAG, TOOL_RESPONSE_TAG):
            start = tokenizer.convert_tokens_to_ids(f"<{tag}>")
            end = tokenizer.convert_tokens_to_ids(f"</{tag}>")
            if start is not None and end is not None and start != end:
                self._closing[start] = end
                if tag == THINK_TAG and include_thinking:
                    self._thinking = start
                if tag == TOOL_CALL_TAG:
                    self._tool_end = end
        self._ends = frozenset(self._closing.values())
        self.markup = frozenset(self._closing) | self._ends
        self._hidden_until = None
        self._verbatim_until = None
        self._has_text = False
        self._after_hidden = False
        self._space = []
        self.visible = deque()
        self.spoken = []
        self.raw = ""
        self.tool_ids = []
        self.generated = 0
        self.reason = None

    @property
    def done(self):
        return self.reason is not None and not self.visible

    @property
    def text(self):
        """Spoken text so far, without a trailing incomplete UTF-8 character."""
        return self.raw.rstrip("\ufffd")

    def next(self):
        """Decode at most one token, then pass the next spoken token to the voice. Return that token or None."""
        if not self.visible and self.reason is None:
            self.step(self.select(self.output), layers=None if self.voice is not None else ())
        token = None
        if self.visible:
            token, step = self.visible.popleft()
            self.spoken.append(token)
            self.raw = self.tokenizer.decode(self.spoken, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if self.voice is not None:
                self.voice.queue_token(token, step, self.raw)
        if self.done and self.voice is not None:
            self.voice.end_input()
        return token

    @property
    def tool_markup(self):
        return self.tokenizer.decode(self.tool_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def _visible(self, token):
        if self._verbatim_until is not None:
            if token == self._verbatim_until:
                self._verbatim_until = None
            return token not in self.special
        if self._hidden_until is not None:
            if self._hidden_until == self._tool_end:
                self.tool_ids.append(token)
            if token == self._hidden_until:
                self._hidden_until = None
            return False
        if token in self._closing:
            if token == self._thinking:
                self._verbatim_until = self._closing[token]
                return True
            self._hidden_until = self._closing[token]
            del self._space[1:]
            self._after_hidden = True
            if self._hidden_until == self._tool_end:
                self.tool_ids.append(token)
            return False
        return token not in self._ends and token not in self.special

    def step(self, token, *, layers=None):
        if token in self.chat.stop_tokens:
            self.reason = "stop"
            self._space.clear()
            return
        visible = self._visible(token)
        text = self.tokenizer.decode([token], clean_up_tokenization_spaces=False) if visible else ""
        space = text.isspace()
        keep_space = self._has_text and (not self._after_hidden or not self._space)
        keep = visible and (not space or keep_space)
        self.output = self.chat.decode_token(token, layers=layers if keep else ())
        self.generated += 1
        if keep:
            position = (token, self.output)
            if space:
                self._space.append(position)
            else:
                if self._after_hidden and self._space:
                    if text == text.lstrip():
                        # Normalize the separator while retaining its original Thinker position.
                        separator, = self.tokenizer.encode(" ", add_special_tokens=False)
                        self.visible.append((separator, self._space[0][1]))
                else:
                    self.visible.extend(self._space)
                self.visible.append(position)
                self._space.clear()
                self._has_text = True
                self._after_hidden = False
        if self.generated == self.limit:
            self.reason = "length"
            self._space.clear()


def _media(blocks):
    return sum(block.media_bytes for block in blocks)


class Conversation:
    """One writer owns the conversation. Share the model and executor across writers.

    The backend supplies the default system prompt. Pass an empty string to omit it.
    """

    def __init__(
        self, backend: Backend, processor: Processor, *, timing: Timing, system_prompt: str | None = None,
        audio_prompt=None, token_budget, media_budget_bytes,
    ):
        self.backend = backend
        self.processor = processor
        self.timing = timing
        self.audio_prompt = backend.audio_prompt if audio_prompt is None else audio_prompt
        if token_budget <= 0 or media_budget_bytes <= 0:
            raise ValueError("Conversation budgets must be positive")
        self.token_budget = token_budget
        self.media_budget_bytes = media_budget_bytes
        self._empty = backend.snapshot()
        self._turn_ends: list[tuple[int, int]] = []
        self._epoch = 0
        self._records: list[PreparedInput] = []
        self._pending: Step | None = None
        self._reply_start: _Snapshot | None = None
        self._user_start: _Snapshot | None = None
        tokenizer = processor.tokenizer
        end_ids = processor.reply_end_ids
        self.eos = end_ids[0]
        self.stop_tokens = {self.eos, tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|endoftext|>")}
        self._end = backend.tokens(end_ids)
        if system_prompt is None:
            system_prompt = backend.reply_prompt
        self._system_prompt = system_prompt
        if system_prompt:
            self._append(backend.tokens(processor.system_ids(system_prompt)))
        self._prefix_blocks = len(self._records)
        self._prefix_length = self.backend.length

    @property
    def instructions(self):
        return self._system_prompt

    def configure(self, *, instructions=None, tools=None, reserve):
        """Replace the initial system block (instructions and tools), before any user input."""
        if len(self._records) != self._prefix_blocks or self._epoch:
            raise InvalidInput("Configure the conversation before sending input")
        prompt = self._system_prompt if instructions is None else instructions
        ids = self.processor.system_ids(prompt, tools=tools) if prompt or tools else []
        if len(ids) + reserve > self.token_budget:
            raise InvalidInput("Instructions, tools and max_tool_result_tokens exceed the available context budget")
        self.backend.restore(self._empty)
        self._records.clear()
        if ids:
            self._append(self.backend.tokens(ids))
        self._system_prompt = prompt
        self._prefix_blocks = len(self._records)
        self._prefix_length = self.backend.length

    def encode(self, text):
        return self.processor.text_ids(text)

    @property
    def history(self):
        """Model input blocks in order, including the active transaction."""
        return tuple(self._records)

    @property
    def media_bytes(self):
        return _media(self._records)

    def prepare_user(self, text=None, *, audio=None, image=None, sampling_rate=None, media=None):
        """Render a complete user block once, independently of existing history."""
        if text is not None and not isinstance(text, str):
            raise InvalidInput("Expected user text as a string")
        if text is None and audio is None and image is None:
            raise InvalidInput("Provide text, audio or image")
        if audio is not None:
            audio, sampling_rate = self.user_audio(audio, sampling_rate)
        parts = []
        if image is not None:
            parts.append({"type": "image", "image": image})
        if audio is not None:
            parts.append({"type": "audio", "audio": audio, "sampling_rate": sampling_rate})
            text = self.processor.media_question((text or "").strip() or self.audio_prompt)
        elif image is not None and text:
            text = self.processor.media_question(text)
        if text is not None:
            parts.append({"type": "text", "text": text})
        try:
            batch = self.processor.apply_chat_template([{"role": "user", "content": parts}])
        except (OSError, TypeError, ValueError) as error:
            raise InvalidInput(str(error)) from error
        return self.backend.prepare(batch) if media is None else self.backend.prepare(batch, media=media)

    def user_audio(self, audio, sampling_rate):
        from edgeinstant.hf.media_inputs import load_audio

        rate = self.timing.sample_rate if sampling_rate is None else sampling_rate
        try:
            return load_audio(audio, options={"sampling_rate": rate}), RATE
        except (OSError, TypeError, ValueError) as error:
            raise InvalidInput("Unreadable user audio") from error

    def encode_audio(self, wave, rate):
        """Cache one tower evaluation on a sealed clip or the mutable tail."""
        inputs, count = self.processor.microphone_audio(wave, rate)
        vectors = self.backend.encode_media(inputs)["audio"]
        return AudioPiece(count, vectors, len(wave))

    def encode_image(self, image):
        try:
            inputs = self.processor.still_image(image)
        except (OSError, TypeError, ValueError) as error:
            raise InvalidInput(str(error)) from error
        return StillImage(image, inputs["image_grid_thw"], self.backend.encode_media(inputs)["image"])

    def encode_camera_pair(self, first, last, settings):
        """Encode each accepted frame as part of one fixed temporal pair."""
        def rgb(value):
            image = Image.fromarray(value).convert("RGB") if isinstance(value, np.ndarray) else rgb_image(value)
            scale = min(1.0, math.sqrt(settings.max_pixels / (image.width * image.height)))
            if scale < 1.0:
                image = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))))
            return image

        try:
            current = rgb(last.image)
            prior = current if first is last else rgb(first.image)
            if prior.size != current.size:
                prior = ImageOps.pad(prior, current.size)
        except (AttributeError, OSError, TypeError, ValueError) as error:
            raise InvalidInput("Unreadable camera frame") from error
        vision = self.processor.camera_vision(
            np.stack([np.asarray(prior), np.asarray(current)]), fps=settings.fps, max_pixels=settings.max_pixels,
        )
        return CameraPair(first.sample, last.sample, vision["video_grid_thw"], self.backend.encode_media(vision)["video"])

    def prepare_cached_camera(self, records, *, origin, audio=(), text=None, image=None):
        """Assemble one camera input from microphone and vision vectors already encoded."""
        rate = self.timing.sample_rate
        times = tuple((frame.start + frame.sample) / (2 * rate) - origin for frame in records)
        blocks = tuple(video_token_block(t, len(frame.vectors)) for t, frame in zip(times, records, strict=True))
        grid = torch.cat([frame.grid for frame in records])
        if bool(grid.eq(grid[0]).all()):
            grid = grid[:1].clone()
            grid[0, 0] = len(records)
        video = torch.cat([frame.vectors for frame in records])
        pieces = tuple(audio)
        clip = CameraAudio(
            tuple(piece.samples for piece in pieces), tuple(piece.count for piece in pieces),
            self.processor.feature_extractor.hop_length,
        ) if pieces else None
        vectors = torch.cat([piece.vectors for piece in pieces]) if pieces else None
        return self._prepare_camera(CameraMedia(clip, blocks, times, grid, video, vectors, image, text))

    def _prepare_camera(self, camera):
        tensors, media = {}, {}
        if camera.audio is not None:
            media["audio"] = camera.audio
        if camera.grid is not None:
            tensors["video_grid_thw"] = camera.grid
            media["video"] = camera.video
        if camera.image is not None:
            tensors["image_grid_thw"] = camera.image.grid
            media["image"] = camera.image.vectors
        inputs = self.processor.camera_turn(
            camera.clip, camera.blocks, camera.times, tensors,
            image_grid=None if camera.image is None else camera.image.grid,
            text=camera.text,
        )
        return replace(self.backend.prepare(inputs, media=media), camera=camera)

    def reduce_camera(self, block):
        camera = block.camera
        return self._prepare_camera(camera.select(range(0, len(camera.times), 2) if len(camera.times) > 1 else ()))

    def prepare_audio_piece(self, piece, *, first):
        inputs = self.processor.microphone_chunk(piece.count, first=first)
        _, last, onset = decision_taps(inputs["input_ids"], self.processor.audio_pad_id)
        block = self.backend.prepare(inputs, media={"audio": piece.vectors})
        last -= block.length
        return block, (onset, last) if first else (last,)

    def append_audio(self, piece, *, first, layers=()):
        block, positions = self.prepare_audio_piece(piece, first=first)
        return self._append(block, layers=layers, positions=positions, skip_logits=True)

    @cached_property
    def _text_audio_suffix(self):
        return self.processor.microphone_suffix(self.audio_prompt)

    @property
    def reply_closer_tokens(self):
        return self._end.length

    @cached_property
    def microphone_reserve(self):
        samples = self.timing.piece_frames * self.timing.frame_samples
        piece = self.processor.microphone_token_count(samples, self.timing.sample_rate)
        suffix = self._text_audio_suffix["input_ids"].shape[-1]
        # Allow a sealed piece and a candidate at the end of the next one.
        return 2 * piece + len(self.processor.state_prefix_ids) + suffix

    def audio_suffix(self, image):
        return self._text_audio_suffix if image is None else self.processor.microphone_suffix(self.audio_prompt, image.grid)

    def prepare_suffix(self, image, *, text=None):
        question = (text or "").strip()
        rendered = self.audio_suffix(image) if not question else self.processor.microphone_suffix(
            question, None if image is None else image.grid,
        )
        media = None if image is None else {"image": image.vectors}
        return self.backend.prepare(rendered, media=media)

    def candidate(self, first_audio, last_audio, *, layers, suffix=None):
        step = self.append_user(suffix or self.prepare_suffix(None), layers=layers, remember=False)
        return Candidate(step, first_audio, last_audio)

    def _append(self, prepared, **kwargs):
        result = self.backend.prefill(prepared, **kwargs)
        self._records.append(prepared)
        return result

    def user(self, text=None, *, audio=None, image=None, sampling_rate=None):
        return self.append_user(self.prepare_user(text, audio=audio, image=image, sampling_rate=sampling_rate))

    def append_user(self, prepared, *, layers=(), all_logits=False, remember=True):
        """Append a user block and preserve its rollback point."""
        if self._pending is not None or self._reply_start is not None:
            raise InvalidInput("Finish or roll back the previous reply before adding the user input")
        if prepared.length < 1:
            raise InvalidInput("Cannot append an empty user block")
        before = self.snapshot() if remember else None
        try:
            output = self.backend.prefill(prepared, layers=layers, positions=(-1,), all_logits=all_logits)
        except Exception:
            if before is not None:
                self.restore(before)
            raise
        self._records.append(prepared)
        self._pending = output
        self._user_start = before
        return output

    @property
    def waiting_for_reply(self):
        return self._pending is not None and self._reply_start is None

    def snapshot(self):
        return _Snapshot(
            self.backend.snapshot(), self.history, self._pending, tuple(self._turn_ends),
            self._epoch, self._reply_start, self._user_start,
        )

    def _check_snapshot(self, snapshot):
        if snapshot.epoch != self._epoch:
            raise ValueError("Snapshot predates the latest history compaction")

    def restore(self, snapshot):
        self._check_snapshot(snapshot)
        self.backend.restore(snapshot.backend)
        self._records = list(snapshot.records)
        self._pending = snapshot.pending
        self._turn_ends = list(snapshot.turn_ends)
        self._reply_start = snapshot.reply_start
        self._user_start = snapshot.user_start

    def start_reply(self):
        if self._pending is None or self._reply_start is not None:
            raise RuntimeError("No pending user block or reply already active")
        self._reply_start = self.snapshot()
        return self._pending

    def current_user_usage(self):
        """Return the prepared size of the user turn, including any camera frames."""
        start = self._turn_ends[-1][0] if self._turn_ends else self._prefix_blocks
        blocks = self._records[start:]
        return sum(block.length for block in blocks), _media(blocks)

    def decode_token(self, token_id, *, layers=None):
        """Append one reply token and capture the features at that token's position."""
        if self._reply_start is None:
            raise RuntimeError("Start the reply before decoding it")
        taps = self.backend.feature_layers if layers is None else layers
        result = self.backend.decode_step(token_id, layers=taps)
        self._records.append(self.backend.tokens([token_id]))
        return result

    def append_tool_results(self, outputs, *, limit, reserve):
        """Continue the active turn without creating an eviction boundary."""
        results = self.processor.tool_response_ids(outputs)
        if len(results) > limit:
            raise InvalidInput(f"Tool results exceed {limit} tokens")
        ids = [*self.processor.reply_end_ids, *results]
        if self.backend.length + len(ids) + reserve > self.token_budget:
            raise InvalidInput("Tool results exceed the available context budget")
        self._reply_start = self._pending = self._user_start = None
        self.append_user(self.backend.tokens(ids), remember=False)

    def finish_reply(self):
        if self._reply_start is None:
            raise RuntimeError("No active reply")
        self._append(self._end)
        self._reply_start = self._pending = self._user_start = None
        self._turn_ends.append((len(self._records), self.backend.length))

    def compact_history(self, **limits):
        """Finish a history transaction synchronously and return the number of lost turns."""
        before = len(self._turn_ends)
        for _ in self.compact_history_steps(**limits):
            pass
        return before - len(self._turn_ends)

    def compact_history_steps(self, *, reserve=0, reserve_media=0, keep_latest=False, margin=(0, 0),
                              camera_turn=None):
        """Plan the retained history before changing the cache, then commit it once."""
        if self._pending is not None or self._reply_start is not None:
            raise RuntimeError("History compaction requires an idle conversation")
        retained = self._records.copy()
        ends = self._turn_ends.copy()
        length = self.backend.length
        trimmed = False
        if camera_turn is not None:
            checkpoint, fps = camera_turn
            self._check_snapshot(checkpoint)
            start = len(checkpoint.records)
            user, played, trimmed = self._camera_history(start, fps)
            length += user.length - retained[start].length
            retained[start:] = (user, played)
            ends[-1] = (len(retained), length)

        excess = length + reserve - self.token_budget
        excess_media = sum(b.media_bytes for b in retained) + reserve_media - self.media_budget_bytes
        removed, rebuild = self._reclaim(retained, ends, excess, excess_media, keep_latest, margin)
        if not rebuild and camera_turn is None:
            return 0

        if rebuild or trimmed:
            old = self.backend.snapshot()
            try:
                if rebuild:
                    self.backend.restore(self._empty)
                    yield from self.backend.replay_history(retained, block_tokens=self.timing.history_block_tokens)
                else:
                    # Only the last turn changed. Reuse the entire preceding prefix.
                    self.backend.restore(checkpoint.backend)
                    self.backend.prefill(user, skip_logits=True)
                    self.backend.prefill(played, skip_logits=True)
            except (Exception, GeneratorExit):
                self.backend.restore(old)
                raise
        self._records, self._turn_ends = retained, ends
        self._epoch += 1
        return removed

    def _reclaim(self, retained, ends, excess, excess_media, keep_latest, margin):
        """Strip older video first, then remove complete turns from the proposed history."""
        if excess <= 0 and excess_media <= 0:
            return 0, False
        # Cross the high watermark once, then reclaim to the low watermark in one replay.
        excess += margin[0]
        excess_media += margin[1]
        start = self._prefix_blocks
        saved_tokens = 0
        for i, (end, tokens) in enumerate(ends):
            user = retained[start]
            older = i < len(ends) - 2
            if older and user.without_video is not None and (excess > 0 or excess_media > 0):
                fallback = replace(self._prepare_camera(user.without_video), camera=None)
                retained[start] = fallback
                saved = user.length - fallback.length
                saved_tokens += saved
                excess -= saved
                excess_media -= user.media_bytes - fallback.media_bytes
            ends[i] = (end, tokens - saved_tokens)
            start = end

        removed = 0
        start, cursor = self._prefix_blocks, self._prefix_length
        while excess > 0 or excess_media > 0:
            if len(ends) - removed <= 2 and excess <= margin[0] and excess_media <= margin[1]:
                break  # A soft target alone never evicts either of the two most recent turns.
            if removed >= len(ends) - int(keep_latest):
                if keep_latest:
                    break
                raise BufferError("The active conversation exceeds its token or media budget")
            end, tokens = ends[removed]
            excess -= tokens - cursor
            excess_media -= _media(retained[start:end])
            start, cursor = end, tokens
            removed += 1
        if not removed:
            return 0, bool(saved_tokens)
        del retained[self._prefix_blocks:start]
        ends[:] = [
            (block - start + self._prefix_blocks, token - cursor + self._prefix_length)
            for block, token in ends[removed:]
        ]
        return removed, True

    def _camera_history(self, start, fps):
        """Retain the last video groups, all audio, the photo and the played reply."""
        user, *reply = self._records[start:]
        camera = user.camera
        duration = camera.clip.samples / RATE if camera.clip else camera.times[-1]
        offset = camera_history_start(duration)
        # Several pairs can share a timestamp while the microphone is paused.
        pairs = CAMERA_HISTORY_SECONDS * fps // 2
        keep = [i for i, time in enumerate(camera.times) if time >= offset][-pairs:]
        trimmed = len(keep) < len(camera.times)
        if trimmed:
            user = self._prepare_camera(camera.select(keep))
        # Keep source vectors, not a second prepared prompt, until this footage ages out.
        user = replace(user, camera=None, without_video=camera.select(()) if keep else None)
        played = self.backend.tokens([token for block in reply for token in block.token_ids[0].tolist()])
        return user, played, trimmed

    def interrupt(self, *, played_text: str):
        """Commit the player-confirmed original text prefix, including an empty prefix."""
        start = self._reply_start
        if start is None:
            raise RuntimeError("No active reply to interrupt")
        self.restore(start)
        self._reply_start = start
        heard_ids = self.encode(played_text)
        try:
            if heard_ids:
                self._append(self.backend.tokens(heard_ids))
            self.finish_reply()
        except Exception:
            self.restore(start)
            raise

    def withdraw_user(self):
        """Discard an explicit turn whose reply has no acknowledged text."""
        if self._user_start is None:
            return False
        self.restore(self._user_start)
        return True
