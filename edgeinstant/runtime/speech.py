"""A Talker utterance and causal Codec state owned by one reply."""

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from weakref import ref

import numpy as np
import torch

from .cuda_execution import RoutedAttention, capture_cuda
from .speech_text import SpeechText


def _sample(logits, top_k, temperature, generator):
    scores = logits.float() / temperature
    if 0 < top_k < scores.shape[-1]:
        cutoff = scores.topk(top_k, dim=-1).values[..., -1:]
        scores = scores.masked_fill(scores < cutoff, -torch.inf)
    return torch.multinomial(scores.softmax(-1), 1, generator=generator).flatten()


class CodecFrames:
    """One CUDA graph over a workspace and independent causal state per reply."""

    def __init__(self, factory, model):
        self.factory, self.model = factory, model
        self._workspace = self._active = None

    def new_state(self):
        return self.factory(self.model)

    def warmup(self):
        device = self.model.pre_conv.conv.weight.device
        if device.type != "cuda" or self._workspace is not None:
            return
        with torch.cuda.device(device), RoutedAttention():
            workspace = self.new_state()
            workspace.captured[1] = workspace._graph(1)
            self._workspace = workspace

    def decode(self, state, codes):
        workspace = self._workspace
        if workspace is None:
            with RoutedAttention() if codes.is_cuda else nullcontext():
                return state._step(codes)
        active = None if self._active is None else self._active()
        if active is not state:
            captured = workspace._state()
            if active is not None:
                for target, source in zip(active._state(), captured, strict=True):
                    target.copy_(source)
            for target, source in zip(captured, state._state(), strict=True):
                target.copy_(source)
            self._active = ref(state)
        return workspace(codes)


class ResidualFrames:
    """Share the fixed codebook graph while each reply owns its sampling state."""

    def __init__(self, predictor, groups, *, capture=False):
        self.predictor, self.groups = predictor, groups
        self.capture = capture
        self._captured = None

    def warmup(self):
        weight = self.predictor.q0_embedding.weight
        if not self.capture or weight.device.type != "cuda" or self._captured is not None:
            return
        hidden = weight.new_zeros((1, self.predictor.q0_embedding.embedding_dim))
        q0 = torch.zeros(1, dtype=torch.long, device=weight.device)
        generator = torch.Generator(device=weight.device)
        predict = partial(self._predict, generator=generator)
        graph, output = capture_cuda(predict, (hidden, q0), generator=generator)
        self._captured = graph, hidden, q0, generator, output

    def __call__(self, hidden, q0, generator):
        if self._captured is None:
            return self._predict(hidden, q0, generator)
        graph, static_hidden, static_q0, graph_generator, output = self._captured
        static_hidden.copy_(hidden)
        static_q0.copy_(q0)
        graph_generator.set_state(generator.get_state())
        graph.replay()
        generator.set_state(graph_generator.get_state())
        return output.clone()

    def _predict(self, hidden, q0, generator):
        predictor = self.predictor
        inputs = torch.cat((hidden[:, None], predictor.q0_embedding(q0)[:, None]), dim=1)
        out = predictor.backbone(inputs_embeds=inputs, use_cache=True)
        codes = [q0]
        for index, group in enumerate(self.groups):
            row = out.last_hidden_state[:, -1]
            logits = [predictor.heads[code - 1](row) for code in group]
            if predictor.temperatures is None:
                new = [score.argmax(dim=-1) for score in logits]
            else:
                # Batch the independent codebook distributions within this group.
                draws = _sample(torch.cat(logits), predictor.top_k, predictor.temperatures[index], generator)
                new = list(draws.split(1))
            codes.extend(new)
            if index + 1 < len(self.groups):
                step = sum(predictor.code_embeddings[code - 1](draw) for code, draw in zip(group, new, strict=True))
                out = predictor.backbone(inputs_embeds=step[:, None], past_key_values=out.past_key_values, use_cache=True)
        return torch.stack(codes, dim=-1)


@dataclass(frozen=True)
class _CodeFrame:
    codes: torch.Tensor
    completed_tokens: int


@dataclass(frozen=True)
class SpeechFrame:
    pcm: np.ndarray
    completed_tokens: int


class SpeechStream:
    """Use release weights with per-reply features, RNG, KV, codes and waveform tails."""

    def __init__(self, components, seed):
        self.model = components.talker
        self._codec_frames = components.codec_frames
        self.codec = self._codec_frames.new_state()
        self._residual = components.residual_frames
        self.prefix = self.model.prefix
        self.generator = torch.Generator(device=self.prefix.device).manual_seed(seed)
        self.pending = deque()
        self.sampling = components.sampling
        self.frames = 0
        self.cache = None
        self.previous_codes = None
        self.seen_codes = set()
        self.input_ended = self.ended = self.text_end_consumed = False
        self.read_next = True
        self.read_tokens = self.completed_tokens = 0

    @property
    def can_advance(self):
        return not self.ended and (
            self.text_end_consumed or not self.read_next or bool(self.pending) or self.input_ended
        )

    def push(self, feature):
        if self.input_ended:
            raise RuntimeError("Talker input already ended")
        self.pending.append(feature)

    def end_input(self):
        self.input_ended = True

    def _text(self):
        model = self.model
        if self.text_end_consumed or not self.read_next:
            return model.tts_pad
        if self.pending:
            self.completed_tokens = self.read_tokens
            self.read_tokens += 1
            row = self.pending.popleft().to(model.text_embedding.proj.weight)
            return model.text_embedding.proj(row).unsqueeze(1)
        if not self.input_ended:
            return None
        self.text_end_consumed = True
        self.completed_tokens = self.read_tokens
        return model.tts_eos

    def advance_talker(self):
        if self.ended:
            return None
        if self.frames >= self.sampling.max_frames:
            raise RuntimeError("Talker reached its frame limit before EOS")
        text = self._text()
        if text is None:
            return None
        model = self.model
        if self.cache is None:
            inputs = torch.cat((self.prefix, model.codec_bos.view(1, 1, -1) + text), dim=1)
        else:
            inputs = model.history_features(self.previous_codes)[:, None] + text
        out = model.backbone(inputs_embeds=inputs, past_key_values=self.cache, use_cache=True)
        self.cache = out.past_key_values
        hidden = out.last_hidden_state[:, -1]
        read = model.read_head(hidden).float().reshape(())
        if model.read_sample:
            read_next = torch.rand((), device=read.device, generator=self.generator) < read.sigmoid()
        else:
            read_next = read > model.read_logit
        logits = torch.cat((model.q0_head(hidden), model.codec_eos_head(hidden)), dim=-1).float()
        penalty = self.sampling.repetition_penalty
        if self.seen_codes and penalty != 1:
            seen = sorted(self.seen_codes)
            values = logits[:, seen]
            logits[:, seen] = torch.where(values < 0, values * penalty, values / penalty)
        if not self.text_end_consumed:
            logits[:, model.eos_class] = -torch.inf
        q0 = _sample(logits, self.sampling.top_k, self.sampling.temperature, self.generator)
        code, read_bit = torch.stack((q0[0], read_next)).tolist()
        self.read_next = bool(read_bit)
        if code == model.eos_class:
            self.ended = True
            return None
        self.seen_codes.add(code)
        self.previous_codes = self._residual(hidden, q0, self.generator)
        self.frames += 1
        return _CodeFrame(self.previous_codes, self.completed_tokens)

    def advance_codec(self, frame):
        pcm = self._codec_frames.decode(self.codec, frame.codes.unsqueeze(1)).cpu().numpy()
        return SpeechFrame(pcm, frame.completed_tokens)


class ReplyVoice:
    """One reply's spoken text, PCM frames, and acknowledged display frontier."""

    def __init__(
        self, chat, stream_factory, *, sample_rate, samples_per_frame, timing, seed, normalizer,
        buffered=False,
    ):
        self._executor = chat.backend.executor
        self._stream_factory = stream_factory
        self._timing = timing
        self._seed = seed
        self._buffered = buffered
        self._speech = SpeechText(chat, normalizer, buffered=buffered)
        self._text_queue = deque()
        self._text_capacity = max(timing.decode_blocks)
        self._rows = []
        self._codes = None
        self._features_ended = False
        self._markers = deque()
        self._stream = None
        self._marked = self.heard_tokens = 0
        self.emitted = self.played = 0
        self.sample_rate = sample_rate
        self.samples_per_frame = samples_per_frame
        self.input_ended = self.done = False

    @property
    def text(self):
        return self._speech.text

    @property
    def heard_text(self):
        return self._speech.heard_text(self.heard_tokens, self.text)

    def queue_token(self, token, step, raw):
        """Queue one spoken token with the reply text decoded so far."""
        if self.input_ended or len(self._text_queue) >= self._text_capacity:
            raise RuntimeError("Text stage cannot accept another token")
        display = raw.rstrip("\ufffd")
        self._text_queue.append((display, token, step, raw != display))

    def _project(self):
        display, token, step, incomplete = self._text_queue.popleft()
        self._queue(self._speech.push(display, token, step, incomplete=incomplete))

    def _queue(self, rows):
        if self._stream is None:
            self._rows.extend(rows)
        else:
            for row in rows:
                self._stream.push(row)

    def end_input(self):
        self.input_ended = True

    def _start_stream(self):
        if self._buffered and not self.input_ended:
            return
        self._stream = self._executor.run("talker_start", self._stream_factory, self._seed)
        self._queue(self._rows)
        self._rows.clear()

    def frames(self):
        """Drain the currently runnable speech stages from a synchronous consumer."""
        while True:
            progressed, frame = self.advance_stage()
            if frame is not None:
                yield frame["pcm"]
            if not progressed:
                return

    def advance_stage(self):
        """Run one stage, furthest downstream first, so input and ACKs can interleave."""
        if self.done:
            return False, None
        if self._codes is not None:
            frame = self._executor.run("codec_frame", self._stream.advance_codec, self._codes)
            self._codes = None
            return True, self._publish(frame)
        if self._stream is None and self._rows:
            self._start_stream()
        if self._stream is not None:
            if self._features_ended and not self._stream.input_ended:
                self._stream.end_input()
            if self._stream.can_advance:
                self._codes = self._executor.run("talker_frame", self._stream.advance_talker)
                self.done = self._stream.ended
                return True, None
        if self._text_queue:
            self._project()
            return True, None
        if self.input_ended and not self._features_ended:
            self._queue(self._speech.finish())
            self._features_ended = True
            return True, None
        self.done = self._stream is None and self._features_ended
        return False, None

    def _publish(self, frame):
        first = self.emitted
        self.emitted += len(frame.pcm)
        if frame.completed_tokens > self._marked:
            self._markers.append((self.emitted, frame.completed_tokens))
            self._marked = frame.completed_tokens
        return dict(pcm=frame.pcm, rate=self.sample_rate, sample_start=first, sample_end=self.emitted,
                    completed_tokens=frame.completed_tokens)

    def acknowledge(self, end):
        """Mark samples up to end as heard; the session checks the range against what was emitted."""
        advanced = end > self.played
        self.played = end
        while self._markers and self._markers[0][0] <= end:
            _, self.heard_tokens = self._markers.popleft()
        return advanced
