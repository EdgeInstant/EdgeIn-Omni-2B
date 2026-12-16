"""Project the display track onto speakable features and preserve ACK positions."""

from collections import deque
from dataclasses import dataclass

import regex
import torch

from .text_normalization import SpeechSpan


def rms_normalize(values):
    values = values.float()
    return values * values.square().mean(dim=-1, keepdim=True).add(1e-6).rsqrt()


def main_talker_features(step, layers):
    """Read the Talker's configured layer rows at one reply position."""
    rows = torch.stack([step.read_hidden(layer) for layer in layers], dim=-2)
    return rms_normalize(rows).flatten(start_dim=-2).to(rows.dtype)


# Keep punctuation for phrasing and keep symbols with a lexical reading (such
# as currency, percent, math, and identifiers). Drop pictographs and formatting.
_SILENT = regex.compile(
    r"[0-9#*][\ufe0e\ufe0f]?\u20e3|"
    r"(?![©®™↔↕])\p{Extended_Pictographic}|\p{Emoji_Presentation}|"
    r"[\u200b\u200d\u2060\ufeff\ufe0e\ufe0f\u20e3\U000e0020-\U000e007f•▪▫‣`]"
)
_KEYCAP_PREFIX = regex.compile(r"[0-9#*][\ufe0e\ufe0f]?\Z")


def _speech_spans(text, start):
    spans = []
    offset = 0
    for match in _SILENT.finditer(text):
        if match.start() > offset:
            spans.append(SpeechSpan(text[offset:match.start()], start + offset, start + match.start()))
        spans.append(SpeechSpan("", start + match.start(), start + match.end(), True))
        offset = match.end()
    if offset < len(text):
        spans.append(SpeechSpan(text[offset:], start + offset, start + len(text)))
    return spans


class _SymbolFilter:
    def __init__(self):
        self._pending = ""
        self._offset = 0

    def push(self, text):
        # Hold back a digit, # or * that the next token can still turn into a keycap.
        self._pending += text
        tail = _KEYCAP_PREFIX.search(self._pending)
        return self._emit(len(self._pending) if tail is None else tail.start())

    def finish(self):
        return self._emit(len(self._pending))

    def _emit(self, end):
        text, self._pending = self._pending[:end], self._pending[end:]
        start, self._offset = self._offset, self._offset + end
        return _speech_spans(text, start)


@dataclass
class _Source:
    start: int
    end: int
    rows: list


class SpeechText:
    """Turn-local speech features and a completed-row to original-text map."""

    def __init__(self, chat, normalizer, *, buffered=False):
        self._chat = chat
        self._tokenizer = chat.processor.tokenizer
        self._layers = chat.backend.feature_layers
        self._symbols = _SymbolFilter()
        self._normalizer = normalizer
        self._buffered = buffered
        self._source = deque()
        self._pending_span = None
        self._incomplete = []
        self._received = 0
        self._ends = [0]
        self.text = ""

    def _feature(self, token, step):
        return main_talker_features(step, self._layers)

    def heard_text(self, completed_rows, display):
        return display[:self._ends[completed_rows]]

    def push(self, display, token_id, step, *, incomplete=False):
        if display[:self._received] != self.text[:self._received]:
            raise ValueError("Display decoder revised a finalized character")
        row = self._chat.backend.executor.run("talker_features", self._feature, token_id, step)
        self._incomplete.append(row)
        self.text = display
        if incomplete:
            return []
        return self._features(self._normalize(self._symbols.push(self._accept_visible())))

    def finish(self):
        spans = self._symbols.push(self._accept_visible()) + self._symbols.finish()
        return self._features(self._normalize(spans, final=True))

    def _accept_visible(self):
        end = len(self.text)
        if end == self._received:
            return ""
        start, self._received = self._received, end
        self._source.append(_Source(start, end, self._incomplete))
        self._incomplete = []
        return self.text[start:end]

    def _normalize(self, spans, *, final=False):
        # Invisible separators preserve display character offsets while keeping
        # keycap digits out of the numeric normalizer.
        text = "".join(span.text or "\u200b" * (span.end - span.start) for span in spans)
        normalized = self._normalizer.push(text, token_boundary=not self._buffered)
        if final:
            normalized.extend(self._normalizer.finish())
        output = []
        for span in normalized:
            if span.changed:
                output.append(span)
            else:
                output.extend(_speech_spans(span.text, span.start))
        return output

    def _features(self, spans):
        if self._pending_span is not None and spans:
            pending, self._pending_span = self._pending_span, None
            if spans[0].changed:
                spans.insert(0, pending)
            else:
                first = spans[0]
                spans[0] = SpeechSpan(pending.text + first.text, pending.start, first.end)
        items, branch_ids = [], []
        for span in spans:
            if span.changed:
                if span.text:
                    items.append((self._encode(span.text, branch_ids), span.end))
                while self._source and self._source[0].end <= span.end:
                    self._source.popleft()
                continue
            # The unchanged prefix may end inside a raw token that also
            # contains a rewritten number. Reuse a row only if its full text
            # fits inside this unchanged span.
            start = span.start
            while start < span.end:
                source = self._source[0]
                end = min(source.end, span.end)
                if start == source.start and end == source.end:
                    items.append((source.rows, end))
                elif (start == source.start and span is spans[-1]
                      and self.text[end].isascii() and self.text[end].isalpha()):
                    # Address lookahead can end inside an otherwise unchanged source token.
                    # Resolve its remainder before deciding to recompute the row.
                    self._pending_span = SpeechSpan(span.text[start - span.start:], start, end)
                else:
                    part = span.text[start - span.start:end - span.start]
                    items.append((self._encode(part, branch_ids), end))
                if end == source.end:
                    self._source.popleft()
                start = end
        if not items:
            return []
        branch = iter(self._branch(branch_ids)) if branch_ids else iter(())
        rows = []
        for source, end in items:
            features = [next(branch) for _ in range(source)] if isinstance(source, int) else source
            if not features:
                raise ValueError("A nonempty speech fragment encoded to zero tokens")
            self._ends.extend([self._ends[-1]] * (len(features) - 1))
            self._ends.append(end)
            rows.extend(features)
        return rows

    def _encode(self, text, branch_ids):
        ids = self._tokenizer.encode(text, add_special_tokens=False)
        branch_ids.extend(ids)
        return len(ids)

    def _branch(self, ids):
        backend = self._chat.backend

        def append_then_restore():
            # Fork at the live tip. Only the replacement rows are appended.
            # The live snapshot owns all restoration, even when a tap raises.
            live = backend.snapshot()
            try:
                step = backend.prefill(backend.tokens(ids), layers=self._layers, skip_logits=True)
                rows = []
                for index, token in enumerate(ids):
                    capture = step.select((index,))
                    rows.append(self._feature(token, capture))
                return rows
            finally:
                backend.restore(live)

        return backend.executor.run("normalized_talker_features", append_then_restore)

