"""Decision contract for the live action policy."""

from dataclasses import dataclass
from typing import Protocol


def decision_taps(token_ids, audio_pad_id):
    """Return the suffix, last audio pad and first audio pad of a candidate."""
    pads = [index for index, token in enumerate(token_ids[0].tolist()) if token == audio_pad_id]
    if not pads:
        raise ValueError("A decision candidate requires at least one audio pad")
    return -1, pads[-1], pads[0]


@dataclass(frozen=True)
class Candidate:
    suffix: object
    first_audio: object = None
    last_audio: object = None


@dataclass(frozen=True)
class Action:
    name: str
    probabilities: tuple[float, float, float]


class Decision(Protocol):
    """Read candidate and turn-onset activations from one session.

    Probability order is answer/listen/ignore at rest and yield/continue/ignore
    during playback. A policy can request layers at the suffix and audio taps.
    """

    layers: tuple[int, ...]

    trigger: float

    def evaluate(self, candidate: Candidate, observation, *, playing: bool) -> Action: ...
