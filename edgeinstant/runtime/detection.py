"""Windowed acoustic state and its microphone clock."""

from collections import deque
from dataclasses import dataclass

from .audio_ring import MicrophoneRing


SILENCE, SPEAKING, END, _, INTERRUPT = range(5)


@dataclass(frozen=True)
class StateReading:
    probabilities: tuple[float, ...]
    backchannel: float
    english: float

    @property
    def state(self):
        return max(range(len(self.probabilities)), key=self.probabilities.__getitem__)

    @property
    def speaking(self):
        return self.state in (SPEAKING, INTERRUPT)

    @property
    def endpoint(self):
        return self.probabilities[SILENCE] + self.probabilities[END]


@dataclass(frozen=True)
class Observation:
    frame: int
    audible: bool
    recent: tuple[StateReading, ...]
    silence: int
    since_play: int

    @property
    def current(self):
        return self.recent[0]

    def held(self, *, playing):
        previous, current = self.recent[1], self.current
        if playing:
            # One frame over the playback trigger is enough; the decision head confirms the interruption.
            return current.probabilities[INTERRUPT]
        return min(previous.endpoint, current.endpoint)


class TurnDetector:
    """Compute one acoustic readout per microphone frame from bounded storage."""

    def __init__(self, read_state, timing, settings, *, since_playing):
        self.ring = MicrophoneRing(timing.ring_capacity, timing=timing)
        self.timing = timing
        self.settings = settings
        self.read_state = read_state
        self.since_playing = since_playing
        self.flags = deque([0] * timing.state_frames, maxlen=timing.state_frames)
        self.recent = deque(maxlen=2)
        self.last_play = None
        self.silence = 0
        self.played_since_frame = False

    def acknowledge(self):
        self.played_since_frame = True

    def feed(self, frame, playing):
        index = self.ring.append(frame)
        end = index + 1
        audible = self.played_since_frame if playing is None else bool(playing)
        self.played_since_frame = False
        self.flags.append(int(audible))
        if audible:
            self.last_play = end
        gap = 0 if self.last_play is None else end - self.last_play
        since = self.since_playing if audible else gap if gap < self.since_playing else 0
        reading = self.read_state(self.ring.state_window(), audible, tuple(self.flags), since)
        self.recent.appendleft(reading)
        self.silence = self.silence + 1 if reading.endpoint >= self.settings.silence_probability else 0
        since_play = self.since_playing - 1 if self.last_play is None else gap
        return Observation(index, audible, tuple(self.recent), self.silence, since_play)
