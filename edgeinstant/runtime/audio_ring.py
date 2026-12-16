"""Bounded frame buffer with explicit ownership transfer to the history."""

import numpy as np

from .backend import InvalidInput
from .timing import Timing


class MicrophoneRing:
    def __init__(self, capacity_frames, *, timing: Timing):
        self.frame_samples = timing.frame_samples
        self.state_frames = timing.state_frames
        if capacity_frames < self.state_frames:
            raise ValueError("The microphone buffer must hold the full state window")
        self._frames = np.empty((capacity_frames, self.frame_samples), dtype=np.float32)
        self.first = self.end = 0

    def append(self, frame):
        try:
            frame = np.asarray(frame, dtype=np.float32)
        except (ValueError, TypeError) as error:
            raise InvalidInput("Expected PCM samples") from error
        if frame.shape != (self.frame_samples,):
            raise InvalidInput(f"Expected a mono frame with {self.frame_samples} samples")
        if self.end - self.first == len(self._frames):
            raise BufferError(f"Microphone ring is full at absolute frame {self.end}")
        number = self.end
        self._frames[number % len(self._frames)] = frame
        self.end += 1
        return number

    def read(self, first, end):
        if not self.first <= first <= end <= self.end:
            raise IndexError(f"Frame range [{first}, {end}) is outside [{self.first}, {self.end})")
        return self._frames[np.arange(first, end) % len(self._frames)].reshape(-1)

    def release_before(self, frame):
        """After saving older audio, release frames outside the state-head window."""
        if not self.first <= frame <= max(0, self.end - self.state_frames):
            raise IndexError("Cannot release frames still needed by a state-head window")
        self.first = frame

    def state_window(self):
        first = max(0, self.end - self.state_frames)
        window = self.read(first, self.end)
        padding = self.state_frames * self.frame_samples - window.size
        return np.pad(window, (padding, 0)) if padding else window


def pcm16(pcm):
    return np.rint(np.clip(pcm, -1, 32767 / 32768) * 32768).astype("<i2").tobytes()
