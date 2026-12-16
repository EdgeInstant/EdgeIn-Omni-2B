"""Timing shared by microphone input, decisions and playback pacing."""

from dataclasses import dataclass

PREFILL_TOKENS = 128


@dataclass(frozen=True)
class Timing:
    sample_rate: int
    frame_ms: int
    state_frames: int
    piece_frames: int
    ring_capacity: int
    voice_lead_frames: int
    decode_blocks: tuple[int, ...]
    backchannel_onset_frames: int
    backchannel_interval: int
    input_queue: int
    output_queue: int
    playback_decision_lead_ms: int

    @property
    def history_block_tokens(self):
        # One HTTP prefill quantum per buffered codec frame, leaving one frame for refill.
        return PREFILL_TOKENS * max(1, self.voice_lead_frames - 1)

    @property
    def frame_samples(self):
        return self.sample_rate * self.frame_ms // 1000


@dataclass(frozen=True)
class RuntimeSettings:
    """Reply limit and acoustic decision parameters from the package."""

    max_new_tokens: int
    silence_probability: float
    onset_frames: int
    decision_interval: int
    seed: int
    max_speech_tokens: int
    playback_interval: int


@dataclass(frozen=True)
class CameraSettings:
    """Sampling limits for the camera stream, supplied by the duplex package."""

    fps: int
    max_pixels: int
    max_frames: int

    @property
    def pairs(self):
        """One temporal patch per two captures. A single-frame camera duplicates its frame."""
        return max(1, self.max_frames // 2)

    def __post_init__(self):
        if (type(self.fps) is not int or self.fps < 1
                or type(self.max_pixels) is not int or self.max_pixels < 1
                or type(self.max_frames) is not int or self.max_frames < 1):
            raise ValueError("Invalid camera sampling limits")
