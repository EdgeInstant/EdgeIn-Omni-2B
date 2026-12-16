"""Decode sampled video frames with their actual presentation timestamps."""

import json
import math
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen3VLVideoProcessor

from .media_inputs import AV_CONTAINERS, MEDIA_PROTOCOLS, RATE, AudioClip, media_window, mel_token_count
from .media_tokens import VIDEO, audio_block

VIDEO_MIN_PIXELS = 1024
# camera_stream_v1 retains complete two-second groups in the final eight seconds.
CAMERA_GROUP_SECONDS = 2
CAMERA_HISTORY_SECONDS = 8
_LOCAL_INPUT = ("-protocol_whitelist", MEDIA_PROTOCOLS, "-format_whitelist", AV_CONTAINERS)


@dataclass(frozen=True)
class VideoReader:
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    decode_timeout: int = 300
    threads: int = 1

    def read(
        self, path: str | Path, *, fps: float, num_frames: int | None, max_frames: int | None,
        max_pixels: int, start_s: float = 0.0, end_s: float | None = None,
        expected_duration: float | None = None, interleave: bool = False,
    ) -> tuple[np.ndarray, dict, list[float]]:
        probe = _selection_probe(_window_probe(self, path, start_s, end_s), path)
        header = probe["format"]
        duration = float(header["duration"])
        sample_duration = duration if expected_duration is None else expected_duration
        start, stop = media_window(
            {"start_s": start_s, "end_s": sample_duration if end_s is None else end_s}, sample_duration
        )
        count = max(2, math.ceil((stop - start) * fps)) if num_frames is None else num_frames
        if max_frames is not None:
            count = min(count, max_frames)
        metadata, timestamps, indices, pts, interval = _frame_plan(
            probe, path, count, max_pixels, start_s, end_s
        )
        if expected_duration is not None:
            tolerance = max(0.25, 1 / metadata["fps"]) if interleave else max(1.0, metadata["duration"] * 0.025)
            if abs(duration - expected_duration) > tolerance:
                raise ValueError("Declared video duration differs from the decoded video")
        if interleave and timestamps[0] < -0.05:
            raise ValueError("Audio and video must share the same time origin")
        frames = _decode(self, path, (metadata["height"], metadata["width"]), indices, pts, interval)
        return frames, metadata, timestamps

    def probe(self, path: str | Path) -> dict:
        return _ffprobe(
            self, path, *_STREAMS, "-show_frames", "-show_entries", _FRAME_TIMESTAMPS, threads=self.threads
        )


def _balanced_sum(terms):
    if not terms:
        raise ValueError("Frame selection requires at least one index")
    while len(terms) > 1:
        terms = [
            "(" + terms[i] + "+" + terms[i + 1] + ")" if i + 1 < len(terms) else terms[i]
            for i in range(0, len(terms), 2)
        ]
    return terms[0]


_STREAMS = ("-show_streams", "-show_format")
_FRAME_TIMESTAMPS = "frame=best_effort_timestamp_time"


def _ffprobe(reader, path, *options, threads=1):
    command = [reader.ffprobe, "-v", "error", "-threads", str(threads), "-select_streams", "v:0"]
    result = subprocess.run(
        [*command, *options, "-of", "json", *_LOCAL_INPUT, str(path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=reader.decode_timeout,
    )
    return json.loads(result.stdout)


def _window_probe(reader, path, start_s, end_s):
    if start_s == 0 and end_s is None:
        return reader.probe(path)
    # Probe only from the preceding keyframe for a subclip. A full frame probe
    # would decode the entire source on a cold cache.
    header = _ffprobe(reader, path, *_STREAMS)
    duration = float(header["format"]["duration"])
    window = dict(start_s=start_s) if end_s is None else dict(start_s=start_s, end_s=end_s)
    start, stop = media_window(window, duration)
    if start == 0 and stop == duration:
        return reader.probe(path)
    origin = float(header["format"].get("start_time", header["streams"][0].get("start_time", 0)))
    probe = _ffprobe(
        reader,
        path,
        "-read_intervals",
        f"{origin + start}%{origin + stop}",
        "-show_frames",
        "-show_entries",
        _FRAME_TIMESTAMPS,
        threads=reader.threads,
    )
    return dict(header, frames=probe["frames"])


def _selection_probe(probe, path):
    streams, records = probe.get("streams", []), probe.get("frames", [])
    if not streams or not records or any("best_effort_timestamp_time" not in f for f in records):
        raise ValueError(f"Video must have decoded frames and presentation timestamps: {path}")
    stream = streams[0]
    header = probe.get("format", {})
    return dict(
        stream={
            key: stream[key] for key in ("width", "height", "avg_frame_rate", "start_time") if key in stream
        },
        format={key: header[key] for key in ("start_time", "duration") if key in header},
        pts=[float(record["best_effort_timestamp_time"]) for record in records],
    )


def _frame_plan(probe, path, num_frames, max_pixels, start_s, end_s):
    stream = probe["stream"]
    header = probe["format"]
    pts = np.asarray(probe["pts"], dtype=np.float64)
    if not np.isfinite(pts).all() or (np.diff(pts) < 0).any():
        raise ValueError("Video timestamps must be finite and ordered")
    origin = float(header.get("start_time", stream.get("start_time", pts[0])))
    start_s = float(start_s)
    declared_duration = float(header.get("duration", max(pts[-1] - origin, 0.0)))
    end_s = declared_duration if end_s is None else float(end_s)
    if (
        not math.isfinite(start_s)
        or not math.isfinite(end_s)
        or not 0 <= start_s < end_s <= declared_duration
    ):
        raise ValueError("Invalid source video interval")
    windowed = start_s > 0 or end_s < declared_duration
    available = (
        np.flatnonzero((pts - origin >= start_s) & (pts - origin < end_s))
        if windowed
        else np.arange(len(pts))
    )
    if not len(available):
        raise ValueError("Source video interval contains no decoded frames")
    indices = available[select_frames(pts[available], int(num_frames))]
    height, width = int(stream["height"]), int(stream["width"])
    scale = min(1.0, math.sqrt(float(max_pixels) / (height * width)))
    decode_h, decode_w = max(32, int(height * scale)), max(32, int(width * scale))
    interval = (start_s, end_s) if windowed else None
    numerator, denominator = stream.get("avg_frame_rate", "0/1").split("/")
    fps = float(numerator) / float(denominator) if float(denominator) else 0.0
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Video requires a valid frame rate for native metadata")
    timestamps = (pts[indices] - origin - start_s).tolist()
    metadata = {
        "total_num_frames": len(pts),
        "fps": fps,
        "frames_indices": indices.tolist(),
        "height": decode_h,
        "width": decode_w,
        "duration": end_s - start_s,
    }
    if windowed:
        metadata.update(source_duration=declared_duration, start_s=start_s, end_s=end_s)
    return metadata, timestamps, indices, pts, interval


@lru_cache(maxsize=None)
def _keep_every_frame(ffmpeg):
    """Return the option that stops ffmpeg from repeating or dropping frames. Version 5.1 renamed -vsync to -fps_mode."""
    options = subprocess.run([ffmpeg, "-hide_banner", "-h", "long"], capture_output=True, text=True, timeout=30).stdout
    return ("-fps_mode" if "-fps_mode" in options else "-vsync", "passthrough")


def _decode(reader, path, size, indices, pts, interval):
    decode_h, decode_w = size
    seek = []
    if interval is not None:
        start_s, end_s = interval
        # Input seek discards the earlier keyframe prefix. Preserve source
        # timestamps to avoid rounding the seek point onto the stream timebase.
        seek = ["-copyts", "-ss", str(start_s), "-t", str(end_s - start_s)]
        select = _balanced_sum([f"between(t\\,{t - 1e-6:.9f}\\,{t + 1e-6:.9f})" for t in pts[indices]])
    else:
        select = _balanced_sum([f"eq(n\\,{int(index)})" for index in indices])
    command = [reader.ffmpeg, "-nostdin", "-v", "error", "-threads", str(reader.threads)]
    command += ["-filter_threads", "1", "-noautorotate", *seek, *_LOCAL_INPUT, "-i", str(path)]
    command += ["-vf", f"select={select},scale={decode_w}:{decode_h}", *_keep_every_frame(reader.ffmpeg)]
    command += ["-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    decoded = subprocess.run(
        command,
        check=True,
        capture_output=True,
        timeout=reader.decode_timeout,
    )
    expected = len(indices) * decode_h * decode_w * 3
    if len(decoded.stdout) != expected:
        raise ValueError(f"Decoded frame bytes differ: {len(decoded.stdout)} != {expected}")
    return np.frombuffer(decoded.stdout, np.uint8).reshape(len(indices), decode_h, decode_w, 3).copy()


def select_frames(pts: np.ndarray, count: int) -> np.ndarray:
    """Sample uniformly in time, taking the earliest frame in a tie."""
    targets = np.linspace(pts[0], pts[-1], min(count, len(pts)))
    right = np.searchsorted(pts, targets).clip(0, len(pts) - 1)
    left = (right - 1).clip(0)
    closest = np.where(targets - pts[left] <= pts[right] - targets, left, right)
    return np.unique(np.searchsorted(pts, pts[closest]))


def video_inputs(
    processor: Qwen3VLVideoProcessor, frames: np.ndarray, metadata: dict,
    max_pixels: int, min_pixels: int, *, pad_frames: bool = False,
) -> dict[str, torch.Tensor]:
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3 or not len(frames):
        raise ValueError("Expected nonempty uint8 video frames in THWC order")
    patch = processor.temporal_patch_size
    padded = math.ceil(len(frames) / patch) * patch
    if pad_frames and padded != len(frames):
        # The processor uses its input frame count when scaling to the pixel budget.
        frames = np.concatenate((frames, np.repeat(frames[-1:], padded - len(frames), axis=0)))
    native = {
        "total_num_frames": metadata.get("total_num_frames", len(frames)),
        "fps": metadata["fps"],
        "frames_indices": metadata.get("frames_indices", list(range(len(frames)))),
        "height": frames.shape[1],
        "width": frames.shape[2],
        "duration": metadata["duration"],
    }
    video = processor(
        videos=[frames],
        video_metadata=[native],
        do_sample_frames=False,
        size={"shortest_edge": min_pixels * padded, "longest_edge": max_pixels * padded},
        return_tensors="pt",
    )
    return {key: video[key] for key in ("pixel_values_videos", "video_grid_thw")}


def video_token_block(timestamp, slots):
    return f"<{timestamp:.1f} seconds>" + VIDEO.replace("<|video_pad|>", "<|video_pad|>" * slots)


def video_blocks(
    processor: Qwen3VLVideoProcessor, frames: np.ndarray, metadata: dict,
    pts: list[float], max_pixels: int, min_pixels: int, *, pad_frames: bool = False,
) -> tuple[dict[str, torch.Tensor], list[str], list[float]]:
    if len(pts) != len(frames) or not np.isfinite(pts).all() or np.any(np.diff(pts) <= 0):
        raise ValueError("Expected strictly increasing PTS in seconds, one per sampled frame")
    video = video_inputs(processor, frames, metadata, max_pixels, min_pixels, pad_frames=pad_frames)
    patch = processor.temporal_patch_size
    padded_pts = pts + [pts[-1]] * (-len(pts) % patch)
    times = [(padded_pts[i] + padded_pts[i + patch - 1]) / 2 for i in range(0, len(padded_pts), patch)]
    temporal, height, width = video["video_grid_thw"][0].tolist()
    if temporal != len(times):
        raise ValueError("Video temporal blocks do not match presentation timestamps")
    slots = height * width // processor.merge_size**2
    return video, [video_token_block(timestamp, slots) for timestamp in times], times


@dataclass(frozen=True)
class CameraAudio:
    """Exact microphone intervals and token counts from separately encoded audio pieces."""

    piece_sizes: tuple[int, ...]
    piece_tokens: tuple[int, ...]
    hop_length: int
    clips: tuple[AudioClip, ...] = ()

    @property
    def samples(self):
        return sum(self.piece_sizes)

    @property
    def n_tokens(self):
        return sum(self.piece_tokens)

    def tokens_through(self, samples):
        total = 0
        for size, count in zip(self.piece_sizes, self.piece_tokens, strict=True):
            if samples < size:
                return total + min(count, mel_token_count(round(samples / self.hop_length)))
            samples -= size
            total += count
        return total


def camera_history_start(duration):
    groups = math.ceil(max(0.0, duration - CAMERA_HISTORY_SECONDS) / CAMERA_GROUP_SECONDS)
    return groups * CAMERA_GROUP_SECONDS


def timeline_sections(blocks: list[str], times: list[float], clip: AudioClip | CameraAudio) -> list[str]:
    stop = clip.samples / RATE
    group_s = CAMERA_GROUP_SECONDS
    partitions = math.ceil(stop / group_s)
    if times:
        partitions = max(math.floor(max(0.0, times[-1]) / group_s) + 1, partitions)
    groups = [[] for _ in range(partitions)]
    for block, timestamp in zip(blocks, times, strict=True):
        groups[math.floor(max(0.0, timestamp) / group_s)].append(block)
    sections, previous = [], 0
    for i, group in enumerate(groups):
        begin, end = i * group_s, (i + 1) * group_s
        sections.extend(group)
        cumulative = clip.tokens_through(end * RATE)
        if cumulative > previous:
            sections.append(f"Audio [{begin:.3f}, {min(end, stop):.3f}) seconds:\n" + audio_block(cumulative - previous))
        previous = cumulative
    if previous != clip.n_tokens or previous < 1:
        raise ValueError("Interleaved slots must cover the complete audio sequence")
    return sections
