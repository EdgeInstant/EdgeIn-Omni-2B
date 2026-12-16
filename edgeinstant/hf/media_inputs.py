"""Read media and assemble batched audio features."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import WhisperFeatureExtractor
from transformers.image_utils import load_image

from .media_tokens import audio_block

RATE = 16000
MEDIA_PROTOCOLS = "file,pipe"
AV_CONTAINERS = "aac,aiff,avi,flac,flv,matroska,mov,mp3,mpeg,mpegts,ogg,wav"


def media_window(part, duration):
    start, end = part.get("start_s", 0.0), part.get("end_s", duration)
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in (start, end, duration)):
        raise ValueError("Media interval must be finite numeric seconds")
    if not 0 <= start < end <= duration:
        raise ValueError("Expected 0 <= start_s < end_s <= media duration")
    return float(start), float(end)


def mel_token_count(frames):
    chunks, tail = divmod(int(frames), 100)
    return 13 * chunks + (tail + 7) // 8


def _sample_window(part, count, rate):
    start, end = media_window(part, count / rate)
    return int(start * rate), int(end * rate) if "end_s" in part else count


def _load_container(path):
    import av

    with av.open(path, mode="r", options={
        "protocol_whitelist": MEDIA_PROTOCOLS, "format_whitelist": AV_CONTAINERS,
    }) as container:
        if len(container.streams.audio) != 1:
            raise ValueError("Expected exactly one audio stream")
        stream = container.streams.audio[0]
        stream.codec_context.thread_count = 1
        rate = stream.rate
        resample = av.AudioResampler(format="fltp", layout=stream.codec_context.layout, rate=rate)
        frames = []
        for frame in container.decode(stream):
            if frame.sample_rate != rate or frame.layout != stream.codec_context.layout:
                raise ValueError("Audio rate or channel layout changed during decoding")
            frames.extend(resample.resample(frame))
        frames.extend(resample.resample(None))
        return np.concatenate([frame.to_ndarray().T for frame in frames]), rate


def _read_pcm(path, part):
    if Path(path).suffix.lower() == ".npy":
        wave = np.load(path, mmap_mode="r", allow_pickle=False)
        if wave.ndim != 1 or wave.dtype not in (np.float32, np.float64, np.int16):
            raise ValueError("NPY audio must be mono float32, float64 or int16")
        rate = part.get("sampling_rate")
        if type(rate) is not int or rate <= 0:
            raise ValueError("NPY audio requires an explicit sampling_rate")
        start, stop = _sample_window(part, len(wave), rate)
        pcm = np.asarray(wave[start:stop], dtype=np.float32)
        return pcm / 32768.0 if wave.dtype == np.int16 else pcm, rate
    import soundfile as sf

    try:
        source = sf.SoundFile(path)
    except sf.LibsndfileError:
        pcm, rate = _load_container(path)
        start, stop = _sample_window(part, len(pcm), rate)
        return pcm[start:stop].mean(axis=1, dtype=np.float32), rate
    with source:
        rate = source.samplerate
        start, stop = _sample_window(part, len(source), rate)
        source.seek(start)
        return source.read(stop - start, dtype="float32", always_2d=True).mean(axis=1), rate


def load_audio(value, *, options: dict | None = None) -> np.ndarray:
    """Read mono PCM, averaging file channels and rejecting ambiguous PCM arrays."""
    options = options or {}
    if isinstance(value, (str, Path)):
        wave, source_rate = _read_pcm(value, options)
    else:
        wave = np.asarray(value)
        if wave.ndim != 1:
            raise ValueError("Expected one mono waveform. Mix stereo arrays to mono before processing.")
        source_rate = options.get("sampling_rate", RATE)
        if type(source_rate) is not int or source_rate <= 0:
            raise ValueError("sampling_rate must be a positive integer")
        start, stop = _sample_window(options, len(wave), source_rate)
        pcm = np.asarray(wave[start:stop], dtype=np.float32)
        wave = pcm / 32768.0 if wave.dtype == np.int16 else pcm
    if not len(wave) or not np.isfinite(wave).all():
        raise ValueError("Audio must contain nonempty finite mono PCM")
    if source_rate != RATE:
        from scipy.signal import resample_poly

        divisor = math.gcd(source_rate, RATE)
        wave = resample_poly(wave, RATE // divisor, source_rate // divisor)
    return np.ascontiguousarray(wave, dtype=np.float32)


class RunningWhisper(WhisperFeatureExtractor):
    """Apply the log-mel floor with the prefix peak through each one-second block."""

    def _torch_extract_fbank_features(self, waveform, device="cpu"):
        if self.dither:
            raise ValueError("Running mel floor requires zero dither")
        wave = torch.from_numpy(np.asarray(waveform)).to(device, torch.float32)
        window = torch.hann_window(self.n_fft, device=device)
        stft = torch.stft(wave, self.n_fft, self.hop_length, window=window, return_complex=True)
        filters = torch.from_numpy(self.mel_filters).to(device, torch.float32)
        power = stft[..., :-1].abs() ** 2
        spec = torch.clamp(filters.T @ power, min=1e-10).log10()
        frames = spec.shape[-1]
        block_size = self.sampling_rate // self.hop_length
        blocks = (frames + block_size - 1) // block_size
        peak = torch.nn.functional.pad(spec.amax(dim=-2), (0, blocks * block_size - frames), value=-1e9)
        peak = peak.unflatten(-1, (blocks, block_size)).amax(-1).cummax(-1).values
        floor = peak.repeat_interleave(block_size, dim=-1)[..., None, :frames] - 8.0
        return ((torch.maximum(spec, floor) + 4.0) / 4.0).cpu().numpy()


@dataclass
class AudioClip:
    waveform: np.ndarray
    features: torch.Tensor
    mask: torch.Tensor
    hop_length: int

    @property
    def samples(self):
        return len(self.waveform)

    @staticmethod
    def token_count(frames: int) -> int:
        return mel_token_count(frames)

    @property
    def n_tokens(self) -> int:
        return self.token_count(int(self.mask.sum()))

    def tokens_through(self, samples):
        return self.token_count(min(int(self.mask.sum()), round(samples / self.hop_length)))

    def block(self, count: int | None = None) -> str:
        return audio_block(self.n_tokens if count is None else count)


def extract_audio(extractor: WhisperFeatureExtractor, waves: list[np.ndarray]) -> list[AudioClip]:
    if not waves:
        return []
    hop = extractor.hop_length
    aligned = (max(map(len, waves)) + hop - 1) // hop * hop
    context = (aligned + extractor.n_fft + hop - 1) // hop * hop
    result = extractor(
        waves,
        sampling_rate=RATE,
        padding="max_length",
        max_length=min(max(extractor.n_samples, aligned), context),
        truncation=False,
        return_attention_mask=True,
        return_tensors="pt",
    )
    return [
        AudioClip(wave, result["input_features"][i : i + 1], result["attention_mask"][i : i + 1], hop)
        for i, wave in enumerate(waves)
    ]


def join_audio(clips: list[AudioClip]) -> dict[str, torch.Tensor]:
    if not clips:
        return {}
    width = max(clip.features.shape[-1] for clip in clips)
    return {
        name: torch.cat([torch.nn.functional.pad(value, (0, width - value.shape[-1])) for value in values])
        for name, values in (
            ("input_features", [clip.features for clip in clips]),
            ("feature_attention_mask", [clip.mask for clip in clips]),
        )
    }


def rgb_image(value):
    if isinstance(value, np.ndarray) or torch.is_tensor(value):
        return value
    return load_image(str(value) if isinstance(value, Path) else value)
