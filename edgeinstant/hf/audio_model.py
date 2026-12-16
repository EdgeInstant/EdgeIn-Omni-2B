import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    _get_feat_extract_output_lengths,
    chunk_and_pad_features,
    get_audio_cu_seqlens,
    get_valid_indices,
)

# Optional audio encoder config keys (omni-thinker 14dedfe). Without them the tower keeps its non-overlapping windows.
BLOCK_KEYS = ("block_seconds", "block_left_seconds", "block_right_seconds")
_MEL_FRAMES_PER_SECOND = 100  # 16 kHz audio with a 10 ms mel hop.


class AudioProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        middle = config["intermediate_size"]
        self.norm = nn.LayerNorm(config["norm_size"])
        self.proj = nn.Linear(config["input_size"], middle)
        self.proj2 = nn.Linear(middle, config["output_size"])
        self.out_scale = nn.Parameter(torch.ones(()))

    def forward(self, audio):
        return self.proj2(F.gelu(self.proj(self.norm(audio.to(self.norm.weight.dtype))))) * self.out_scale


def _block_frames(value, key, chunk, *, whole):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Audio {key} must be a nonnegative number of seconds")
    frames = round(value * _MEL_FRAMES_PER_SECOND)
    if abs(value * _MEL_FRAMES_PER_SECOND - frames) > 1e-6:
        raise ValueError(f"Audio {key} must be a multiple of 10 ms")
    if whole and frames % chunk:
        # Convolution chunks restart every chunk frames, so only whole chunks keep their alignment.
        raise ValueError(f"Audio {key} must be whole seconds ({chunk}-frame convolution chunks)")
    return frames


def audio_blocks(config):
    """Return the (block, left, right) mel-frame context of an audio encoder config, or None when unset.

    Each recording is split from its first frame into blocks. A block is encoded with its left and right context as
    one bidirectional sequence, and only the block's own outputs are kept. Other block_* keys are rejected: a key
    this code does not know would otherwise be ignored and the audio encoded differently from training.
    """
    unknown = sorted(key for key in vars(config) if key.startswith("block") and key not in BLOCK_KEYS)
    if unknown:
        raise ValueError(f"Unsupported audio encoder keys {unknown}; this code knows {list(BLOCK_KEYS)}")
    block, left, right = (getattr(config, key, None) for key in BLOCK_KEYS)
    if block is None and left is None and right is None:
        return None
    if block is None:
        raise ValueError("Audio block context requires block_seconds")
    chunk = 2 * config.n_window
    frames = (
        _block_frames(block, "block_seconds", chunk, whole=True),
        _block_frames(left or 0, "block_left_seconds", chunk, whole=True),
        _block_frames(right or 0, "block_right_seconds", chunk, whole=False),
    )
    if not frames[0]:
        raise ValueError("Audio block_seconds must be positive")
    return frames


def _tower(tower, pieces, lengths, offsets=None):
    weight = next(tower.parameters())
    packed = torch.cat(pieces, -1)
    packed = packed.to(weight)
    padded, chunks = chunk_and_pad_features(packed, lengths, tower.n_window)
    valid = get_valid_indices(chunks).to(weight.device, non_blocking=True)
    if offsets is None:
        offsets = get_audio_cu_seqlens(chunks, lengths, tower.n_window_infer, tower.n_window)
    with torch.autocast(weight.device.type, enabled=False):
        return tower(
            input_features=packed,
            feature_lens=lengths,
            padded_feature=padded,
            chunk_lengths=chunks,
            valid_indices=valid,
            cu_seqlens=offsets,
        ).last_hidden_state


def _encode_blocks(tower, features, lengths, blocks):
    """Encode every block window as its own attention sequence and keep each block's outputs."""
    block, left, right = blocks
    pieces, tokens, keep, total = [], [], [], 0
    for row, length in zip(features, lengths, strict=True):
        for start in range(0, length, block):
            end = min(length, start + block)
            first, last = max(0, start - left), min(length, end + right)
            # The window starts on a convolution chunk boundary, so the block's outputs are contiguous.
            begin = total + _get_feat_extract_output_lengths(start - first)
            keep.append(torch.arange(begin, begin + _get_feat_extract_output_lengths(end - start)))
            pieces.append(row[:, first:last])
            tokens.append(_get_feat_extract_output_lengths(last - first))
            total += tokens[-1]
    windows = torch.tensor([piece.shape[-1] for piece in pieces], dtype=torch.long)
    offsets = torch.tensor([0, *tokens]).cumsum(-1, dtype=torch.int32)
    hidden = _tower(tower, pieces, windows, offsets)
    return hidden.index_select(0, torch.cat(keep).to(hidden.device, non_blocking=True))


def encode_audio(tower, features: torch.Tensor, feature_mask: torch.Tensor) -> torch.Tensor:
    lengths = feature_mask.sum(-1).to(device="cpu", dtype=torch.long)
    if (
        lengths.shape != (features.shape[0],)
        or not lengths.numel()
        or ((lengths <= 0) | (lengths > features.shape[-1])).any()
    ):
        raise ValueError("Provide one valid mel length per audio recording")
    if (blocks := audio_blocks(tower.config)) is not None:
        return _encode_blocks(tower, features, lengths.tolist(), blocks)
    pieces = [row[:, :length] for row, length in zip(features, lengths.tolist(), strict=True)]
    return _tower(tower, pieces, lengths)


def add_audio_special(embeddings, token_ids, special_ids, weight):
    """Add each learned audio-boundary embedding at its token positions."""
    for index, token in enumerate(special_ids):
        embeddings = embeddings + token_ids.eq(token).unsqueeze(-1) * weight[index].to(embeddings)
    return embeddings
