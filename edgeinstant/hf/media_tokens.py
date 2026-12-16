"""Media placeholder tokens shared by the processor and model."""

import torch

IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"
VIDEO = "<|vision_start|><|video_pad|><|vision_end|>"
AUDIO_START, AUDIO_PAD, AUDIO_END = "<|audio_start|>", "<|audio_pad|>", "<|audio_end|>"
AUDIO = AUDIO_START + AUDIO_PAD + AUDIO_END


def audio_block(count: int) -> str:
    return AUDIO_START + AUDIO_PAD * count + AUDIO_END


def multimodal_types(input_ids: torch.Tensor, image_id: int, video_id: int) -> torch.Tensor:
    return input_ids.eq(image_id).long() + input_ids.eq(video_id).long() * 2
