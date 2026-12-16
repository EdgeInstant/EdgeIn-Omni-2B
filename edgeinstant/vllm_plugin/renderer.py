"""Translate OpenAI media parts for the shared EdgeInstant chat processor."""

import asyncio
import binascii
import copy
import subprocess
from base64 import b64decode
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import vllm.envs as envs
from PIL import Image
from vllm.entrypoints.chat_utils import _postprocess_messages
from vllm.multimodal.media.base import MediaIO
from vllm.multimodal.media.connector import MediaConnector
from vllm.renderers.base import BaseRenderer

from edgeinstant.hf.processing_edgeinstant import EdgeInstantProcessor

from .processing import render_prompt

_MEDIA_OPTIONS = {
    "mel_floor", "image_min_pixels", "image_max_pixels", "video_min_pixels", "video_max_pixels",
    "video_fps", "video_num_frames", "video_max_frames", "video_duration", "use_audio_in_video",
}
_TEMPLATE_OPTIONS = {"tools", "add_generation_prompt", "enable_thinking", "add_vision_id"}
_URL_PARTS = {"image_url": "image", "audio_url": "audio", "video_url": "video"}
_FETCH_TIMEOUTS = {
    "image": envs.VLLM_IMAGE_FETCH_TIMEOUT,
    "audio": envs.VLLM_AUDIO_FETCH_TIMEOUT,
    "video": envs.VLLM_VIDEO_FETCH_TIMEOUT,
}


class ContainerIO(MediaIO):
    """Keep the original audio samples, file timestamps, and container tracks."""

    def load_bytes(self, data):
        return data

    def load_base64(self, media_type, data):
        return b64decode(data, validate=True)

    def load_file(self, filepath):
        return filepath


def _store_container(data, stack):
    if isinstance(data, Path):
        return data
    stream = stack.enter_context(NamedTemporaryFile(suffix=".media"))
    stream.write(data)
    stream.flush()
    return Path(stream.name)


class EdgeInstantRenderer(BaseRenderer):
    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        self.processor = EdgeInstantProcessor.from_pretrained(
            Path(self.model_config.model) / "hf"
        )

    def _media_part(self, part, connector, stack):
        kind = part["type"]
        if kind == "text":
            return part
        if kind == "input_audio":
            audio = part["input_audio"]
            return {"type": "audio", "audio": _store_container(
                b64decode(audio["data"], validate=True), stack
            )}
        if kind not in _URL_PARTS:
            raise ValueError(f"Unsupported EdgeInstant content type: {kind!r}")
        value = part[kind]
        url = value["url"] if isinstance(value, dict) else value
        modality = _URL_PARTS[kind]
        data = connector.load_from_url(url, ContainerIO(), fetch_timeout=_FETCH_TIMEOUTS[modality])
        if modality == "image":
            image = stack.enter_context(Image.open(data if isinstance(data, Path) else BytesIO(data)))
            return {"type": "image", "image": image}
        return {"type": modality, modality: _store_container(data, stack)}

    def render_messages(self, messages, params):
        if params.chat_template is not None and params.chat_template != self.processor.chat_template:
            raise ValueError("EdgeInstant uses the checkpoint's chat template")
        if params.chat_template_kwargs.get("continue_final_message"):
            raise ValueError("EdgeInstant does not support continue_final_message")
        media_options = self.model_config.get_multimodal_config().merge_mm_processor_kwargs(
            params.mm_processor_kwargs or {}
        )
        if unknown := media_options.keys() - _MEDIA_OPTIONS:
            raise ValueError(f"Unsupported EdgeInstant media options: {sorted(unknown)}")
        template_options = {key: value for key, value in params.chat_template_kwargs.items()
                            if key in _TEMPLATE_OPTIONS}
        connector = MediaConnector(
            allowed_local_media_path=self.model_config.allowed_local_media_path,
            allowed_media_domains=self.model_config.allowed_media_domains,
            media_io_kwargs=params.media_io_kwargs,
        )
        conversation = copy.deepcopy(messages)
        _postprocess_messages(conversation)
        with ExitStack() as stack:
            normalized = []
            try:
                for message in conversation:
                    content = message.get("content")
                    turn = dict(message)
                    if isinstance(content, list):
                        turn["content"] = [self._media_part(part, connector, stack) for part in content]
                    if "reasoning_content" not in turn and "reasoning" in turn:
                        turn["reasoning_content"] = turn["reasoning"]
                    normalized.append(turn)
                encoded = self.processor.apply_chat_template(normalized, **template_options, **media_options)
            except (OSError, RuntimeError, KeyError, binascii.Error, subprocess.SubprocessError) as error:
                raise ValueError(f"Unable to process EdgeInstant chat media: {error}") from error
        return conversation, render_prompt(encoded)

    async def render_messages_async(self, messages, params):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self.render_messages, messages, params)
