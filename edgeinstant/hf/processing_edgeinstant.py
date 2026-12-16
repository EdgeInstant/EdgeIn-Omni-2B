"""Public processor for EdgeInstant text, images, audio, and timestamped video."""

import json
import math
import re
from collections.abc import Mapping, Sequence
from functools import cached_property
from pathlib import Path
from threading import RLock

import numpy as np
import torch
from transformers import AutoImageProcessor, AutoTokenizer, BatchFeature, ProcessorMixin
from transformers import Qwen3VLVideoProcessor, WhisperFeatureExtractor
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
from transformers.utils.hub import cached_file

from .media_inputs import RATE, RunningWhisper, extract_audio, join_audio, load_audio, mel_token_count, rgb_image
from .media_tokens import AUDIO, AUDIO_END, AUDIO_PAD, AUDIO_START, IMAGE, VIDEO, audio_block, multimodal_types
from .video_media import (
    VIDEO_MIN_PIXELS, CameraAudio, VideoReader, select_frames, timeline_sections, video_blocks, video_inputs, video_token_block,
)

_MARKERS = {"image": IMAGE, "video": VIDEO, "audio": AUDIO}
_MEDIA = re.compile("|".join(re.escape(marker) for marker in _MARKERS.values()))
_TOKENIZER_LOCK = RLock()
_HUB_OPTIONS = {"cache_dir", "force_download", "local_files_only", "revision", "subfolder", "token"}


def _extractor_class(mel_floor: str) -> type[WhisperFeatureExtractor]:
    if mel_floor == "running":
        return RunningWhisper
    if mel_floor == "global":
        return WhisperFeatureExtractor
    raise ValueError("mel_floor must be 'running' or 'global'")


def _media_value(part: dict):
    kind = part["type"]
    for field in (kind, "path", "url", "image_url", "array", "frames"):
        if field in part:
            value = part[field]
            return value["url"] if field == "image_url" and isinstance(value, Mapping) else value
    raise ValueError(f"A {kind} content item requires a media value")


def _audio_wave(part: dict) -> np.ndarray:
    value = _media_value(part)
    options = part
    if isinstance(value, Mapping):
        options = {**part, **value}
        value = _media_value({**value, "type": "audio"})
    return load_audio(value, options=options)


def _messages(messages: Sequence[Mapping], use_audio_in_video: bool) -> tuple[list[dict], list[dict]]:
    """Replace media objects with template markers and preserve their order."""
    turns, media = [], []
    for message in messages:
        turn = dict(message)
        if calls := turn.get("tool_calls"):
            turn["tool_calls"] = []
            for call in calls:
                function = dict(call.get("function", call))
                if isinstance(function.get("arguments"), str):
                    function["arguments"] = json.loads(function["arguments"])
                turn["tool_calls"].append({"function": function})
        content = turn.get("content")
        if isinstance(content, (list, tuple)):
            parts = []
            i = 0
            while i < len(content):
                part = dict(content[i])
                i += 1
                kind = part.get("type", "image" if "image_url" in part else None)
                if kind == "text":
                    parts.append(part)
                    continue
                if kind not in _MARKERS:
                    raise ValueError(f"Unsupported message content type: {kind!r}")
                if turn["role"] != "user":
                    raise ValueError("Media content belongs in user messages")
                part["type"] = kind
                if kind == "video" and use_audio_in_video:
                    if i < len(content) and content[i].get("type") == "audio" and "audio" not in part:
                        part["audio"] = dict(content[i])
                        i += 1
                    part["use_audio_in_video"] = True
                media.append(part)
                if kind == "audio":
                    parts.append({"type": "text", "text": AUDIO})
                else:
                    parts.append({"type": kind})
            kinds = [item.get("type") for item in content]
            if kinds in (["audio"], ["audio", "text"], ["text", "audio"]):
                items = [part["text"].strip() for part in parts if part["text"].strip()]
                turn["content"] = (items[0] if len(items) == 1
                                   else EdgeInstantProcessor.media_question(items[1], prefix=items[0]))
            else:
                turn["content"] = parts
        turns.append(turn)
    return turns, media


def _audio_for_video(part: dict, source, start: float, end: float | None) -> np.ndarray | None:
    if "audio" in part:
        audio = part["audio"]
        if isinstance(audio, Mapping):
            return _audio_wave({"type": "audio", **audio})
        return _audio_wave({"type": "audio", "audio": audio, "sampling_rate": part.get("sampling_rate", RATE)})
    if not part.get("use_audio_in_video"):
        return None
    if not isinstance(source, (str, Path)):
        raise ValueError("Video frames require a waveform or audio file to interleave audio")
    options = {"start_s": start}
    if end is not None:
        options["end_s"] = end
    return load_audio(source, options=options)


class EdgeInstantProcessor(ProcessorMixin):
    """Format one conversation or a batch of conversations for the EdgeInstant Thinker."""

    model_input_names = [
        "input_ids", "attention_mask", "mm_token_type_ids", "pixel_values", "image_grid_thw",
        "pixel_values_videos", "video_grid_thw", "input_features", "feature_attention_mask",
    ]

    def __init__(
        self, tokenizer, image_processor, video_processor, feature_extractor, *,
        mel_floor: str, image_max_pixels: int, thinker_config: Qwen3_5Config, audio_pad_id: int,
    ):
        super().__init__(
            tokenizer=tokenizer, image_processor=image_processor, video_processor=video_processor,
            feature_extractor=feature_extractor, chat_template=tokenizer.chat_template,
        )
        self.mel_floor = mel_floor
        self.image_max_pixels = image_max_pixels
        self.thinker_config = thinker_config
        self.audio_pad_id = audio_pad_id
        other_floor = "global" if mel_floor == "running" else "running"
        self._mel_extractors = {
            mel_floor: feature_extractor,
            other_floor: _extractor_class(other_floor).from_dict(feature_extractor.to_dict()),
        }

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *, mel_floor: str | None = None, **kwargs):
        hub = {key: value for key, value in kwargs.items() if key in _HUB_OPTIONS}
        with open(cached_file(pretrained_model_name_or_path, "config.json", **hub), encoding="utf-8") as file:
            config = json.load(file)
        processor_config, _ = cls.get_processor_dict(pretrained_model_name_or_path, **hub)
        thinker = Qwen3_5Config(**config["thinker_config"])
        floor = config["mel_floor"] if mel_floor is None else mel_floor
        extractor = _extractor_class(floor).from_pretrained(pretrained_model_name_or_path, **hub)
        tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path, config=thinker, **hub)
        image_hub = {
            **hub,
            "subfolder": str(Path(hub.get("subfolder") or "") / processor_config["image_processor_subfolder"]),
        }
        image = AutoImageProcessor.from_pretrained(pretrained_model_name_or_path, **image_hub)
        video = Qwen3VLVideoProcessor.from_pretrained(pretrained_model_name_or_path, **image_hub)
        return cls(
            tokenizer, image, video, extractor, mel_floor=floor, thinker_config=thinker,
            image_max_pixels=config["image_max_pixels"], audio_pad_id=config["audio_pad_id"],
        )

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def __call__(
        self, text: str | list[str] | None = None, *, images=None, videos=None, audio=None,
        messages=None, sampling_rate: int = RATE, audio_first: bool = True,
        system_prompt: str | None = None, enable_thinking: bool = False,
        use_audio_in_video: bool = False, **options,
    ):
        """Process rendered text with media markers, or build a chat from media and a user question.

        Text without chat markers is a user question, with or without media. Text that contains <|im_start|> is
        already rendered and is encoded as it is.
        Pass messages for interleaved parts, multiple videos, or batched multimodal conversations.
        A direct videos argument is one video file or one sequence of frames.
        """
        if messages is not None:
            if any(value is not None for value in (text, images, videos, audio, system_prompt)):
                raise ValueError("Pass messages or pass text and separate media")
            return self.apply_chat_template(
                messages, enable_thinking=enable_thinking, use_audio_in_video=use_audio_in_video, **options,
            )
        parts = []
        if images is not None:
            image_list = images if isinstance(images, (list, tuple)) else [images]
            parts.extend({"type": "image", "image": value} for value in image_list)
        if videos is not None:
            parts.append({"type": "video", "video": videos, "use_audio_in_video": use_audio_in_video})
        if audio is not None:
            audio_part = {"type": "audio", "audio": audio, "sampling_rate": sampling_rate}
            if videos is not None and use_audio_in_video:
                parts[-1]["audio"] = audio_part
            elif audio_first:
                parts.append(audio_part)
        if not parts and audio is None and system_prompt is None and not enable_thinking:
            if text is None:
                raise ValueError("Pass text, messages, or media")
            prompts = [text] if isinstance(text, str) else list(text)
            rendered = ["<|im_start|>" in prompt for prompt in prompts]
            if not any(rendered):
                return self.apply_chat_template([[{"role": "user", "content": prompt}] for prompt in prompts], **options)
            if not all(rendered):
                raise ValueError("Pass either rendered prompts or plain questions in one batch")
            return self._encode(prompts, [[] for _ in prompts], **options)
        if isinstance(text, (list, tuple)) and len(text) == 1:
            text = text[0]
        if text is not None and not isinstance(text, str):
            raise ValueError("Pass batched media using messages")
        if text and _MEDIA.search(text):
            if audio is not None and not audio_first and not (videos is not None and use_audio_in_video):
                parts.append(audio_part)
            by_kind = {kind: iter([part for part in parts if part["type"] == kind]) for kind in _MARKERS}
            marker_kind = {marker: kind for kind, marker in _MARKERS.items()}
            try:
                ordered = [next(by_kind[marker_kind[match[0]]]) for match in _MEDIA.finditer(text)]
            except StopIteration as error:
                raise ValueError("A placeholder has no matching media input") from error
            if len(ordered) != len(parts):
                raise ValueError("Every media input requires a matching placeholder")
            return self._encode([text], [ordered], **options)
        if text:
            image_question = images is not None and videos is None and audio is None
            video_question = videos is not None and not use_audio_in_video and audio is None
            parts.append({"type": "text", "text": self.media_question(text) if image_question or video_question else text})
        if audio is not None and not audio_first and not (videos is not None and use_audio_in_video):
            parts.append(audio_part)
        turns = [{"role": "system", "content": system_prompt}] if system_prompt is not None else []
        turns.append({"role": "user", "content": parts})
        return self.apply_chat_template(turns, enable_thinking=enable_thinking, **options)

    def apply_chat_template(
        self, messages, *, tools=None, add_generation_prompt: bool = True, enable_thinking: bool = False,
        tokenize: bool = True, return_dict: bool = True, use_audio_in_video: bool = False,
        add_vision_id: bool = False, **options,
    ):
        """Render structured chat and return model inputs, including every media tensor.

        Image and video pixel bounds, frame count, sampling FPS, and mel_floor can be set per call.
        Video parts can override FPS, frame count, window, and presentation timestamps.
        """
        if not messages:
            raise ValueError("Pass at least one message")
        single = isinstance(messages[0], Mapping)
        conversations = [messages] if single else messages
        prepared = [_messages(chat, use_audio_in_video) for chat in conversations]
        with _TOKENIZER_LOCK:
            prompts = self.tokenizer.apply_chat_template(
                [turns for turns, _ in prepared], chat_template=self.chat_template, tools=tools,
                add_generation_prompt=add_generation_prompt, enable_thinking=enable_thinking,
                add_vision_id=add_vision_id, tokenize=False,
                tool_trajectory=not enable_thinking,
            )
        if not tokenize:
            return prompts[0] if single else prompts
        media = [parts for _, parts in prepared]
        if not return_dict and any(media):
            raise ValueError("Multimodal chat requires return_dict=True")
        inputs = self._encode(prompts, media, **options)
        return inputs if return_dict else inputs["input_ids"]


    def text_ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def system_ids(self, system_prompt, *, tools=None):
        empty = {"role": "user", "content": ""}
        user = self.apply_chat_template([empty], tokenize=False, add_generation_prompt=False)
        rendered = self.apply_chat_template(
            [{"role": "system", "content": system_prompt}, empty], tools=tools,
            tokenize=False, add_generation_prompt=False,
        )
        if not rendered.endswith(user):
            raise ValueError("The chat template must render an independent system prefix")
        return self.text_ids(rendered[:-len(user)])

    def tool_response_ids(self, outputs):
        """Render one group of tool results and the following assistant prefix."""
        user = {"role": "user", "content": ""}
        prefix = self.apply_chat_template([user], tokenize=False, add_generation_prompt=False)
        messages = [user, *({"role": "tool", "content": output} for output in outputs)]
        rendered = self.apply_chat_template(messages, tokenize=False)
        return self.text_ids(rendered.removeprefix(prefix))

    @cached_property
    def reply_end_ids(self):
        marker = "reply boundary"
        rendered = self.apply_chat_template(
            [{"role": "user", "content": ""}, {"role": "assistant", "content": marker}],
            tokenize=False, add_generation_prompt=False,
        )
        return tuple(self.text_ids(rendered.rsplit(marker, 1)[1]))

    @cached_property
    def state_prefix_ids(self):
        rendered = self.apply_chat_template(
            [{"role": "user", "content": AUDIO}], tokenize=False, add_generation_prompt=False,
        )
        return tuple(self.text_ids(rendered.split(AUDIO, 1)[0] + AUDIO_START))

    def microphone_audio(self, wave, sampling_rate):
        clips = extract_audio(self.feature_extractor, [load_audio(wave, options={"sampling_rate": sampling_rate})])
        return join_audio(clips), clips[0].n_tokens

    def microphone_token_count(self, samples, sampling_rate):
        frames = math.ceil(samples * RATE / (sampling_rate * self.feature_extractor.hop_length))
        return mel_token_count(frames)

    def still_image(self, image):
        minimum = self.image_processor.size["shortest_edge"]
        maximum = self.image_max_pixels
        return self._image_inputs([rgb_image(image)], {"shortest_edge": min(minimum, maximum), "longest_edge": maximum})

    def _image_inputs(self, images, size):
        image = self.image_processor(images=images, size=size, return_tensors="pt")
        return dict(pixel_values=image["pixel_values"], image_grid_thw=image["image_grid_thw"].long())

    def _image_blocks(self, grid):
        counts = (grid.prod(dim=-1) // self.image_processor.merge_size**2).tolist()
        return [IMAGE.replace("<|image_pad|>", "<|image_pad|>" * count) for count in counts]

    def microphone_chunk(self, count, *, first):
        prefix = self.state_prefix_ids if first else ()
        pad = self.tokenizer.convert_tokens_to_ids(AUDIO_PAD)
        return {"input_ids": torch.tensor([[*prefix, *([pad] * count)]], dtype=torch.long)}

    @staticmethod
    def media_question(text, *, prefix=""):
        """Join rendered media and neighboring text with one newline."""
        return prefix + "\n" + text

    def microphone_suffix(self, audio_prompt, image_grid=None):
        """Render the audio closer, optional image, question and assistant prompt."""
        image = "" if image_grid is None else "".join(self._image_blocks(image_grid))
        content = self.media_question(audio_prompt, prefix=AUDIO + image)
        prompt = self.apply_chat_template([{"role": "user", "content": content}], tokenize=False)
        suffix = AUDIO_END + prompt.split(AUDIO, 1)[1]
        ids = torch.tensor([self.text_ids(suffix)], dtype=torch.long)
        result = {"input_ids": ids}
        if image_grid is not None:
            result["image_grid_thw"] = image_grid
        return result

    def camera_vision(self, frames, *, fps, max_pixels):
        """Prepare one batch of independent temporal patches for the camera cache."""
        return video_inputs(
            self.video_processor, frames, {"fps": fps, "duration": len(frames) / fps}, max_pixels, VIDEO_MIN_PIXELS,
            pad_frames=True,
        )

    def camera_reserve(self, camera):
        """Size a full spoken window and a maximum-size staged photo using the actual template."""
        merge = self.image_processor.merge_size
        pixels = (self.image_processor.patch_size * merge) ** 2
        photo = torch.tensor([[1, merge, merge * math.ceil(self.image_max_pixels / pixels)]])
        slots = math.ceil(camera.max_pixels / pixels)
        times = [(2 * i + .5) / camera.fps for i in range(camera.pairs)]
        samples = math.ceil(camera.max_frames * RATE / camera.fps)
        count = self.microphone_token_count(samples, RATE)
        clip = CameraAudio((samples,), (count,), self.feature_extractor.hop_length)
        prompt = self._camera_prompt(clip, [video_token_block(t, slots) for t in times], times, photo, None)
        return len(self.text_ids(prompt)), slots * camera.pairs

    def _camera_prompt(self, clip, blocks, times, image_grid, text):
        sections = []
        if image_grid is not None:
            sections.extend(self._image_blocks(image_grid))
        if clip is not None and not text:
            sections.extend(timeline_sections(blocks, times, clip))
        else:
            if blocks:
                sections.append("".join(blocks))
            if clip is not None:
                sections.append(audio_block(clip.n_tokens))
        if text:
            sections.append(text)
        parts = {"role": "user", "content": "\n".join(sections)}
        return self.apply_chat_template([parts], tokenize=False)

    def camera_turn(self, clip, blocks, times, tensors, *, image_grid=None, text=None):
        """Render a spoken camera timeline or native video with a typed question."""
        prompt = self._camera_prompt(clip, blocks, times, image_grid, text)
        clips = clip.clips if isinstance(clip, CameraAudio) else (() if clip is None else (clip,))
        return self._pack([prompt], tensors, clips, audio_tokens=0 if clip is None else clip.n_tokens)

    def _encode(
        self, prompts: list[str], all_parts: list[list[dict]], *,
        mel_floor: str | None = None, image_max_pixels: int | None = None, image_min_pixels: int | None = None,
        video_max_pixels: int = 65536, video_min_pixels: int = VIDEO_MIN_PIXELS,
        video_fps: float = 2.0, video_num_frames: int | None = None, video_max_frames: int | None = None,
        video_pts: list[float] | None = None, video_duration: float | None = None,
        ffmpeg: str = "ffmpeg", ffprobe: str = "ffprobe", decode_timeout: int = 300,
        padding: bool | str = False, max_length: int | None = None, return_tensors: str = "pt",
    ) -> BatchFeature:
        if return_tensors not in (None, "pt"):
            raise ValueError("EdgeInstant produces PyTorch tensors")
        floor = self.mel_floor if mel_floor is None else mel_floor
        if floor not in self._mel_extractors:
            raise ValueError("mel_floor must be 'running' or 'global'")
        extractor = self._mel_extractors[floor]
        maximum = self.image_max_pixels if image_max_pixels is None else image_max_pixels
        minimum = self.image_processor.size["shortest_edge"] if image_min_pixels is None else image_min_pixels
        if min(maximum, minimum, video_max_pixels, video_min_pixels) <= 0:
            raise ValueError("Media pixel bounds must be positive")
        image_size = {"shortest_edge": min(minimum, maximum), "longest_edge": maximum}
        video_defaults = {
            "fps": video_fps, "num_frames": video_num_frames, "max_frames": video_max_frames,
            "pts": video_pts, "duration": video_duration, "max_pixels": video_max_pixels,
            "min_pixels": video_min_pixels,
        }
        reader = VideoReader(ffmpeg=ffmpeg, ffprobe=ffprobe, decode_timeout=decode_timeout)
        expanded, features, audio_clips = [], {}, []
        for prompt, parts in zip(prompts, all_parts, strict=True):
            text, tensors, clips = self._expand(prompt, parts, extractor, image_size, reader, video_defaults)
            expanded.append(text)
            audio_clips.extend(clips)
            for key, tensor in tensors.items():
                features.setdefault(key, []).append(tensor)
        tensors = {key: torch.cat(values) for key, values in features.items()}
        return self._pack(expanded, tensors, audio_clips, padding=padding, max_length=max_length)

    def _pack(self, prompts, tensors, audio_clips, *, padding=False, max_length=None, audio_tokens=None):
        with _TOKENIZER_LOCK:
            encoding = self.tokenizer(
                prompts, add_special_tokens=False, padding=padding, max_length=max_length,
                return_attention_mask=True, return_tensors="pt",
            )
        ids = encoding["input_ids"]
        if max_length is not None and ids.shape[-1] > max_length:
            raise ValueError(f"Inputs exceed max_length={max_length}")
        media_types = multimodal_types(ids, self.thinker_config.image_token_id, self.thinker_config.video_token_id)
        for kind, code in (("image", 1), ("video", 2)):
            grid = tensors.get(f"{kind}_grid_thw")
            expected = 0 if grid is None else int(grid.prod(dim=-1).sum()) // self.image_processor.merge_size**2
            if int(media_types.eq(code).sum()) != expected:
                raise ValueError(f"{kind.capitalize()} slots do not match the media grid")
        if audio_tokens is None:
            audio_tokens = sum(clip.n_tokens for clip in audio_clips)
        if int(ids.eq(self.audio_pad_id).sum()) != audio_tokens:
            raise ValueError("Audio slots do not match the feature masks")
        return BatchFeature(
            data={**encoding, "mm_token_type_ids": media_types, **tensors, **join_audio(audio_clips)}
        )

    def _expand(self, prompt, parts, extractor, image_size, reader, video_defaults):
        images = [rgb_image(_media_value(part)) for part in parts if part["type"] == "image"]
        clips = extract_audio(extractor, [_audio_wave(part) for part in parts if part["type"] == "audio"])
        audio_iter = iter(clips)
        features, ordered_audio = {}, []
        image_blocks = iter(())
        if images:
            features.update(self._image_inputs(images, image_size))
            image_blocks = iter(self._image_blocks(features["image_grid_thw"]))
        replacements, videos = [], []
        for part in parts:
            kind = part["type"]
            if kind == "image":
                text = next(image_blocks)
            elif kind == "audio":
                clip = next(audio_iter)
                ordered_audio.append(clip)
                text = clip.block()
            else:
                video, text, clip = self._video(part, reader, extractor, video_defaults)
                videos.append(video)
                if clip is not None:
                    ordered_audio.append(clip)
            replacements.append((_MARKERS[kind], text))
        matches = list(_MEDIA.finditer(prompt))
        if [match[0] for match in matches] != [marker for marker, _ in replacements]:
            raise ValueError("Template placeholders must match the ordered media inputs")
        values = iter(text for _, text in replacements)
        expanded = _MEDIA.sub(lambda _: next(values), prompt)
        if videos:
            features.update({key: torch.cat([video[key] for video in videos]) for key in videos[0]})
        return expanded, features, ordered_audio

    def _video(self, part, reader, extractor, defaults):
        source = _media_value(part)
        settings = {**defaults, **part}
        fps, count, cap = settings["fps"], settings["num_frames"], settings["max_frames"]
        pixels, minimum = settings["max_pixels"], settings["min_pixels"]
        if not math.isfinite(fps) or fps <= 0 or min(pixels, minimum) <= 0:
            raise ValueError("Expected positive video FPS and pixel bounds")
        if any(value is not None and (type(value) is not int or value < 1) for value in (count, cap)):
            raise ValueError("Video frame counts must be positive integers")
        start, end = part.get("start_s", 0.0), part.get("end_s")
        pts = settings["pts"]
        if isinstance(source, (str, Path)):
            frames, metadata, decoded_pts = reader.read(
                source, fps=fps, num_frames=count, max_frames=cap, max_pixels=pixels, start_s=start, end_s=end,
                expected_duration=settings["duration"],
                interleave=part.get("use_audio_in_video", False) or "audio" in part,
            )
            if pts is None:
                pts = decoded_pts
        else:
            frames = source if isinstance(source, np.ndarray) else np.stack(
                [np.asarray(rgb_image(frame)) for frame in source]
            )
            if not len(frames):
                raise ValueError("Expected at least one video frame")
            if pts is None:
                if part.get("use_audio_in_video") or "audio" in part:
                    raise ValueError("Provide actual video PTS when interleaving a frame sequence with audio")
                pts = np.arange(len(frames)) / fps
            pts = np.asarray(pts, dtype=float)
            if len(pts) != len(frames) or not np.isfinite(pts).all() or np.any(np.diff(pts) <= 0):
                raise ValueError("Expected strictly increasing PTS in seconds, one per frame")
            duration = settings["duration"]
            duration = float(pts[-1]) + 1 / fps if duration is None else duration
            selection = np.flatnonzero((pts >= start) & (pts < end if end is not None else True))
            limit = len(selection) if count is None else count
            if cap is not None:
                limit = min(limit, cap)
            if not len(selection):
                raise ValueError("Video interval contains no frames")
            selection = selection[select_frames(pts[selection], limit)]
            if len(selection) != len(frames):
                frames = frames[selection]
            pts = pts[selection] - start
            metadata = {"fps": fps, "duration": (duration if end is None else end) - start}
        tensors, blocks, times = video_blocks(
            self.video_processor, frames, metadata, list(pts), pixels, min(minimum, pixels)
        )
        wave = _audio_for_video(part, source, start, end)
        if wave is None:
            return tensors, "".join(blocks), None
        (clip,) = extract_audio(extractor, [wave])
        return tensors, "\n".join(timeline_sections(blocks, times, clip)) + "\n", clip
