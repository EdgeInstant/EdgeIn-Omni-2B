# EdgeIn-Omni-2B on vLLM

The plugin runs the Qwen3.5 decoder in vLLM and uses the EdgeInstant Transformers processor,
Transformers vision encoder, and FP32 audio encoder and projection. It serves the
Thinker's text output from text, images, audio, and videos.

## Install and serve

Install from the repository root in an environment with CUDA and FFmpeg
(`ffmpeg` and `ffprobe` on `PATH`). The `vllm` extra pins vLLM 0.24.0 and
Transformers 5.12.1.

```sh
pip install ".[vllm]"
edgeinstant-vllm-serve /path/to/EdgeIn-Omni-2B --port 8000
```

`edgeinstant-vllm-serve` makes a temporary vLLM view of the Transformers checkpoint, with
symlinks to the original weights and processor assets, and starts vLLM's
OpenAI-compatible server on one GPU. It applies default engine settings (`ENGINE_OPTIONS` in `serve.py`), including tool calling.
Options after the checkpoint go to `vllm serve` and take precedence, for example
`--max-model-len`, `--max-num-seqs`, or `--gpu-memory-utilization` for the
largest media requests you plan to serve. To keep a reusable view, run
`edgeinstant-vllm-prepare CHECKPOINT VIEW` once and pass `VIEW` instead.

## Chat requests

Send `POST /v1/chat/completions` with the same system and user text, content
order, tool schema, and media options you would give Transformers
`processor.apply_chat_template`. Spaces and newlines in the text parts are
significant. `return_token_ids: true` returns the final prompt token IDs.

| Content type | Payload |
| --- | --- |
| `text` | `"text": "Describe the image."` |
| `image_url` | `"image_url": {"url": "https://example.com/image.jpg"}` |
| `input_audio` | `"input_audio": {"data": "<base64 PCM WAV file>", "format": "wav"}` |
| `audio_url` | `"audio_url": {"url": "https://example.com/speech.wav"}` |
| `video_url` | `"video_url": {"url": "https://example.com/video.mp4"}` |

URL parts also accept base64 data URLs. To use a local file URL, configure
vLLM's `--allowed-local-media-path`. Place multiple media parts in the same user
turn in the desired order. Set media options per request with
`mm_processor_kwargs`.

- `mel_floor` defaults to `running`. Choose `global` for offline ASR.
- `image_min_pixels`, `image_max_pixels`, `video_min_pixels`, `video_max_pixels`,
  `video_fps`, `video_num_frames`, and `video_max_frames` use the Transformers processor's
  sampling and resize rules.
- Set `use_audio_in_video` to `true` to interleave the video with its audio
  track using presentation timestamps and two-second audio blocks. An audio
  content part immediately after a video supplies a separate track.

Set `chat_template_kwargs.enable_thinking` to `true` for the same thinking
mode as the Transformers processor.

```json
{
  "model": "edgeinstant",
  "messages": [
    {"role": "user", "content": [
      {"type": "video_url", "video_url": {"url": "https://example.com/video.mp4"}},
      {"type": "text", "text": "Describe what happens and what you hear."}
    ]}
  ],
  "mm_processor_kwargs": {"use_audio_in_video": true, "video_fps": 2},
  "temperature": 0,
  "max_tokens": 128
}
```
