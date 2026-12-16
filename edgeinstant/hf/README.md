# EdgeInstant Thinker

Load the package with Transformers 5.12.1 and PyTorch. The processor accepts text, images, video, and audio in a single chat.

```python
from transformers import AutoModelForCausalLM, AutoProcessor

model_id = "path/to/EdgeIn-Omni-2B"
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, dtype="auto").to("cuda")

messages = [
    {"role": "user", "content": [
        {"type": "image", "image": "photo.jpg"},
        {"type": "audio", "audio": "question.wav"},
    ]},
]
inputs = processor.apply_chat_template(messages, return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
answer = processor.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
```

- Use `processor(messages=messages)` for the same chat inputs. For a single question, call `processor(text=question)`, with `images=`, `audio=` or `videos=` if needed. Text that already contains `<|im_start|>` is taken as a rendered prompt and encoded as it is. For text with media in a specific order, put the parts in that order in the message. Use `padding=True` for batches of conversations.
- Set `image_max_pixels` and `image_min_pixels` for image resizing. A video can be a file or a sequence of RGB frames. Use `video_fps`, `video_num_frames`, `video_max_frames`, `video_max_pixels`, and `video_min_pixels` to set the sampling and resize budgets.
- For a video file with audio, set `use_audio_in_video=True`. FFmpeg and ffprobe provide frames and their presentation timestamps. For an existing frame sequence with audio, pass one timestamp per frame with `video_pts` or the video part's `pts` field, measured in seconds on the audio timeline. A video part can also carry a separate `audio` value.
- Audio arrays contain one mono waveform. Set `sampling_rate` if it differs from 16 kHz. Files are read with SoundFile or PyAV and multichannel recordings are averaged to mono. SciPy resamples audio when needed. The default running mel floor uses one-second blocks. Pass `mel_floor="global"` to use the peak of each full recording.
- For tool calls, include structured `tool_calls` on assistant turns, tool results with role `tool`, and tool schemas in `tools`. Pass `enable_thinking=True` to start generation with an open reasoning block.
