# Ask about a video over HTTP

With `edgeinstant-server` running and `ffmpeg` and `ffprobe` on `PATH`, send an MP4 or WebM as a `video_url` content part to
`POST /v1/chat/completions`. Set `mm_processor_kwargs.use_audio_in_video` to include
the video's audio track. The URL can be a base64 data URL like the example below
or a public HTTP(S) URL. Each video can be up to 30 seconds and 8 MiB.

```python
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

clip = base64.b64encode(Path("clip.mp4").read_bytes()).decode("ascii")
payload = {
    "messages": [{"role": "user", "content": [
        {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{clip}"}},
        {"type": "text", "text": "What do you see and hear?"},
    ]}],
    "mm_processor_kwargs": {"use_audio_in_video": True},
}
request = Request("http://127.0.0.1:18611/v1/chat/completions",
                  json.dumps(payload).encode(), {"Content-Type": "application/json"})
with urlopen(request) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
```

## Limits

The local HTTP endpoint admits up to four in-flight requests. This bounds the request bodies, media preparation and streams sharing the model executor. Additional requests receive HTTP 503.
