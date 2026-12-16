# EdgeInstant browser demo

Start a local Duplex model. The demo follows your browser language. Switch between English and Chinese in the header at any time.

```bash
edgeinstant-server --bundle /path/to/EdgeIn-Omni-2B
```

Open <http://127.0.0.1:18611/>, connect, and enable the microphone. Turn on the camera to send a continuous view during the conversation. You can also send text or attach a still image by selecting a file, dragging it into the conversation, or taking a snapshot.

To try a local tool, check **Local time tool** before connecting. Ask “What time is it?” by voice or text. When the assistant calls `get_local_time`, the page shows the call and the browser’s local date and time, then returns that value for the spoken reply. Disconnect to change the selection.

For microphone framing, camera timing and playback receipts, see the [duplex protocol](../../docs/release/duplex.md).

The browser encodes continuous camera frames as JPEG at quality 0.85 to limit WebSocket traffic while retaining visual detail. This is a browser transport setting.

The browser gives the first audio chunk 35 ms of scheduling lead for startup jitter. Later chunks play continuously, or start immediately when their queue has run dry.

## Audio and server settings

The demo requests acoustic echo cancellation from the browser. Enable it in your own capture client when using speakers.

The server listens on 127.0.0.1 by default. It bounds its queues and closes connections that send WebSocket messages over 3 MiB, but it has no authentication and no per-second rate limit. To expose it beyond this machine, put a gateway in front that requires a token and limits the request and message rate.

To ask about a recorded video over HTTP, see the [HTTP guide](../../docs/release/http.md).
