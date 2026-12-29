# Duplex WebSocket protocol

Use `EdgeIn-Omni-2B` for both single-turn answers and BF16 voice conversations, or `EdgeIn-Omni-2B-INT8` for CUDA INT8 voice. The [model table and setup instructions](../../README.md#models) include both downloads.

Start the [local server](../../README.md#quick-start) and wait for `GET /readyz` to return 200. Connect to `ws://127.0.0.1:18611/v1/realtime`. Each connection starts a conversation. The first message is `session.created`. A busy server can reject a new connection with HTTP 503.

The server holds one conversation at a time by default. Pass `--channels` to accept more.

**Testing interruptions.** While the assistant is speaking, the model listens only to the microphone. It has no speaker reference signal and does no echo cancellation. With headphones, keep sending the microphone. Through speakers, send silence while a reply plays and for half a second after it, as the demo's **Microphone · speakers** button does, or cancel the echo before sending; otherwise the model hears its own voice and answers it. Test with your own voice or a recording of a person speaking. The model can treat its own synthesized voice as echo and keep talking.

## Try the OpenAI Python Realtime client

Install `pip install "openai[realtime]>=2.53.0"`. Point the [OpenAI Python SDK](https://github.com/openai/openai-python#realtime-api) at the local server. It connects to `/v1/realtime`. The SDK requires a key string. The local server accepts `local`. This example prints the spoken reply using the server's playback clock.

```python
import asyncio
from openai import AsyncOpenAI


async def main():
    async with AsyncOpenAI(base_url="http://127.0.0.1:18611/v1", api_key="local") as api:
        async with api.realtime.connect(model="edgeinstant") as client:
            await client.conversation.item.create(item={
                "type": "message", "role": "user",
                "content": [{"type": "input_text", "text": "Say hello in one sentence."}],
            })
            await client.response.create()
            async for event in client:
                if event.type == "error":
                    raise RuntimeError(event.error.message)
                if event.type == "response.output_audio_transcript.done":
                    print(event.transcript)
                if event.type == "response.done":
                    if event.response.status != "completed":
                        raise RuntimeError(event.response.status)
                    return


asyncio.run(main())
```

## Compatible OpenAI Realtime events

Each server event has an `event_id`. A response has a stable `response.id`. Its deltas reference `response_id`, `item_id`, `output_index` and `content_index`. The additional `turn` number identifies the playback stream.

| Event | Sent by | Meaning and fields |
| --- | --- | --- |
| `session.created` | Server | `session.id`, `session.audio` and device settings in `session.edgeinstant` |
| `session.update` → `session.updated` | Client → server | Configure `session.type` (`realtime`), `instructions`, `tools`, `tool_choice` or the input format before the first input. The server echoes effective settings. |
| `input_audio_buffer.append` | Client | `audio` contains base64 mono little-endian PCM16. The default is 24 kHz. Set `session.audio.input.format` to `{"type":"audio/pcm","rate":16000}` for 16 kHz. |
| `input_audio_buffer.clear` → `input_audio_buffer.cleared` | Client → server | Discard pending samples that have not formed a full frame. |
| `input_audio_buffer.speech_started`, `input_audio_buffer.speech_stopped` | Server | `item_id` and `audio_start_ms` or `audio_end_ms` on the input clock. During a reply, speech start signals an interruption. |
| `conversation.item.create` | Client | Send a user `message` with `input_text` and optionally one `input_image` with an `image_url` data URL, or a `function_call_output` with `call_id` and `output`. |
| `conversation.item.created`, `conversation.item.added`, `conversation.item.done` | Server | Acknowledge a user message or tool result with the same `item.id`. A photo alone waits for the next spoken or typed question. |
| `response.create`, `response.cancel` | Client | Answer pending audio, a typed message or a staged photo, or stop the current response. |
| `conversation.item.truncate` | Client | Stop the active assistant `item_id` at `audio_end_ms`, or report where playback ended after the server stopped it (see [Playback](#playback)). |
| `response.created`, `response.output_item.added` | Server | Open the `response` and its assistant `item`. |
| `response.output_audio.delta`, `response.output_audio.done` | Server | `delta` contains base64 PCM16 at `rate` Hz, spanning `sample_start` through `sample_end` (exclusive). The done event closes the stream. |
| `response.output_audio_transcript.delta`, `response.output_audio_transcript.done` | Server | `delta` carries new text and `text` the running transcript. The final `transcript` includes the played prefix length in `played_samples` when known. |
| `response.function_call_arguments.done` | Server | `name`, `call_id` and a JSON string in `arguments` |
| `response.output_item.done`, `response.done` | Server | Final `item` and `response.output`. Check `response.status` for `completed`, `cancelled` or `failed`. Cancellation gives `status_details.reason`, failure gives `status_details.error.code`. Both include `status_details.edgeinstant_reason`. |
| `error` | Server | `error.type`, `error.code` and `error.message` |

For speech, send audio continuously, including silence. The server detects turns and returns speech with a transcript. For automatic turn detection, keep sending silence after the question. You can also request a reply to pending microphone audio with `response.create`. The endpoint ignores `input_audio_buffer.commit` and says so once per connection with `edgeinstant.client_event.ignored`. It does not implement client-configured turn detection, voice selection, input transcription or conversation item management beyond the operations above.

## EdgeInstant events

| Event | Sent by | Meaning and fields |
| --- | --- | --- |
| `edgeinstant.session.ignored_fields` | Server | `fields` lists unsupported session settings and `message` explains the action. |
| `edgeinstant.client_event.ignored` | Server | `client_event` names a client event the server accepted without acting on it, such as `input_audio_buffer.commit`. Sent once per connection. |
| `edgeinstant.decision` | Server | Turn-taking decision and probabilities. At rest, answer, listen or ignore. During playback or a tool wait, yield, continue or ignore. |
| `edgeinstant.backchannel` | Server | A short acknowledgment in `audio` (base64 PCM16 at `rate` Hz) |
| `edgeinstant.camera.frame`, `edgeinstant.camera.stop` | Client | Append an `image` data URL or close the current camera window. |
| `edgeinstant.playback.stop_requested` | Server | The server is stopping the reply for `turn`. Stop playback and send `conversation.item.truncate`. |
| `edgeinstant.function_calls.cancelled` | Server | Cancel outstanding work for `call_ids`. The event carries `turn`, `response_id` and `reason`. |
| `edgeinstant.function_call_output.timeout`, `edgeinstant.function_call_output.discarded` | Server | The result for `call_id` missed its deadline or is no longer needed. |
| `edgeinstant.history.compacted`, `edgeinstant.media_budget` | Server | The conversation reached a history or media budget. |

## Playback

The server tracks playback for every client. It assumes the client starts each audio chunk about 50 ms after it arrives, or right after the previous one, and plays it in real time, and it judges speech during playback by that.

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server
    S->>C: response.output_audio.delta
    C->>S: microphone audio (the user interrupts)
    S->>C: input_audio_buffer.speech_started
    S->>C: edgeinstant.playback.stop_requested
    Note over C: stop playback
    C->>S: conversation.item.truncate (audio_end_ms)
    S->>C: response.done
```

When the server stops a reply, it sends `edgeinstant.playback.stop_requested`, and `input_audio_buffer.speech_started` if the user's speech caused it.

- Stop playback and send `conversation.item.truncate` with the assistant `item_id`, `content_index` 0 and `audio_end_ms`, the audio actually played.
- The server waits up to 300 ms for it, otherwise keeps its own estimate, and commits only the heard part of the reply to the conversation history.
- The server cannot move the heard point back past a chunk it already counts as played, so keep the output buffer short.

To stop a reply yourself, send `conversation.item.truncate` the same way, or `response.cancel`. Wait for `response.done` before the next `response.create`. As in the Realtime API, one sent while a reply is still stopping returns `conversation_already_has_active_response`, and its typed message is kept.

See the [browser demo](../../edgeinstant/demo/README.md) and [recorded audio client](../../examples/stream_wav.py).

Deprecated, to be removed in the next major version: the 2.0.0 subprotocol `edgeinstant.duplex.v1` and its client reports `edgeinstant.playback.state`, `edgeinstant.playback.ack` and `edgeinstant.playback.stopped`. The server still accepts them. It ignores `state` and `ack`, since it tracks playback itself, and reads `stopped` (`turn`, `sample_end`) as a truncate, so an unrequested `stopped` now stops the reply.

## Tool calls

Before the first input, send `session.update` and wait for `session.updated`. Later updates before input keep omitted settings. Open a new connection to change settings after input.

```json
{"type":"session.update","session":{"type":"realtime","tools":[{"type":"function","name":"get_local_time","description":"Read the current time on this device.","parameters":{"type":"object","properties":{},"additionalProperties":false}}]}}
```

- Declare up to 32 functions with unique names matching `[a-zA-Z0-9_-]{1,64}`. Flat declarations and the nested `function` form used in Chat Completions both work. Choose `auto` (default) or `none` for `tool_choice`. Other values select `auto` and trigger an ignored-fields notice.
- `instructions` replaces the system prompt in `duplex_config.reply_prompt`, including its language and read-aloud guidance. An empty string removes the prompt.
- `tool_timeout_seconds` defaults to 15 (range 1–300). `max_tool_result_tokens` defaults to 1,024 (range 1–16,384) for all results in one turn. The session reserves this space while tools are active.

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server
    C->>S: microphone audio
    S->>C: response.function_call_arguments.done
    S->>C: response.done
    Note over C: run the function, keep streaming audio
    C->>S: conversation.item.create (function_call_output)
    Note over S: waits for playback to end
    S->>C: the next response, with the spoken answer
```

On `response.function_call_arguments.done`, validate the arguments and authorize the action locally. Run the function and send its result as a string with the matching `call_id`.

```json
{"type":"conversation.item.create","item":{"type":"function_call_output","call_id":"call_abc","output":"14:30 UTC"}}
```

Each function call also appears in `response.output_item.added` and `response.output_item.done`. The calling response ends with `response.done` when generation finishes, even if the client is still playing audio or running a tool. For these responses the transcript can omit `played_samples`.

**Automatic turn detection.** Return the results and keep streaming audio. There is no need to send `response.create`.

**Manual replies.** If you use `response.create` to request replies to microphone audio, send it once for each tool-calling response as well:

1. Wait for that response’s `response.done`.
2. Send all its tool results.
3. Send `response.create`. The server treats it as the automatic continuation. Skipping it can cause the first manual request for the next spoken question to be ignored.

**While tools run**, keep streaming.

- Results can arrive in any order. The server groups them in call order and starts the next response automatically once playback ends. A call-only response can end with zero samples.
- All calls share one deadline. The server fills in an error for each missing result and continues the reply.
- During a silent wait the server uses the listening trigger to detect a pause in new speech. The turn-taking head then decides whether to yield, as it does during playback.
- A yield decision cancels pending calls. Discard late results and cancel outstanding work where possible.

See the [clock client](../../examples/tool_call_client.py).

## Microphone and camera

`session.edgeinstant` includes `channels`, `input_rate`, `output_rate`, `frame_samples`, `image_types`, `limits` and `camera`. Instead of JSON audio, the browser sends binary mono PCM16 frames of exactly `frame_samples` at `input_rate` and uses `limits.speech_rms` to estimate when speech begins.

Camera-enabled packages also announce `camera.fps`, `camera.max_pixels` and `camera.max_frames`. Send each sampled image as `{"type":"edgeinstant.camera.frame","image":"data:image/jpeg;base64,..."}`.

- **Order.** Keep camera frames in capture order. With the microphone active, send them between PCM messages to align them with the audio.
- **Pairs.** The server keeps fixed pairs of frames, up to the configured `camera.max_frames` limit, and applies a nominal schedule at the configured frame rate. A frame waits for its partner before becoming available to a question. A small allowance for early arrivals absorbs network and timer jitter without moving later sampling intervals earlier.
- **During a reply.** The server can defer camera encoding until enough audio is buffered, keeping the latest queued frame.
- **Voice questions** can use frames captured anywhere in their user audio block, including before speech onset, within the configured duration limit.
- **Text questions.** With the microphone off, the latest camera window is available to a text question.

Camera frames alone do not open a reply.

The microphone can stay open for as long as you like. After about a minute of silence the session keeps only the latest part of it. Speech that got no answer, such as a conversation nearby, stays available to the next question for several minutes.

Once a reply ends, the session keeps up to eight seconds of that turn’s video, starting at a two-second boundary. It also keeps the full audio embeddings, uploaded photos and the part of the reply you heard. Under pressure the session removes older video first, keeping video from the last two turns. If it needs more space it evicts complete turns, oldest first. To start without earlier pictures or conversation history, reconnect.

When capture stops, send `{"type":"edgeinstant.camera.stop"}` in the same WebSocket stream, even if the microphone is off. This drops queued captures, the unpaired frame and the current camera window. A new capture starts a fresh pair. Earlier conversation turns and uploaded photos remain available under the usual history budget.
