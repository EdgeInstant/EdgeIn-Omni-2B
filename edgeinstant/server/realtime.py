"""The /v1/realtime WebSocket protocol.

Event names follow the OpenAI Realtime API where an event means the same thing; events that only EdgeInstant has
carry the ``edgeinstant.`` prefix. The runtime keeps its own event names; this module translates them.
"""

import asyncio
import base64
import binascii
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
from functools import partial
import json
import logging
from queue import Full
from time import monotonic
from uuid import uuid4

from aiohttp import WSMsgType, web
import numpy as np

from edgeinstant.runtime import Transport
from edgeinstant.runtime.duplex import TOOL_RESULT_TOKENS, TOOL_TIMEOUT_SECONDS
from edgeinstant.runtime.audio_ring import pcm16

from .inputs import DEMO_LIMITS, IMAGE_TYPES, MAX_WS, RequestError, data_url, image, integer, object_value, string
from .protocol import MAX_TEXT, tool_calls, tool_schemas

LOG = logging.getLogger(__name__)
# Deprecated: 2.0.0 clients negotiated this to report playback. It is still selected when offered and changes
# nothing; their reports map onto the server's own playback tracking (see Protocol.decode). Remove in 3.0.
SUBPROTOCOL = "edgeinstant.duplex.v1"
# The server assumes a client starts playing a chunk this long after it arrives (start buffer and output latency),
# so its confirmed position trails the client and a truncate can move the heard point earlier as well as later.
PLAYBACK_LEAD = .05
# How long the server waits for a client's conversation.item.truncate after it stops a reply before it falls back
# on its own playback estimate. About one network round trip; the user is still speaking while it runs.
TRUNCATE_WAIT = .3
# Stops that end a reply because something went wrong rather than because the user or client cut it short.
FAILED_STOPS = frozenset({"error", "tool_result_too_large"})
SESSION_FIELDS = frozenset({
    "type", "instructions", "tools", "tool_choice", "tool_timeout_seconds", "max_tool_result_tokens",
    "audio",
})
# input_audio_buffer.append carries PCM16 at 24 kHz unless the session asks for the microphone rate.
APPEND_RATES = (16000, 24000)
# Stops caused by the user's speech; Realtime clients learn of them through input_audio_buffer.speech_started.
# Commands waiting for room in the session's input queue (about a minute of microphone frames).
MAX_PENDING = 400
SPEECH_STOPS = frozenset({"yield", "speech_before_playback"})
# Runtime events without an OpenAI Realtime counterpart.
OWN_EVENTS = {
    "backchannel": "edgeinstant.backchannel",
    "decision": "edgeinstant.decision",
    "history_compacted": "edgeinstant.history.compacted",
    "image.accepted": "edgeinstant.image.accepted",
    "media_budget": "edgeinstant.media_budget",
    "stop_requested": "edgeinstant.playback.stop_requested",
    "response.function_call_output.timeout": "edgeinstant.function_call_output.timeout",
    "response.function_call_output.discarded": "edgeinstant.function_call_output.discarded",
}


def _id(prefix):
    return f"{prefix}_{uuid4().hex}"


class Channel:
    """Translate protocol commands into the runtime session interface."""

    def __init__(self, session):
        self.session = session
        self._message = None  # User text (and image) waiting for response.create

    def execute(self, action, payload):
        session = self.session
        if action == "feed":
            raw, playing = payload
            frame = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
            return session.feed(frame, playing=playing)
        if action == "update":
            instructions, tools, schemas, timeout, result_tokens = payload
            return session.update(instructions=instructions, tools=tools, tool_timeout_seconds=timeout,
                                  max_tool_result_tokens=result_tokens,
                                  parse_calls=partial(tool_calls, schemas=schemas))
        if action == "tool_output":
            call_id, output = payload
            events = session.tool_output(call_id, output)
            for event in events:
                if event["type"] == "conversation.item.created":
                    event["item"] = dict(event["item"], output=output)
            return events
        if action == "message":
            text, picture = payload
            events = []
            if text is None:
                # An image alone is staged for the next spoken or typed turn.
                events = [event for event in session.stage_image(picture) if event["type"] != "image.accepted"]
                if any(event["type"] == "error" for event in events):
                    return events
            else:
                held_text, held_picture = self._message or ("", None)
                self._message = "\n".join(filter(None, (held_text, text))), picture or held_picture
            content = ([dict(type="input_text", text=text)] if text else []) + (
                [dict(type="input_image")] if picture is not None else [])
            return [*events, dict(type="conversation.item.created", item=dict(type="message", role="user",
                                                                               content=content))]
        if action == "respond":
            # Reply to the typed message, or to a staged image and any unanswered microphone audio.
            if self._message is None:
                return session.user(respond=True)
            (text, picture), self._message = self._message, None
            events = session.user(text, image=picture, respond=True)
            if any(event.get("code") == "turn_busy" for event in events):
                self._message = text, picture  # Keep it for the next response.create.
            return events
        if action == "camera_stop":
            return session.stop_camera()
        if action == "camera":
            picture, captured = payload
            return session.stage_camera_frame(picture, captured=captured)
        if action == "ack":
            return session.acknowledge(*payload)
        if action == "truncate":
            # conversation.item.truncate or the server's own playback estimate: stop this reply where it was heard.
            turn, end = payload
            reply = session.reply
            if reply is None or reply.number != turn:
                return []
            events = []
            if reply.stop_reason is None:
                events = session.interrupt()
                if session.reply is None:
                    return events
            # A client's clock and the server's estimate can disagree by a chunk; stay inside the emitted range.
            end = min(max(end, reply.voice.played), reply.voice.emitted)
            return [*events, *session.confirm_stop(turn, end)]
        return session.interrupt()


@dataclass
class _Reply:
    response_id: str
    item_id: str
    text: str = ""
    outputs: list = field(default_factory=list)
    closed: bool = False  # A response that called functions ends with its generation; results start a new one


class _Resampler:
    """Stream mono samples from 24 kHz to 16 kHz (up 2, low-pass, down 3) without seams between chunks."""

    def __init__(self):
        from scipy.signal import firwin

        self.taps = 2 * firwin(64, 1 / 3)
        self.state = np.zeros(len(self.taps) - 1)
        self.offset = 0

    def __call__(self, samples):
        from scipy.signal import lfilter

        up = np.zeros(2 * len(samples))
        up[::2] = samples
        out, self.state = lfilter(self.taps, 1.0, up, zi=self.state)
        picked = out[(-self.offset) % 3::3]
        self.offset += len(up)
        return picked


class Protocol:
    """One connection's translation between WebSocket messages, runtime commands and runtime events."""

    def __init__(self, session_id, *, frame_samples, input_rate, output_rate, details):
        self.session_id = session_id
        self.frame_samples = frame_samples
        self.input_rate = input_rate
        self.output_rate = output_rate
        self.details = details
        self.append_rate = 24000
        self._samples = np.zeros(0, dtype=np.float32)
        self._resampler = None
        self._replies = {}
        self._items = {}
        self._echoes = []
        # Realtime clients send response.create after returning tool results; the server continues by itself.
        self._continuations = 0
        self._commit_noted = False
        self._speech = None  # [item_id, reported] for the current user utterance
        # Fields a later session.update leaves out keep their earlier values, as in the OpenAI Realtime API.
        self._config = dict(tools=[], tool_choice="auto", tool_timeout_seconds=TOOL_TIMEOUT_SECONDS,
                            max_tool_result_tokens=TOOL_RESULT_TOKENS)
        self._accepted = self._config  # The last configuration the runtime applied; a rejected update reverts to it

    def event(self, kind, **fields):
        return {"type": kind, "event_id": _id("event"), **fields}

    def error(self, message, code, *, kind="invalid_request_error", **extra):
        return self.event("error", error=dict(type=kind, code=code, message=message, **extra))

    def created(self):
        return self.event("session.created", session=dict(
            id=self.session_id, object="realtime.session", type="realtime", **self._audio(), edgeinstant=self.details))

    def _audio(self):
        return dict(audio=dict(input=dict(format=dict(type="audio/pcm", rate=self.append_rate)),
                               output=dict(format=dict(type="audio/pcm", rate=self.output_rate))))

    # Client messages

    def decode(self, message, playing):
        """Return runtime commands and immediate events for one WebSocket message."""
        if message.type == WSMsgType.BINARY:
            if len(message.data) != 2 * self.frame_samples:
                raise RequestError(f"Binary microphone frames must contain {2 * self.frame_samples} bytes of mono PCM16")
            return [("feed", (message.data, playing))], []
        try:
            value = object_value(json.loads(message.data), "WebSocket message")
        except (json.JSONDecodeError, RecursionError) as error:
            raise RequestError("Invalid WebSocket JSON") from error
        kind = value.get("type")
        if kind == "input_audio_buffer.append":
            return self._append(value.get("audio"), playing), []
        if kind == "input_audio_buffer.commit":
            # Clients written for client-side turn detection send this before response.create. The server detects
            # turns itself and response.create answers the pending audio, so it is accepted and noted once.
            if self._commit_noted:
                return [], []
            self._commit_noted = True
            return [], [self.event("edgeinstant.client_event.ignored", client_event=kind,
                                   message="The server detects turns itself; send response.create to answer pending audio")]
        if kind == "input_audio_buffer.clear":
            self._samples = np.zeros(0, dtype=np.float32)
            return [], [self.event("input_audio_buffer.cleared")]
        if kind == "session.update":
            return self._session_update(object_value(value.get("session"), "session"))
        if kind == "conversation.item.create":
            command = self._item(object_value(value.get("item"), "item"))
            if command[0] == "message":
                self._continuations = 0
            return [command], []
        if kind == "conversation.item.truncate":
            turn = self._items.get(value.get("item_id"))
            if turn is None:
                return [], []  # The response already finished; nothing to cut.
            end_ms = integer(value.get("audio_end_ms"), "audio_end_ms", 0, 10_000_000)
            return [("truncate", (turn, end_ms * self.output_rate // 1000))], []
        if kind in ("edgeinstant.playback.state", "edgeinstant.playback.ack"):
            return [], []  # Deprecated 2.0.0 reports: the server follows playback itself.
        if kind == "edgeinstant.playback.stopped":  # Deprecated 2.0.0 form of conversation.item.truncate.
            turn = integer(value.get("turn"), "turn", 1, 1_000_000)
            return [("truncate", (turn, integer(value.get("sample_end"), "sample_end", 0, 10_000_000)))], []
        if kind == "response.create":
            if self._continuations:
                self._continuations -= 1
                return [], []
            return [("respond", None)], []
        if kind == "response.cancel":
            return [("cancel", None)], []
        if kind == "edgeinstant.camera.stop":
            return [("camera_stop", None)], []
        if kind == "edgeinstant.camera.frame":
            if not isinstance(value.get("image"), str):
                raise RequestError("Provide an inline camera frame")
            return [("camera", value["image"])], []
        raise RequestError(f"Unsupported WebSocket message type {str(kind)[:64]!r}", code="unsupported_event")

    def _append(self, audio, playing):
        try:
            raw = base64.b64decode(string(audio, "audio", MAX_WS), validate=True)
        except binascii.Error as error:
            raise RequestError("audio must be base64 PCM16") from error
        samples = np.frombuffer(raw[:len(raw) // 2 * 2], dtype="<i2").astype(np.float32) / 32768
        if self.append_rate != self.input_rate:
            self._resampler = self._resampler or _Resampler()
            samples = self._resampler(samples).astype(np.float32)
        self._samples = np.concatenate((self._samples, samples))
        frames = len(self._samples) // self.frame_samples
        chunks, self._samples = np.split(self._samples, [frames * self.frame_samples])
        return [("feed", (pcm16(frame), playing)) for frame in chunks.reshape(frames, self.frame_samples)]

    def _session_update(self, session):
        ignored = sorted(set(session) - SESSION_FIELDS)
        if session.get("type", "realtime") != "realtime":
            raise RequestError("session.type must be realtime")
        config = {**self._config, **{key: session[key] for key in self._config if key in session}}
        tools = config["tools"]
        if not isinstance(tools, list):
            raise RequestError("tools must be an array")
        choice = config["tool_choice"]
        if choice not in ("auto", "none"):
            ignored.append("tool_choice")
            choice = config["tool_choice"] = "auto"
        declared = [] if choice == "none" else [function_tool(tool) for tool in tools]
        schemas = tool_schemas(declared)
        if choice == "none":
            tool_schemas([function_tool(tool) for tool in tools])  # Still reject malformed definitions.
        timeout = config["tool_timeout_seconds"]
        if type(timeout) not in (int, float) or not 1 <= timeout <= 300:
            raise RequestError("tool_timeout_seconds must be a number from 1 to 300")
        result_tokens = integer(config["max_tool_result_tokens"], "max_tool_result_tokens", 1, 16384)
        instructions = session.get("instructions")
        if instructions is not None:
            string(instructions, "instructions", MAX_TEXT)
        rate = self.append_rate
        audio = session.get("audio")
        if audio is not None:
            audio = object_value(audio, "audio")
            ignored += [f"audio.{key}" for key in sorted(set(audio) - {"input"})]
            source = object_value(audio.get("input", {}), "audio.input")
            ignored += [f"audio.input.{key}" for key in sorted(set(source) - {"format"})]
            if "format" in source:
                form = object_value(source["format"], "audio.input.format")
                rate = form.get("rate", 24000)
                if form.get("type", "audio/pcm") != "audio/pcm" or rate not in APPEND_RATES:
                    raise RequestError("audio.input.format must be audio/pcm at 16000 or 24000 Hz")
        if rate != self.append_rate:
            self.append_rate, self._resampler = rate, None
            self._samples = np.zeros(0, dtype=np.float32)
        self._config = config
        self._echoes.append((dict(type="realtime", tools=tools, tool_choice=choice, **self._audio()), config))
        notices = [self.event("edgeinstant.session.ignored_fields", fields=ignored,
                              message="These session fields are not supported and were ignored")] if ignored else []
        return [("update", (instructions, declared, schemas, float(timeout), result_tokens))], notices

    def _item(self, item):
        kind = item.get("type")
        if kind == "function_call_output":
            return "tool_output", (string(item.get("call_id"), "call_id", 80), string(item.get("output"), "output", MAX_TEXT))
        if kind != "message" or item.get("role") != "user":
            raise RequestError("conversation.item.create accepts a user message or a function_call_output")
        content = item.get("content")
        if not isinstance(content, list) or not content:
            raise RequestError("A user message needs a content array")
        texts, picture = [], None
        for part in content:
            part = object_value(part, "content part")
            if part.get("type") == "input_text":
                texts.append(string(part.get("text"), "text", 4000))
            elif part.get("type") == "input_image" and picture is None:
                url = part.get("image_url")
                picture = url.get("url") if isinstance(url, dict) else url
                string(picture, "image_url", MAX_WS)
            else:
                raise RequestError("Message content supports input_text and one input_image")
        text = " ".join(texts).strip()
        if not text and picture is None:
            raise RequestError("Provide text or an inline image")
        return "message", (text or None, picture)

    # Runtime events

    def encode(self, events):
        for event in events:
            yield from self._encode(dict(event))

    def _encode(self, event):
        kind = event.pop("type")
        turn = event.get("turn")
        reply = self._replies.get(turn)
        if kind == "start":
            reply = self._replies[turn] = _Reply(_id("resp"), _id("item"))
            self._items[reply.item_id] = turn
            yield self.event("response.created", turn=turn, response=dict(
                id=reply.response_id, object="realtime.response", status="in_progress", output=[]))
            yield self.event("response.output_item.added", turn=turn, response_id=reply.response_id, output_index=0,
                             item=self._message(reply, "in_progress"))
        elif kind == "text" and reply is not None:
            text = event["text"]
            delta = text[len(reply.text):] if text.startswith(reply.text) else text
            reply.text = text
            yield self.event("response.output_audio_transcript.delta", turn=turn, response_id=reply.response_id,
                             item_id=reply.item_id, output_index=0, content_index=0, delta=delta, text=text)
        elif kind == "audio" and reply is not None:
            yield self.event("response.output_audio.delta", turn=turn, response_id=reply.response_id,
                             item_id=reply.item_id, output_index=0, content_index=0,
                             delta=base64.b64encode(pcm16(event["pcm"])).decode("ascii"),
                             rate=event.get("rate", self.output_rate), sample_start=event["sample_start"],
                             sample_end=event["sample_end"])
        elif kind == "response.function_call_arguments.done":
            item = dict(id=_id("item"), object="realtime.item", type="function_call", call_id=event["call_id"],
                        name=event["name"], arguments=event["arguments"], status="completed")
            response_id = reply.response_id if reply else None
            if reply is not None:
                reply.outputs.append(item)
            index = len(reply.outputs) if reply else 0
            ids = dict(turn=turn, response_id=response_id, output_index=index)
            yield self.event("response.output_item.added", **ids, item=dict(item, arguments="", status="in_progress"))
            yield self.event(kind, **ids, item_id=item["id"], call_id=item["call_id"], name=item["name"],
                             arguments=item["arguments"])
            yield self.event("response.output_item.done", **ids, item=item)
        elif kind == "tool_calls_generated" and reply is not None:
            # As in the Realtime API, a response that calls functions ends when its generation does. The results
            # start a new response by themselves; the response.create a client sends for it is not repeated.
            yield from self._finish(dict(turn=turn, text=reply.text, played_samples=None), reply, "completed")
            reply.closed = True
            self._continuations += 1
        elif kind in ("end", "stop"):
            if kind == "stop" and event["reason"] in SPEECH_STOPS:
                yield from self._speech_started(None)
            self._replies.pop(turn, None)
            if reply is not None:
                self._items.pop(reply.item_id, None)
            if reply is None or not reply.closed:
                status = "completed" if kind == "end" else "failed" if event["reason"] in FAILED_STOPS else "cancelled"
                yield from self._finish(event, reply, status)
            elif kind == "stop":
                # The calls of a finished response were dropped before their results arrived.
                self._continuations = max(0, self._continuations - 1)
                yield self.event("edgeinstant.function_calls.cancelled", turn=turn, response_id=reply.response_id,
                                 call_ids=[o["call_id"] for o in reply.outputs], reason=event["reason"])
        elif kind == "conversation.item.created":
            item = dict(id=_id("item"), object="realtime.item", status="completed", **event.pop("item"))
            for name in ("conversation.item.created", "conversation.item.added", "conversation.item.done"):
                yield self.event(name, item=item, **event)
        elif kind == "session.updated":
            echo, self._accepted = self._echoes.pop(0) if self._echoes else (dict(type="realtime", **self._audio()),
                                                                             self._accepted)
            applied = event["session"]
            yield self.event(kind, session=dict(echo, instructions=applied["instructions"],
                                                tool_timeout_seconds=applied["tool_timeout_seconds"],
                                                max_tool_result_tokens=applied["max_tool_result_tokens"]))
        elif kind == "speech_started":
            self._speech = [_id("item"), False, event["frame"]]
            if not self._replies:
                # During a response the server's own decision says whether speech interrupts it; Realtime clients
                # treat speech_started as an interruption, so it is sent then only once the server stops the reply.
                yield from self._speech_started(event["frame"])
        elif kind == "speech_stopped":
            if self._speech is not None and self._speech[1]:
                frame_ms = 1000 * self.frame_samples // self.input_rate
                yield self.event("input_audio_buffer.speech_stopped", item_id=self._speech[0],
                                 audio_end_ms=event["frame"] * frame_ms)
            self._speech = None
        elif kind == "stop_requested" and event["reason"] in SPEECH_STOPS:
            yield from self._speech_started(None)
            yield self.event(OWN_EVENTS[kind], response_id=reply.response_id if reply else None, **event)
        elif kind == "error":
            yield self._runtime_error(event)
        else:
            if kind == "backchannel":
                event["audio"] = base64.b64encode(event.pop("pcm")).decode("ascii")
            if reply is not None:
                event["response_id"] = reply.response_id
            yield self.event(OWN_EVENTS.get(kind, f"edgeinstant.{kind}"), **event)

    def _message(self, reply, status, transcript=None):
        content = [] if transcript is None else [dict(type="output_audio", transcript=transcript)]
        return dict(id=reply.item_id, object="realtime.item", type="message", role="assistant", status=status,
                    content=content)

    def _speech_started(self, frame):
        """Report the current utterance once: at its start when idle, or when it stops a response."""
        if self._speech is None:
            self._speech = [_id("item"), False, frame]
        if self._speech[1]:
            return
        self._speech[1] = True
        frame_ms = 1000 * self.frame_samples // self.input_rate
        start = self._speech[2] if self._speech[2] is not None else frame
        yield self.event("input_audio_buffer.speech_started", item_id=self._speech[0],
                         audio_start_ms=(start or 0) * frame_ms)

    def _finish(self, event, reply, status):
        turn, text = event["turn"], event["text"]
        if reply is None:
            reply = _Reply(_id("resp"), _id("item"))
        ids = dict(turn=turn, response_id=reply.response_id, item_id=reply.item_id, output_index=0)
        yield self.event("response.output_audio.done", **ids, content_index=0)
        transcript = dict(transcript=text)
        if event["played_samples"] is not None:
            transcript["played_samples"] = event["played_samples"]
        yield self.event("response.output_audio_transcript.done", **ids, content_index=0, **transcript)
        message = self._message(reply, "completed" if status == "completed" else "incomplete", text)
        yield self.event("response.output_item.done", turn=turn, response_id=reply.response_id, output_index=0,
                         item=message)
        response = dict(id=reply.response_id, object="realtime.response", status=status,
                        output=[message, *reply.outputs])
        if status == "cancelled":
            reason = event["reason"]
            response["status_details"] = dict(
                type="cancelled", reason="client_cancelled" if reason in ("requested", "close") else "turn_detected",
                edgeinstant_reason=reason)
        elif status == "failed":
            response["status_details"] = dict(type="failed", error=dict(type="server_error", code=event["reason"]),
                                              edgeinstant_reason=event["reason"])
        yield self.event("response.done", turn=turn, response=response)

    def _runtime_error(self, event):
        if event.get("operation") == "update" and self._echoes:
            self._echoes.pop(0)
            self._config = self._accepted
        if "code" not in event:
            LOG.error("Duplex session %s: %s", self.session_id, event)
            return self.error("Model or playback operation failed", "server_error", kind="server_error",
                              operation=event.get("operation"))
        details = {key: event[key] for key in ("operation",) if key in event}
        if event["code"] == "turn_busy":
            # response.create while a reply is active, reported with the OpenAI Realtime API's code and wording.
            active = next((reply.response_id for reply in self._replies.values() if not reply.closed), None)
            return self.error(f"Conversation already has an active response in progress{f': {active}' if active else ''}. "
                              "Wait until the response is finished before creating a new one.",
                              "conversation_already_has_active_response", **details)
        return self.error(event["message"], event["code"], **details)


def function_tool(tool):
    """Accept the flat Realtime-style function definition as well as the nested Chat Completions one."""
    tool = object_value(tool, "tool")
    if "function" in tool or tool.get("type") != "function":
        return tool
    return {"type": "function", "function": {key: value for key, value in tool.items() if key != "type"}}


def decode_command(channel, action, data=None, captured=None):
    """Decode inline images on the session worker, then run the command."""
    try:
        if action == "camera" or action == "message" and data[1] is not None:
            mime, raw = data_url(data[1] if action == "message" else data, IMAGE_TYPES)
            try:
                picture = image(mime, raw)
            except (OSError, ValueError) as error:
                raise RequestError("Unreadable image") from error
            data = (data[0], picture) if action == "message" else (picture, captured)
        return channel.execute(action, data)
    except RequestError as error:
        return [dict(type="error", message=str(error), code=error.code)]


async def _run_in_workers(workers, call, *args):
    work = asyncio.get_running_loop().run_in_executor(workers, copy_context().run, call, *args)
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        await asyncio.gather(work, return_exceptions=True)
        raise


class _Inbox:
    """Commands waiting for room in the session's input queue.

    A long input_audio_buffer.append yields many frames. Feeding produces no output to wake the connection loop,
    so a backlog retries on a short timer. Plain methods rather than a closure that schedules itself: such a
    closure is a reference cycle that keeps the channel, and with it the session and its GPU cache, alive after
    the connection closes until the cyclic garbage collector runs.
    """

    def __init__(self, transport, channel, loop):
        self.transport, self.channel, self.loop = transport, channel, loop
        self.pending = deque()
        self.retry = None

    def submit(self, action, data, captured=None):
        self.pending.append((action, data, captured))
        if self.retry is None:  # Behind a backlog the pending retry feeds this command in order.
            self.drain()

    def drain(self):
        """Feed what fits; keep at most one retry timer however many commands arrive during a backlog."""
        self._cancel_retry()
        while self.pending and not self.transport.done.is_set():
            try:
                self.transport.submit(decode_command, self.channel, *self.pending[0])
            except Full:
                self.retry = self.loop.call_later(.02, self._retried)
                return
            self.pending.popleft()

    def _retried(self):
        self.retry = None
        self.drain()

    def _cancel_retry(self):
        if self.retry is not None:
            self.retry.cancel()
            self.retry = None

    def close(self):
        self._cancel_retry()
        self.pending.clear()


class _Playback:
    """Follow the client's playback, assuming it plays each chunk in real time right after the previous one.

    When a reply stops, the client's conversation.item.truncate says where playback really ended. The server waits
    briefly for it after stopping a reply itself, and otherwise commits its own estimate.
    """

    def __init__(self, rate, submit):
        self.rate = rate
        self.submit = submit
        self.chunks = {}
        self.handles = {}
        self.waiting = {}  # turn -> timer that commits the server's estimate if no truncate arrives

    def playing(self):
        now = asyncio.get_running_loop().time()
        return any(chunks and chunks[0][0] <= now < chunks[-1][1] for chunks in self.chunks.values())

    def audio(self, turn, start, end):
        loop = asyncio.get_running_loop()
        chunks = self.chunks.setdefault(turn, [])
        begin = max(loop.time() + PLAYBACK_LEAD, chunks[-1][1] if chunks else 0)
        finish = begin + (end - start) / self.rate
        chunks.append((begin, finish, start, end))
        self.handles.setdefault(turn, []).append(loop.call_at(finish, self.submit, "ack", (turn, end)))

    def played(self, turn):
        now = asyncio.get_running_loop().time()
        played = 0
        for begin, finish, start, end in self.chunks.get(turn, ()):
            if begin <= now:
                played = end if finish <= now else start + int((now - begin) * self.rate)
        return played

    def stop(self, turn):
        """The server is stopping this reply: take the client's truncate if it comes soon, else the estimate."""
        sent = turn in self.chunks
        played = self.played(turn)
        self.finish(turn)
        if sent:
            self.waiting[turn] = asyncio.get_running_loop().call_later(TRUNCATE_WAIT, self.submit, "truncate", (turn, played))
        else:
            self.submit("truncate", (turn, played))  # No audio reached the client; there is nothing to correct.

    def truncate(self, turn, end):
        """The client stopped playing this reply at `end` samples."""
        self.finish(turn)
        self.submit("truncate", (turn, end))

    def finish(self, turn):
        for handle in (*self.handles.pop(turn, ()), self.waiting.pop(turn, None)):
            if handle is not None:
                handle.cancel()
        self.chunks.pop(turn, None)

    def close(self):
        for turn in {*self.handles, *self.waiting}:
            self.finish(turn)


class DuplexEndpoint:
    """Serve independent sessions on a bounded pool of resident workers."""

    def __init__(self, open_channel, timing, output_rate, *, channels=1):
        self.open_channel = open_channel
        self.timing = timing
        self.output_rate = output_rate
        self.channels = channels
        self.active = 0
        self.workers = ThreadPoolExecutor(max_workers=channels, thread_name_prefix="duplex")

    async def close(self, app):
        await asyncio.to_thread(self.workers.shutdown)

    async def _open(self, sid):
        """Open a session channel; if the client leaves meanwhile, close that session instead of abandoning it."""
        opening = asyncio.create_task(_run_in_workers(self.workers, self.open_channel, sid))
        try:
            return await asyncio.shield(opening)
        except asyncio.CancelledError:
            try:
                await asyncio.shield(self._close_opened(opening))
            finally:
                opening = None  # The traceback keeps this frame; it must not keep the session's GPU cache.
            raise

    async def _close_opened(self, opening):
        channel = await opening
        try:
            await _run_in_workers(self.workers, channel.session.close)
        except Exception:
            LOG.exception("Closing a session whose client left while it opened failed")

    async def _close(self, ws, transport, receiver, listener):
        try:
            pending = [task for task in (receiver, listener) if task is not None and not task.done()]
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        finally:
            try:
                if transport is not None and not transport.done.is_set():
                    transport.close()
                    await _run_in_workers(self.workers, transport.join)
            finally:
                self.active -= 1
                if ws.prepared and not ws.closed:
                    await ws.close()

    async def handle(self, request):
        origin = request.headers.get("Origin")
        if origin and origin not in {f"http://{request.host}", f"https://{request.host}"}:
            raise web.HTTPForbidden(text="WebSocket Origin must match the server")
        if self.active >= self.channels:
            raise web.HTTPServiceUnavailable(text="All realtime channels are occupied")
        ws = web.WebSocketResponse(protocols=(SUBPROTOCOL,), max_msg_size=MAX_WS,
                                   heartbeat=25, compress=False, autoclose=False)
        self.active += 1
        receiver = listener = transport = inbox = playback = None
        try:
            sid = _id("sess")
            channel = await self._open(sid)
            available = asyncio.Event()
            loop = asyncio.get_running_loop()
            transport = Transport(channel.session, worker_pool=self.workers,
                                  input_capacity=self.timing.input_queue, output_capacity=self.timing.output_queue,
                                  notify=lambda: loop.call_soon_threadsafe(available.set))
            await ws.prepare(request)
            camera = channel.session.camera
            protocol = Protocol(sid, frame_samples=self.timing.frame_samples, input_rate=self.timing.sample_rate,
                                output_rate=self.output_rate, details=dict(
                                    channels=self.channels, input_rate=self.timing.sample_rate,
                                    output_rate=self.output_rate, frame_samples=self.timing.frame_samples,
                                    limits=DEMO_LIMITS, image_types=tuple(IMAGE_TYPES),
                                    camera=dict(fps=camera.fps, max_pixels=camera.max_pixels,
                                                max_frames=camera.max_frames) if camera else None))

            inbox = _Inbox(transport, channel, loop)
            playback = _Playback(self.output_rate, inbox.submit)
            await ws.send_json(protocol.created())
            receiver = asyncio.create_task(ws.receive())
            listener = asyncio.create_task(available.wait())
            while True:
                await asyncio.wait((receiver, listener), return_when=asyncio.FIRST_COMPLETED)
                if receiver.done():
                    message = receiver.result()
                    if message.type not in (WSMsgType.TEXT, WSMsgType.BINARY):
                        break
                    receiver = asyncio.create_task(ws.receive())
                    try:
                        commands, notices = protocol.decode(message, playback.playing())
                        for event in notices:
                            await ws.send_json(event)
                        for action, data in commands:
                            if transport.done.is_set():
                                break
                            if action == "truncate":
                                playback.truncate(*data)
                            else:
                                inbox.submit(action, data, monotonic() if action == "camera" else None)
                        if len(inbox.pending) > MAX_PENDING:
                            await ws.send_json(protocol.error("Realtime input queue is full", "input_capacity"))
                            await ws.close(code=1013, message=b"input queue full")
                            break
                    except RequestError as error:
                        await ws.send_json(protocol.error(str(error), error.code))
                    except RuntimeError:
                        if not transport.done.is_set():
                            raise
                if listener.done():
                    available.clear()
                    inbox.drain()
                    for event in transport.poll():
                        kind = event["type"]
                        if kind == "audio":
                            playback.audio(event["turn"], event["sample_start"], event["sample_end"])
                        elif kind == "stop_requested":
                            playback.stop(event["turn"])
                        elif kind in ("end", "stop"):
                            playback.finish(event["turn"])
                        for message in protocol.encode([event]):
                            await ws.send_json(message)
                    if transport.done.is_set():
                        break
                    listener = asyncio.create_task(available.wait())
        except ConnectionError:
            pass
        except Exception:
            LOG.exception("Realtime connection failed")
            raise
        finally:
            for part in (inbox, playback):
                if part is not None:
                    part.close()
            await asyncio.shield(self._close(ws, transport, receiver, listener))
        return ws
