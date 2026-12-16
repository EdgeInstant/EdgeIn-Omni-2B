"""Shared chat completion handlers and request admission."""

import asyncio
import base64
from functools import partial
import json
import logging
import time
from uuid import uuid4

from aiohttp import ClientSession, DummyCookieJar, TCPConnector, web

from .engine import wav_bytes
from .inputs import RequestError, boolean, object_value
from .media import inline_remote_media
from .protocol import chat_options

LOG = logging.getLogger(__name__)
STATE = web.AppKey("edgeinstant.state")
SENTINEL = object()
# Keep the original service limit to bound request bodies, media preparation
# and streams sharing the local serial model executor.
DEFAULT_HTTP_LIMIT = 4


def failure(message, status, code):
    return web.json_response(dict(error=dict(message=message, type=code, code=code)), status=status)


@web.middleware
async def errors(request, handler):
    try:
        response = await handler(request)
    except RequestError as error:
        response = failure(str(error), error.status, error.code)
    except web.HTTPRequestEntityTooLarge:
        response = failure("JSON body exceeds 36 MiB", 413, "request_too_large")
    except (web.HTTPException, ConnectionError, asyncio.CancelledError):
        raise
    except Exception:
        LOG.exception("Request failed at %s", request.path)
        response = failure("Inference or transport failed", 500, "server_error")
    return response


async def body(request):
    if request.content_type != "application/json" or request.headers.get("Content-Encoding", "identity") != "identity":
        raise RequestError("Send uncompressed application/json", 415)
    try:
        parsed = await request.json()
    except (ValueError, RecursionError) as error:
        raise RequestError("Invalid JSON body") from error
    return object_value(parsed, "request body")


async def call_in_thread(fn, *args, inference=None, release_inflight=None, **kwargs):
    if inference is not None:
        fn = partial(inference.run, fn)
    work = asyncio.create_task(asyncio.to_thread(fn, *args, **kwargs))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        if inference is not None:
            inference.cancel()
            if release_inflight is not None:
                release_inflight()
        await asyncio.gather(work, return_exceptions=True)
        raise


def aggregate(events):
    text, calls, finish, pcm = [], None, None, bytearray()
    for kind, value in events:
        if kind == "text":
            text.append(value)
        elif kind == "tool_calls":
            calls = value
        elif kind == "audio":
            pcm.extend(value)
        elif kind == "finish":
            finish = value
    return "".join(text), calls, finish, bytes(pcm)


def usage(prompt, generated):
    return dict(prompt_tokens=prompt, completion_tokens=generated, total_tokens=prompt + generated)


async def sse(response, item):
    data = item if item == "[DONE]" else json.dumps(item, ensure_ascii=False, separators=(",", ":"))
    await response.write(f"data: {data}\n\n".encode())


async def local_chat(request, options, video_audio, stream_usage, settings):
    messages, tools, schemas, limit, temperature, stream, speech, audio_format = options
    app = request.app[STATE]
    engine = app.engine
    infer = partial(call_in_thread, inference=engine.inference_request(),
                    release_inflight=request["release_http"])
    info = dict(id=f"chatcmpl-{uuid4().hex}", created=int(time.time()), model=app.model)
    events = engine.complete(messages, tools, schemas, limit, temperature, speech,
                             settings=settings, video_audio=video_audio)
    if not stream:
        text, calls, (reason, prompt, generated), pcm = await infer(aggregate, events)
        message = dict(role="assistant", content=text or None)
        if calls:
            message["tool_calls"] = calls
        if speech and pcm:
            if audio_format == "wav":
                pcm = wav_bytes(pcm, engine.rate)
            message["audio"] = dict(id=f"audio_{uuid4().hex}", data=base64.b64encode(pcm).decode(),
                                    transcript=text, expires_at=int(time.time())+3600)
        return web.json_response(dict(**info, object="chat.completion",
                                      choices=[dict(index=0, message=message, finish_reason=reason)],
                                      usage=usage(prompt, generated)))

    def chunk(delta, finish=None):
        return dict(**info, object="chat.completion.chunk", choices=[dict(index=0, delta=delta, finish_reason=finish)])

    response = web.StreamResponse(headers={"Content-Type": "text/event-stream",
                                           "Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    audio_id = f"audio_{uuid4().hex}"
    audio_sent = False
    try:
        # Validate and prefill before committing the HTTP status.
        event = await infer(next, events, SENTINEL)
        await response.prepare(request)
        await sse(response, chunk({"role": "assistant"}))
        while event is not SENTINEL:
            kind, value = event
            if kind == "text":
                delta = {"content": value}
                if speech:
                    delta["audio"] = dict(id=audio_id, transcript=value)
                await sse(response, chunk(delta))
            elif kind == "audio":
                audio_sent = True
                await sse(response, chunk({"audio": dict(id=audio_id, data=base64.b64encode(value).decode())}))
            elif kind == "tool_calls":
                await sse(response, chunk({"tool_calls": [dict(index=i, **call) for i, call in enumerate(value)]}))
            elif kind == "finish":
                reason, prompt, generated = value
                if audio_sent:
                    await sse(response, chunk({"audio": dict(expires_at=int(time.time()))}))
                await sse(response, chunk({}, reason))
                if stream_usage:
                    await sse(response, dict(**info, object="chat.completion.chunk", choices=[],
                                             usage=usage(prompt, generated)))
            event = await infer(next, events, SENTINEL)
        await sse(response, "[DONE]")
    except Exception:
        if not response.prepared:
            raise
        if request.transport is None or request.transport.is_closing():
            return response
        LOG.exception("SSE generation failed")
        await sse(response, {"error": {"type": "server_error", "message": "Streaming inference failed"}})
    finally:
        await call_in_thread(events.close)
    return response


async def media_context(application):
    async with ClientSession(connector=TCPConnector(force_close=True), cookie_jar=DummyCookieJar(),
                             trust_env=False, auto_decompress=False) as session:
        application[STATE].media_session = session
        yield


def admit(handler, state, http_limit):
    async def admitted(request):
        if state.http_active >= http_limit:
            raise RequestError("HTTP inference capacity is full", 503, "http_capacity")
        state.http_active += 1
        released = False

        def release():
            nonlocal released
            if not released:
                state.http_active -= 1
                released = True

        request["release_http"] = release
        try:
            return await handler(request)
        finally:
            release()

    return admitted


async def chat_request(request):
    payload = await body(request)
    options = chat_options(payload, request.app[STATE].model)
    mm = object_value(payload.get("mm_processor_kwargs", {}), "mm_processor_kwargs")
    video_audio = boolean(mm.get("use_audio_in_video", False), "use_audio_in_video")
    stream_options = object_value(payload.get("stream_options", {}), "stream_options")
    stream_usage = boolean(stream_options.get("include_usage", False), "include_usage")
    return payload, options, video_audio, stream_usage


async def post_chat(request):
    app = request.app[STATE]
    _, options, video_audio, stream_usage = await chat_request(request)
    await inline_remote_media(options[0], app.media_session)
    return await local_chat(request, options, video_audio, stream_usage, app.settings())
