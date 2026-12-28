"""Run the local duplex web demo and HTTP chat service."""

import argparse
import asyncio
from dataclasses import dataclass
import gc
import logging
from os import environ
from pathlib import Path
import sys
from time import monotonic

from aiohttp import ClientSession, web

from edgeinstant.runtime import load
from edgeinstant.runtime.loader import CPU_FALLBACK, default_device

from .engine import Engine, ReplySettings
from .http import DEFAULT_HTTP_LIMIT, STATE, admit, errors, media_context, post_chat
from .media import MAX_BODY
from .realtime import Channel, DuplexEndpoint

DEMO = Path(__file__).resolve().parents[1] / "demo"


@dataclass
class _AppState:
    engine: Engine | None = None
    realtime: DuplexEndpoint | None = None
    model: str = "edgeinstant"
    http_active: int = 0
    media_session: ClientSession | None = None

    def attach(self, runtime, channels):
        backchannels = runtime.backchannels()

        def open_channel(_):
            return Channel(runtime.session(backchannels=backchannels))

        self.engine = Engine(runtime)
        self.realtime = DuplexEndpoint(open_channel, runtime.timing, self.engine.rate, channels=channels)

    async def handle(self, request):
        return await self.realtime.handle(request)

    async def close(self, app):
        if self.realtime is not None:
            await self.realtime.close(app)

    def settings(self) -> ReplySettings:
        return ReplySettings(**self.engine.config_defaults())


async def static(request):
    filename = request.match_info.get("filename", "index.html")
    return web.FileResponse(DEMO / filename, headers={
        "Cache-Control": "no-cache",
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "default-src 'self'; connect-src 'self' ws:; img-src 'self' blob:; frame-ancestors 'none'",
    })


def add_demo(app, endpoint):
    app.router.add_get("/", static)
    app.router.add_get(r"/{filename:app\.js|i18n\.js|mic\.js|style\.css}", static)
    # OpenAI Realtime SDKs connect to <base_url>/realtime.
    app.router.add_get("/v1/realtime", endpoint.handle)
    app.on_cleanup.append(endpoint.close)


async def health(request):
    return web.Response(text="ok")


@web.middleware
async def require_ready(request, handler):
    if request.path != "/healthz" and request.app[STATE].realtime is None:
        raise web.HTTPServiceUnavailable(text="warming up")
    return await handler(request)


def create_app(runtime=None, *, channels=1, loader=None):
    state = _AppState()

    async def startup():
        try:
            await asyncio.to_thread(lambda: state.attach(loader(), channels))
        except Exception:
            logging.exception("Model startup failed")
            raise web.GracefulExit()

    async def warmup(app):
        task = asyncio.create_task(startup())
        yield
        await task

    app = web.Application(client_max_size=MAX_BODY, middlewares=[errors, require_ready])
    app[STATE] = state
    if loader is None:
        state.attach(runtime, channels)
    else:
        app.cleanup_ctx.append(warmup)
    app.cleanup_ctx.append(media_context)
    app.router.add_get("/healthz", health)
    app.router.add_get("/readyz", health)
    app.router.add_post("/v1/chat/completions", admit(post_chat, state, DEFAULT_HTTP_LIMIT))
    add_demo(app, state)
    return app


def optimize_gc():
    """Keep full collections off the real-time path.

    Measured with four sessions for 40 minutes: without this, a full collection stalled every live session for
    250-330 ms about once per run; with it the worst state lag was 63 ms. In exchange, a reference cycle that holds a
    session lives until a rare full collection, so connections must release sessions by reference counting alone
    (tests/server/test_realtime_tools.py ConnectionRelease).
    """
    gc.collect()
    gc.freeze()
    young, middle, old = gc.get_threshold()
    gc.set_threshold(max(young, 20_000), middle, old)


def configure_cuda():
    """Set the standalone server's process policy before loading any weights."""
    import torch

    from edgeinstant.runtime.cuda_execution import allocator_settings

    if (
        "PYTORCH_ALLOC_CONF" not in environ
        and "PYTORCH_CUDA_ALLOC_CONF" not in environ
        and not any(torch.cuda.memory_reserved(index) for index in range(torch.cuda.device_count()))
    ):
        # Reuse contiguous space as the temporary audio convolution shapes change.
        allocator_settings()("expandable_segments:True")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1",
                        help="Listen address. The server has no authentication; listen beyond 127.0.0.1 only on a "
                             "trusted network")
    parser.add_argument("--port", type=int, default=18611)
    parser.add_argument("--device", help="Defaults to CUDA when available, otherwise CPU")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--channels", type=int, default=1)
    args = parser.parse_args(argv)
    if not 1 <= args.threads <= 16 or args.channels < 1:
        parser.error("Use 1–16 CPU threads and at least one channel")

    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = args.device or default_device()
    if args.device is None and device == "cpu":
        print(f"WARNING: {CPU_FALLBACK}", file=sys.stderr)
    if torch.device(device).type == "cuda":
        configure_cuda()

    quiet_transformers()
    origin = f"http://{'localhost' if args.host in ('0.0.0.0', '::') else args.host}:{args.port}"
    started = monotonic()

    def say(text):
        print(f"[{monotonic() - started:5.1f} s] {text}", file=sys.stderr, flush=True)

    def load_runtime():
        runtime = load(args.bundle, device, progress=say, sessions=args.channels)
        optimize_gc()
        say(f"Ready: {origin}")
        return runtime

    app = create_app(loader=load_runtime, channels=args.channels)
    say(f"Starting {args.bundle.name} on {device}; {origin}/readyz returns 503 until the model is loaded")
    web.run_app(app, host=args.host, port=args.port, access_log=None, handler_cancellation=True,
                auto_decompress=False, print=None)


def quiet_transformers():
    """Keep the CLI log to its own progress lines: no download or weight bars, no fallback notices.

    Only the CLI process changes these settings; library users keep the transformers defaults.
    """
    from transformers.utils import logging as transformers_logging

    transformers_logging.disable_progress_bar()
    transformers_logging.set_verbosity_error()
