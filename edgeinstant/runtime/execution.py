"""PyTorch model and acoustic execution."""

from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Condition, get_ident, local

import torch

@dataclass(eq=False)
class _StateRequest:
    inputs: tuple
    shape: tuple
    result: Future = field(default_factory=Future)

class AcousticExecutor:
    """Submit pending compatible windows as soon as the acoustic stream is free."""

    def __init__(self, executor, forward, *, sizes=(1,)):
        self._executor = executor
        self._forward = forward
        self._sizes = sizes
        self._gate = Condition()
        self._waiting = []
        self._running = False

    def reader(self, prepare, timing):
        def read(window, playing, flags, since):
            return self.read(prepare(window, timing), playing, flags, since)

        return read

    def _run(self, inputs):
        size = next(size for size in self._sizes if size >= len(inputs))
        padded = inputs + inputs[-1:] * (size - len(inputs))
        return self._executor.run("state_head", self._forward, padded)[:len(inputs)]

    def read(self, features, playing, flags, since):
        return self._read((features, playing, flags, since))

    def warmup(self, features, flags):
        # Largest first: the graphs share one memory pool, and the smaller ones then fit in what the largest took.
        for size in reversed(self._sizes):
            self._run([(features, False, flags, 0)] * size)

    def _read(self, inputs):
        if self._sizes == (1,):
            return self._run([inputs])[0]
        shape = (inputs[0].shape, len(inputs[2]))
        request = _StateRequest(inputs, shape)
        batch = None
        with self._gate:
            self._waiting.append(request)
            while not request.result.done():
                if self._running or self._waiting[0] is not request:
                    self._gate.wait()
                    continue
                batch = [item for item in self._waiting if item.shape == shape][:self._sizes[-1]]
                self._running = True
                for item in batch:
                    self._waiting.remove(item)
                break
        if batch is not None:
            try:
                readings = self._run([item.inputs for item in batch])
                for item, reading in zip(batch, readings, strict=True):
                    item.result.set_result(reading)
            except BaseException as error:
                for item in batch:
                    if not item.result.done():
                        item.result.set_exception(error)
            finally:
                with self._gate:
                    self._running = False
                    self._gate.notify_all()
        return request.result.result()


class ModelExecutor:
    """One inference operation at a time, giving waiting realtime work priority."""

    def __init__(self, *, device="cpu", finish_background=None, submit=None, acoustic_submit=None):
        self.device = torch.device(device)
        self._finish_background = finish_background
        self._submit = submit
        self._acoustic_submit = acoustic_submit
        self._gate = Condition()
        self._owner = None
        self._realtime = 0
        self._playback_waiting = 0
        self._realtime_waiting = 0
        self._mode = local()

    def rebuild_history(self, replay):
        self._run(replay, (), {}, history=True)

    def state_executor(self, forward, *, sizes):
        """Read acoustic windows here, or batch them on a separate device stream when one is configured."""
        if self._acoustic_submit is None:
            # CPU runs the configured single-window forward without padding.
            return AcousticExecutor(self, forward, sizes=tuple(sizes[:1]))
        return AcousticExecutor(ModelExecutor(device=self.device, submit=self._acoustic_submit()), forward,
                                sizes=tuple(sizes))

    @contextmanager
    def realtime(self):
        if getattr(self._mode, "realtime", False):
            yield
            return
        with self._gate:
            self._mode.realtime = True
            self._realtime += 1
        try:
            yield
        finally:
            with self._gate:
                self._mode.realtime = False
                self._realtime -= 1
                self._gate.notify_all()

    @contextmanager
    def urgent_playback(self):
        previous = getattr(self._mode, "urgent_playback", False)
        self._mode.urgent_playback = True
        try:
            yield
        finally:
            self._mode.urgent_playback = previous

    def _invoke_submitted(self, call, args, kwargs, realtime):
        previous = getattr(self._mode, "realtime", False)
        self._mode.realtime = realtime
        self._mode.executing = True
        try:
            with torch.inference_mode():
                return call(*args, **kwargs)
        finally:
            self._mode.realtime = previous
            self._mode.executing = False

    def run(self, operation, call, *args, **kwargs):
        return self._run(call, args, kwargs, history=False)

    def _run(self, call, args, kwargs, *, history):
        thread = get_ident()
        if self._owner == thread or getattr(self._mode, "executing", False):
            return call(*args, **kwargs)
        with self._gate:
            realtime = getattr(self._mode, "realtime", False)
            foreground = realtime and not history
            playback = foreground and getattr(self._mode, "urgent_playback", False)

            def available():
                if self._owner is not None:
                    return False
                if history:
                    return not self._realtime_waiting
                return playback or (not self._playback_waiting and (realtime or not self._realtime))

            self._realtime_waiting += foreground
            self._playback_waiting += playback
            try:
                self._gate.wait_for(available)
                self._owner = thread
            finally:
                self._playback_waiting -= playback
                self._realtime_waiting -= foreground
        try:
            if self._submit is None:
                with torch.inference_mode():
                    result = call(*args, **kwargs)
            else:
                context = (call, args, kwargs, realtime)
                result = self._submit(self._invoke_submitted, context, {})
            # A history slice runs inside a realtime session. Bound device work too:
            # handing back only the host lock would enqueue the whole replay ahead of PCM.
            if self._finish_background is not None and not foreground:
                self._finish_background()
            return result
        finally:
            with self._gate:
                self._owner = None
                self._gate.notify_all()
