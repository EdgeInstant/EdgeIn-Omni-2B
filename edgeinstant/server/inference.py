"""Cancelable HTTP work assembled from runtime backend operations."""

from contextvars import ContextVar
from threading import Event

from edgeinstant.runtime.timing import PREFILL_TOKENS

_current = ContextVar("http_inference", default=None)


class HttpDisconnected(Exception):
    pass


class InferenceRequest:
    def __init__(self):
        self.cancelled = Event()

    def cancel(self):
        self.cancelled.set()

    @staticmethod
    def check(request):
        if request is not None and request.cancelled.is_set():
            raise HttpDisconnected()

    def run(self, call, *args, **kwargs):
        token = _current.set(self)
        try:
            self.check(self)
            return call(*args, **kwargs)
        finally:
            _current.reset(token)


def check_request():
    InferenceRequest.check(_current.get())


class HttpExecutor:
    def __init__(self, executor):
        self.executor = executor

    @property
    def device(self):
        return self.executor.device

    def run(self, operation, call, *args, **kwargs):
        request = _current.get()
        InferenceRequest.check(request)

        def invoke():
            InferenceRequest.check(request)
            return call(*args, **kwargs)

        output = self.executor.run(operation, invoke)
        InferenceRequest.check(request)
        return output


class PromptBackend:
    """Split the first prompt into scheduler quanta while retaining one history block."""

    def __init__(self, backend):
        self.backend = backend
        self.backend.executor = HttpExecutor(backend.executor)
        self._prompt = True

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def prefill(self, inputs, **options):
        if not self._prompt:
            return self.backend.prefill(inputs, **options)
        self._prompt = False
        remaining = inputs.length
        for piece in inputs.fragments(PREFILL_TOKENS):
            remaining -= piece.length
            output = self.backend.prefill(piece, skip_logits=remaining > 0)
        return output
