"""EdgeInstant single-conversation runtime."""

from importlib import import_module

from .audio_ring import MicrophoneRing
from .backend import PreparedInput
from .conversation import Conversation
from .detection import TurnDetector
from .duplex import DuplexSession
from .timing import Timing
from .worker import Transport

_MODEL_API = {
    "HFBackend": ".hf",
    "ModelExecutor": ".execution",
    "Runtime": ".loader",
    "load": ".loader",
    "load_components": ".components",
}

__all__ = [
    "Conversation", "DuplexSession", "MicrophoneRing", "PreparedInput",
    "Timing", "Transport", "TurnDetector", *_MODEL_API,
]


def __getattr__(name):
    module = _MODEL_API.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
