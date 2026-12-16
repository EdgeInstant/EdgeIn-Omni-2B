"""Package settings and adapters for runtime tests."""

import json
from pathlib import Path

from edgeinstant.runtime.timing import Timing

PROFILE = json.loads((Path(__file__).resolve().parents[2] / "scripts/duplex_release_profile.json").read_text())
LIMITS = dict(token_budget=PROFILE["limits"]["context_tokens"], media_budget_bytes=PROFILE["limits"]["media_bytes"])


def timing(**overrides):
    return Timing(**(PROFILE["timing"] | overrides))


class BackendWrapper:
    def __init__(self, backend):
        self.backend = backend

    def __getattr__(self, name):
        return getattr(self.backend, name)


class ScriptedDecision:
    """Drive fixed action sequences when testing media and playback mechanics."""

    def __init__(self, learned, *, listening=(), playback=(), trigger=0.0, playback_trigger=0.0):
        self.learned = learned
        self.layers = learned.layers
        self.trigger = trigger
        self.playback_trigger = playback_trigger
        self.listening = iter(listening)
        self.playback = iter(playback)

    def evaluate(self, candidate, observation, *, playing):
        from edgeinstant.runtime.policy import Action

        name = next(self.playback if playing else self.listening, None)
        return self.learned.evaluate(candidate, observation, playing=playing) if name is None else Action(name, (1., 0., 0.))
