"""Read duplex actions from the live conversation's user-turn activations."""

from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from .policy import Action
from .speech_text import rms_normalize

ACTIONS = (("answer", "listen", "ignore"), ("yield", "continue", "ignore"))


@dataclass(frozen=True)
class DecisionArchitecture:
    layers: tuple[int, ...]
    projection: int
    hidden: int
    silence_cap: int
    playback_cap: int

    def auxiliary(self, state, silence, since_play):
        return [*state, min(silence, self.silence_cap), min(since_play, self.playback_cap)]


def position_features(hidden):
    hidden = hidden.float()
    candidates = hidden[:, :2]
    return torch.cat((rms_normalize(candidates), rms_normalize(candidates - hidden[:, 2:3])), dim=-1)


def candidate_hidden(candidate, layers):
    """Gather the three captures the conversation provides for a decision."""
    return torch.stack([torch.stack((candidate.suffix.read_hidden(layer), candidate.last_audio.read_hidden(layer),
                                     candidate.first_audio.read_hidden(layer, 0)), dim=1)
                        for layer in layers], dim=2)


def choose_action(probabilities, *, playing, minimum_answer=None):
    index = max(range(3), key=probabilities.__getitem__)
    if not playing and index == 0 and minimum_answer is not None and probabilities[0] < minimum_answer:
        index = 1
    return ACTIONS[playing][index]


class DecisionHead(nn.Module):
    def __init__(self, input_width, architecture, acoustic_width):
        super().__init__()
        self.architecture = architecture
        taps = 2 * len(architecture.layers)
        projection = architecture.projection
        hidden = architecture.hidden
        self.projections = nn.ModuleList(nn.Linear(input_width, projection) for _ in range(taps))
        self.mixer = nn.Sequential(nn.Linear(taps * projection + acoustic_width + 2, hidden),
                                   nn.GELU(), nn.Linear(hidden, 2 * len(ACTIONS[0])))
        self.register_buffer("temperature", torch.ones(2))

    def forward(self, features, state, playback):
        taps = features.flatten(1, 2)
        projected = [projection(taps[:, i]) for i, projection in enumerate(self.projections)]
        state = state.float()
        state = torch.cat((state[:, :-2], state[:, -2:-1].log1p(), state[:, -1:] / self.architecture.playback_cap), dim=-1)
        logits = self.mixer(torch.cat((*projected, state), dim=-1)).reshape(-1, 2, 3)
        return logits[torch.arange(len(logits), device=logits.device), playback.long()]

    def probabilities(self, features, state, playback):
        return (self(features, state, playback) / self.temperature[playback.long(), None]).softmax(-1)


class LearnedDecision:
    """Run one calibrated policy using the two candidate positions and the turn onset."""

    def __init__(self, head, *, trigger, playback_trigger, executor, minimum_answer=None):
        self.head = head.eval()
        self.executor = executor
        self.trigger = float(trigger)
        self.playback_trigger = float(playback_trigger)
        self.layers = tuple(head.architecture.layers)
        self.minimum_answer = None if minimum_answer is None else float(minimum_answer)
        if (not 0 <= self.trigger <= 1 or not 0 <= self.playback_trigger <= 1
                or (self.minimum_answer is not None and not 0 <= self.minimum_answer <= 1)):
            raise ValueError("Decision limits must be probabilities")

    def _probabilities(self, candidate, observation, playing):
        hidden = candidate_hidden(candidate, self.layers)
        reading = observation.current
        acoustic = (*reading.probabilities, reading.backchannel, reading.english)
        state = torch.tensor([self.head.architecture.auxiliary(acoustic, observation.silence, observation.since_play)], device=hidden.device)
        mode = torch.tensor([playing], device=hidden.device)
        return tuple(self.head.probabilities(position_features(hidden), state, mode)[0].tolist())

    @torch.inference_mode()
    def evaluate(self, candidate, observation, *, playing):
        probabilities = self.executor.run("duplex_decision", self._probabilities, candidate, observation, playing)
        name = choose_action(probabilities, playing=playing, minimum_answer=self.minimum_answer)
        return Action(name, probabilities)


def load_decision(directory, settings, *, width, acoustic_width, device, executor):
    """Load the action policy declared by a release package."""
    head = DecisionHead(2 * width, DecisionArchitecture(**settings["architecture"]), acoustic_width)
    head.load_state_dict(load_file(Path(directory) / settings["weights"]))
    return LearnedDecision(head.to(device), trigger=settings["trigger"], playback_trigger=settings["playback_trigger"],
                           minimum_answer=settings["minimum_answer"],
                           executor=executor)
