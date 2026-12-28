"""Build the acoustic, decision and speech components of a release."""

from dataclasses import dataclass
from functools import partial
from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
from safetensors.torch import load_file
import torch
from torch import nn

from edgeinstant.hf.modeling_edgeinstant import embed_media

from .backend import Executor, StateExecutor
from .cuda_execution import capture_cuda
from .detection import StateReading, TurnDetector
from .hf import run_layers
from .policy import Decision
from .speech import CodecFrames, ReplyVoice, ResidualFrames, SpeechStream
from .text_normalization import StreamingNormalizer


def release_modules(path):
    """Import trusted local release code once. Relative imports stay within the package."""
    path = Path(path).resolve()
    key = "_edgeinstant_duplex_release_" + str(path).encode().hex()
    if key not in sys.modules:
        package = ModuleType(key)
        package.__path__ = [str(path)]
        sys.modules[key] = package
    return tuple(import_module(f"{key}.{name}") for name in (
        "modeling_edgeinstant_duplex", "talker_edgeinstant", "codec_stream",
    ))


class ReleaseHeads:
    def __init__(self, model, processor, weights, *, capture=False):
        self.model = model
        self.weights = weights
        self.cfg = model.config.duplex_config
        self.depth = self.cfg["llm_layers"]
        self.extractor = processor.feature_extractor
        self.since_playing = self.cfg["acoustic"]["since_playing"]
        self.state_slots = len(weights.state_head.pos) - 1
        self.state_ids = torch.tensor([list(processor.state_prefix_ids) + [model.config.audio_pad_id] * self.state_slots],
                                      device=model.get_input_embeddings().weight.device)
        self.capture = capture
        self._audio_graphs = {}
        self._classifier_graphs = {}
        # One state worker replays these graphs in turn and reads each output first, so they can share working memory.
        self._graph_pool = torch.cuda.graph_pool_handle() if capture else None

    def state_features(self, window, timing):
        extractor = self.extractor
        mel_frames = len(window) // extractor.hop_length
        wave = np.pad(window, (0, 3 * extractor.hop_length))
        features = extractor(wave, sampling_rate=timing.sample_rate, padding="do_not_pad", return_tensors="pt")
        return features["input_features"][:, :, :mel_frames]

    def states(self, requests):
        """Read independent acoustic windows in one model forward."""
        model = self.model
        weight = next(model.audio_tower.parameters())
        features = requests[0][0] if len(requests) == 1 else torch.cat([item[0] for item in requests])
        mel = features.to(device=weight.device, dtype=torch.float16).to(weight.dtype)
        vectors = self._state_audio(mel)

        ids = self.state_ids.expand(len(requests), -1)
        embeds, _, _ = embed_media(model, {"input_ids": ids}, media={"audio": vectors})
        context = torch.tensor([[int(playing), since, *flags] for _, playing, flags, since in requests],
                               dtype=torch.long, device=mel.device)
        values = self._run_graph(self._classifier_graphs, self._classify_state, embeds, context).tolist()
        return [StateReading(tuple(row[:-2]), *row[-2:]) for row in values]

    def _classify_state(self, embeds, context):
        slots = self.state_slots
        batch, length, _ = embeds.shape
        pos = torch.arange(length, device=embeds.device)[None]
        lm = self.model.thinker.model.language_model
        output, _ = run_layers(lm, embeds, pos, pos.expand(3, batch, -1), None, depth=self.depth)
        history = context[:, 2:].repeat_interleave(slots // (context.shape[1] - 2), dim=1)
        playing, since = context[:, 0], context[:, 1]
        rows = self.weights.state_head(output[:, -slots:].float(), playing, history, since,
                                       torch.zeros_like(playing)).float()
        probabilities, auxiliary = rows.split((rows.shape[-1] - 2, 2), dim=-1)
        return torch.cat((probabilities.softmax(-1), auxiliary.sigmoid()), dim=-1)

    def _state_audio(self, mel):
        return self._run_graph(self._audio_graphs, self._encode_state_audio, mel)

    def _run_graph(self, cache, forward, *inputs):
        if not self.capture:
            return forward(*inputs)
        batch = inputs[0].shape[0]
        if batch not in cache:
            static = tuple(value.clone() for value in inputs)
            graph, output = capture_cuda(forward, static, pool=self._graph_pool)
            cache[batch] = graph, static, output
        graph, static, output = cache[batch]
        pairs = tuple(zip(static, inputs, strict=True))
        if any(target.shape != value.shape for target, value in pairs):
            return forward(*inputs)
        for target, value in pairs:
            target.copy_(value)
        graph.replay()
        return output

    def _encode_state_audio(self, mel):
        model, slots = self.model, self.state_slots
        tower = model.audio_tower
        batch, bands, mel_frames = mel.shape
        # The acoustic classifier consumes six audio vectors per mel chunk.
        chunk_count = slots // self.cfg["acoustic"]["vectors_per_chunk"]
        chunk_frames = mel_frames // chunk_count
        chunks = mel.reshape(batch, bands, chunk_count, chunk_frames).transpose(1, 2).reshape(
            batch * chunk_count, bands, chunk_frames
        ).contiguous()
        # Stock SDPA consumes chunk lengths on the host in every encoder layer.
        offsets_device = "cpu" if tower.config._attn_implementation in ("sdpa", "eager") else mel.device
        hidden = tower(
            input_features=mel, feature_lens=torch.full((batch,), mel_frames, dtype=torch.long),
            padded_feature=chunks, chunk_lengths=torch.full((len(chunks),), chunk_frames, dtype=torch.long),
            valid_indices=torch.arange(batch * slots, device=mel.device),
            cu_seqlens=torch.arange(0, (batch + 1) * slots, slots, dtype=torch.int32, device=offsets_device),
        ).last_hidden_state
        return model.align(hidden)


@dataclass(frozen=True)
class TalkerSampling:
    top_k: int
    temperature: float
    repetition_penalty: float
    max_frames: int


@dataclass(frozen=True)
class DuplexComponents:
    heads: ReleaseHeads
    talker: nn.Module
    codec: nn.Module
    codec_frames: CodecFrames
    residual_frames: ResidualFrames
    sampling: TalkerSampling
    executor: Executor
    state_executor: StateExecutor
    decision: Decision

    def detector(self, timing, settings):
        read = self.state_executor.reader(self.heads.state_features, timing)
        return TurnDetector(read, timing, settings, since_playing=self.heads.since_playing)

    def voice(self, chat, *, timing, seed, normalizer=StreamingNormalizer, buffered=False):
        return ReplyVoice(
            chat, partial(SpeechStream, self),
            sample_rate=self.codec.sample_rate, samples_per_frame=self.codec.samples_per_frame,
            timing=timing, seed=seed, normalizer=normalizer(),
            buffered=buffered,
        )


def build_heads(config, modules):
    model, speech, _ = modules
    settings = config.duplex_config
    width = config.get_text_config().hidden_size
    weights = nn.Module()
    weights.state_head = model.StateHead(
        width, settings["head_width"], settings["head_layers"], settings["head_heads"],
        classes=settings["head_outputs"], flag_history=settings["flag_history"],
        since_stop=settings["since_stop"], since_bc=settings["since_bc"],
    )
    weights.talker = speech.Talker(config.talker_config)
    weights.codec = model.EdgeInstantCodecDecoder(config.codec_config)
    return weights


def bind_components(path, model, processor, executor, weights, modules, *, capture_graphs=False, decision=None,
                    sessions=None):
    _, speech, codec_stream = modules
    cfg = model.config.duplex_config
    from .decision import load_decision

    heads = ReleaseHeads(model, processor, weights, capture=capture_graphs)
    talker = model.config.talker_config
    sampling = TalkerSampling(**{name: talker[name] for name in TalkerSampling.__dataclass_fields__})
    if decision is None:
        decision = load_decision(path, cfg["decision"], width=model.config.get_text_config().hidden_size,
                                 acoustic_width=cfg["head_outputs"], device=model.get_input_embeddings().weight.device,
                                 executor=executor)
    codec_frames = CodecFrames(codec_stream.CodecStream, weights.codec)
    sizes = cfg["acoustic"]["batch_sizes"]
    if sessions is not None:  # Batches larger than the number of sessions would only hold memory.
        sizes = [size for size, below in zip(sizes, (0, *sizes)) if below < sessions]
    residual = ResidualFrames(weights.talker.residual_predictor, speech.GROUPS, capture=capture_graphs)
    return DuplexComponents(heads, weights.talker, weights.codec, codec_frames,
                            residual, sampling, executor, executor.state_executor(heads.states, sizes=sizes), decision)


def load_components(path, model, processor, executor, *, decision=None, kernels=None, sessions=None):
    """Attach speech components to resident Thinker weights. `kernels` runs speech on the CUDA kernels."""
    def load():
        modules = release_modules(path)
        weights = build_heads(model.config, modules)
        stored = load_file(Path(path) / "model-duplex.safetensors")
        weights.load_state_dict(stored, strict=True, assign=True)
        reference = model.get_input_embeddings().weight
        if kernels is not None:
            from ._cuda_decoder import place_projections

            weights.talker.to(dtype=reference.dtype)
            for backbone in (weights.talker.backbone, weights.talker.residual_predictor.backbone):
                place_projections(backbone, reference.device)
        weights.eval().to(device=reference.device)
        weights.talker.to(dtype=reference.dtype)
        weights.codec.to(dtype=reference.dtype)
        if kernels is not None:
            from ._cuda_decoder import bind_speech_backbones

            bind_speech_backbones(weights.talker, kernels, model.config.talker_config)
        return bind_components(path, model, processor, executor, weights, modules,
                               capture_graphs=kernels is not None, decision=decision, sessions=sessions)

    return executor.run("load_duplex_components", load)
