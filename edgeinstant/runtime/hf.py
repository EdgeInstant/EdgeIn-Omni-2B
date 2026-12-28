"""Transformers media and Qwen3.5 layers with explicit, conversation-owned state."""

from copy import copy
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer, LinearAttentionLayer
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

from edgeinstant.hf.configuration_edgeinstant import EdgeInstantConfig
from edgeinstant.hf.modeling_edgeinstant import (
    EdgeInstantForConditionalGeneration,
    embed_input_ids,
    embed_media,
    encode_media,
)
from edgeinstant.hf.processing_edgeinstant import EdgeInstantProcessor

from .backend import PreparedInput, Step
from .cuda_execution import cuda_executor
from .execution import ModelExecutor


def load_release(path, *, device="cpu", dtype=torch.bfloat16, place=None):
    """Load the local duplex release's Thinker tensors using the public HF classes.

    `place(model, device)` moves a model loaded on the host to the device, in place of a direct load.
    """
    path = Path(path)
    device = torch.device(device)
    executor = cuda_executor(device) if device.type == "cuda" else ModelExecutor()

    def load():
        config = EdgeInstantConfig.from_pretrained(path, local_files_only=True)
        local = {"local_files_only": True}
        model = EdgeInstantForConditionalGeneration.from_pretrained(
            path, config=config, dtype=dtype, attn_implementation="sdpa",
            device_map={"": "cpu" if place else str(device)}, **local,
        ).eval()
        if place:
            model = place(model, device)
        processor = EdgeInstantProcessor.from_pretrained(path, **local)
        return model, processor

    model, processor = executor.run("load_release", load)
    return model, processor, executor


@dataclass(frozen=True)
class _Snapshot:
    owner: object
    cache: DynamicCache
    length: int
    rotary_cursor: int


def _copy_cache(cache):
    """Dynamic KV updates rebind tensors. GDN updates mutate existing storage."""
    result = copy(cache)
    result.layers = []
    for source in cache.layers:
        layer = copy(source)
        if type(source) is LinearAttentionLayer:
            if source.is_conv_states_initialized:
                layer.conv_states = source.conv_states.clone()
            if source.is_recurrent_states_initialized:
                layer.recurrent_states = source.recurrent_states.clone()
        elif type(source) is not DynamicLayer:
            raise TypeError(f"Unsupported snapshot cache layer {type(source).__name__}")
        result.layers.append(layer)
    return result


class TorchBackend:
    """Share input preparation, snapshots and inference boundaries across Torch caches.

    A cache implementation supplies `_forward_append`, `_save` and `_load`.
    """

    def __init__(self, model, executor, device, capacity=None):
        self.model = model
        self.executor = executor
        self._lm = model.thinker.model.language_model
        self._device = device
        self._capacity = capacity
        self._owner = object()
        self._length = self._rotary_cursor = 0
        self._failed = False

    @property
    def length(self):
        return self._length

    @property
    def reply_prompt(self) -> str:
        return self.model.config.duplex_config["reply_prompt"]

    @property
    def audio_prompt(self):
        return self.model.config.qa_prompt

    @property
    def feature_layers(self):
        return tuple(getattr(self.model.config, "talker_config", {}).get("feature_layers", ()))

    @staticmethod
    def tokens(ids):
        return PreparedInput(torch.tensor([list(ids)], dtype=torch.long))

    def encode_media(self, inputs):
        return self.executor.run("encode_media", encode_media, self.model, inputs)

    def prepare(self, inputs, *, media=None):
        return self.executor.run("prepare", prepare_input, self.model, inputs, media=media)

    @property
    def embedding_bytes(self):
        embedding = self._lm.embed_tokens
        return embedding.embedding_dim * embedding.weight.element_size()

    def replay_history(self, blocks, *, block_tokens):
        """Pack cached media once. Give the scheduler control after each prefill."""
        if not blocks:
            return
        packed = self.executor.run("pack_history", self._pack_history, blocks)
        for index, part in enumerate(packed.fragments(block_tokens)):
            if index:
                yield
            self.executor.rebuild_history(lambda: self._append(part, skip_logits=True))

    def _pack_history(self, blocks):
        groups = {}
        for block in blocks:
            if block.embeddings is None:
                groups.setdefault(block.token_ids.device, []).append(block)
        cached = {}
        for source, sequence in groups.items():
            lengths = [block.length for block in sequence]
            ids = torch.cat([block.token_ids for block in sequence], dim=-1).to(self._device)
            embeddings = embed_input_ids(self.model, ids)
            cached[source] = iter(zip(ids.split(lengths, dim=-1), embeddings.split(lengths, dim=1), strict=True))
        ready = []
        for block in blocks:
            if block.embeddings is None:
                ids, embeddings = next(cached[block.token_ids.device])
                block = PreparedInput(ids, embeddings, block.rotary_positions, block.rotary_length)
            ready.append(block)
        ids = torch.cat([block.token_ids.to(self._device) for block in ready], dim=-1)
        embeddings = torch.cat([block.embeddings for block in ready], dim=1)
        if all(block.rotary_positions is None and block.rotary_length is None for block in blocks):
            return PreparedInput(ids, embeddings)
        rotary = torch.arange(ids.shape[-1], device=self._device).expand(3, 1, -1).clone()
        offset = cursor = 0
        for block in blocks:
            stop = offset + block.length
            positions = block.rotary_positions
            if positions is not None:
                rotary[..., offset:stop] = positions.to(self._device) + cursor
            elif cursor != offset:
                rotary[..., offset:stop] += cursor - offset
            cursor += block.length if block.rotary_length is None else block.rotary_length
            offset = stop
        return PreparedInput(ids, embeddings, rotary, cursor)

    def prefill(self, inputs, *, layers=(), positions=None, all_logits=False, skip_logits=False):
        return self.executor.run("prefill", self._append, inputs, layers, positions, all_logits, skip_logits)

    def decode_step(self, token_id, *, layers=()):
        if not 0 <= token_id < self._lm.config.vocab_size:
            raise ValueError(f"Token ID {token_id} is outside the vocabulary")
        return self.executor.run("decode_step", self._decode_step, token_id, layers)

    def _decode_step(self, token_id, layers):
        ids = torch.tensor([[token_id]], device=self._device, dtype=torch.long)
        return self._append(PreparedInput(ids), layers, (-1,))

    def snapshot(self):
        def save():
            if self._failed:
                raise RuntimeError("Cannot snapshot a partially updated cache")
            return self._save()

        return self.executor.run("snapshot", save)

    def restore(self, snapshot):
        def restore():
            if getattr(snapshot, "owner", None) is not self._owner:
                raise ValueError("Snapshot belongs to a different session")
            self._load(snapshot)
            self._length, self._rotary_cursor = snapshot.length, snapshot.rotary_cursor
            self._failed = False

        self.executor.run("restore", restore)

    def _append(self, inputs, layers=(), positions=None, all_logits=False, skip_logits=False):
        """Capture `layers` at `positions` (every row when None, only the last when (-1,))."""
        if self._failed:
            raise RuntimeError("Restore a snapshot after the failed append")
        depth = len(self._lm.layers)
        requested = set(layers)
        if requested - set(range(depth + 1)):
            raise ValueError(f"Layer must be in 0..{depth}")
        ids = inputs.token_ids.to(self._device)
        if ids.ndim != 2 or ids.shape[0] != 1 or inputs.length < 1:
            raise ValueError("Expected one nonempty unpadded block")
        end = self.length + inputs.length
        if self._capacity is not None and end > self._capacity:
            raise ValueError(f"Append needs {end} KV positions with capacity {self._capacity}")
        embeddings = embed_input_ids(self.model, ids) if inputs.embeddings is None else inputs.embeddings
        if embeddings.shape != (*ids.shape, self._lm.config.hidden_size):
            raise ValueError("Input embedding shape must be [1, tokens, hidden_size]")
        rotary = inputs.rotary_positions
        if rotary is not None:
            if rotary.shape != (3, 1, inputs.length):
                raise ValueError("Rotary positions must be [3, 1, tokens]")
            rotary = rotary.to(self._device) + self._rotary_cursor
        span = inputs.length if inputs.rotary_length is None else inputs.rotary_length
        if span < 0:
            raise ValueError("Rotary length must be nonnegative")
        last = positions == (-1,)
        self._failed = True
        step = self._forward_append(embeddings, rotary, requested, last, all_logits, skip_logits)
        self._length, self._rotary_cursor = end, self._rotary_cursor + span
        self._failed = False
        return step if positions is None or last else step.select(positions)


class HFBackend(TorchBackend):
    """One cache and position cursor. Pass the same executor for the same model."""

    def __init__(self, model, executor):
        if model.training:
            raise ValueError("The shared model must be in eval mode")
        super().__init__(model, executor, model.thinker.model.language_model.embed_tokens.weight.device)
        self._cache = DynamicCache(config=self._lm.config)

    def _forward_append(self, embeddings, rotary, requested, last, all_logits, skip_logits):
        lm = self._lm
        physical = torch.arange(self.length, self.length + embeddings.shape[1], device=self._device)[None]
        if rotary is None:
            rotary = (physical - self.length + self._rotary_cursor).expand(3, 1, -1)
        if requested or skip_logits:
            hidden, captured = run_layers(
                lm, embeddings, physical, rotary, self._cache, requested,
                last=last, cache_only=skip_logits and not requested,
            )
        else:
            output = lm(
                inputs_embeds=embeddings, position_ids=torch.cat((physical[None], rotary)),
                past_key_values=self._cache, use_cache=True,
            )
            hidden, captured = output.last_hidden_state, {}
        logits = None if skip_logits else self.model.get_output_embeddings()(hidden if all_logits else hidden[:, -1:])
        return Step(logits, captured)

    def _save(self):
        return _Snapshot(self._owner, _copy_cache(self._cache), self.length, self._rotary_cursor)

    def _load(self, snapshot):
        self._cache = _copy_cache(snapshot.cache)


def prepare_input(model, inputs, *, media=None):
    ids = inputs["input_ids"].to(model.get_input_embeddings().weight.device)
    mask = inputs.get("attention_mask")
    if ids.ndim != 2 or ids.shape[0] != 1 or not ids.shape[1] or (mask is not None and not bool(mask.all())):
        raise ValueError("Expected one nonempty unpadded block")
    values = dict(inputs, input_ids=ids)
    if mask is not None:
        values["attention_mask"] = mask.to(ids.device)
    embeds, positions, span = embed_media(model, values, media=media)
    return PreparedInput(ids, embeds, positions, span)


def run_layers(lm, hidden, physical, rotary, cache, requested=(), *, last=False, depth=None, cache_only=False):
    """Run stock decoder layers, with optional taps and a stateless depth limit."""
    depth = len(lm.layers) if depth is None else depth
    captured = {}

    def save(layer, value):
        if layer in requested:
            captured[layer] = value[:, -1:].clone() if last else value

    save(0, hidden)
    mask = create_causal_mask(
        config=lm.config, inputs_embeds=hidden, attention_mask=None,
        past_key_values=cache, position_ids=physical,
    )
    pos = lm.rotary_emb(hidden, rotary)
    for index, layer in enumerate(lm.layers, 1):
        if cache_only and index == depth and layer.layer_type == "full_attention":
            # Replay only needs the last layer's cache. Its query and output
            # cannot affect the retained keys, values or any recurrent state.
            attention = layer.self_attn
            normalized = layer.input_layernorm(hidden)
            shape = (*normalized.shape[:-1], -1, attention.head_dim)
            key = attention.k_norm(attention.k_proj(normalized).view(shape)).transpose(1, 2)
            value = attention.v_proj(normalized).view(shape).transpose(1, 2)
            _, key = apply_rotary_pos_emb(key, key, *pos)
            cache.update(key, value, attention.layer_idx)
            return None, captured
        hidden = layer(
            hidden, position_embeddings=pos, position_ids=physical,
            attention_mask=None if layer.layer_type == "linear_attention" else mask,
            past_key_values=cache, use_cache=cache is not None,
        )
        if index == depth:
            break
        save(index, hidden)
    if cache_only:
        return None, captured
    hidden = lm.norm(hidden)
    save(depth, hidden)
    return hidden, captured
