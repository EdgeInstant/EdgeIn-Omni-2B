"""CUDA Duplex backend for packed INT8. W4A16 support is experimental."""

from collections import defaultdict
import json
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5GatedDeltaNet,
    Qwen3_5TextRotaryEmbedding,
    Qwen3_5VisionRotaryEmbedding,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeRotaryEmbedding, SinusoidsPositionEmbedding

from edgeinstant.hf.configuration_edgeinstant import EdgeInstantConfig
from edgeinstant.hf.modeling_edgeinstant import EdgeInstantForConditionalGeneration
from edgeinstant.hf.processing_edgeinstant import EdgeInstantProcessor

from ._cuda_cache import HybridCache
from ._cuda_decoder import CudaDecoder, bind_speech_backbones
from ._cuda_kernels import load_kernels
from ._cuda_linear import GEMV_MIN_OUTPUTS, FOUR_BIT_GROUP_SIZE, LinearWorkspace, PackedEmbedding, PackedLinear
from .cuda_execution import cuda_executor, routed
from .backend import Step
from .components import bind_components, build_heads, release_modules
from .hf import TorchBackend


# Bound the vocabulary projection scratch space for full-logit audit calls.
LOGIT_ROWS_PER_BLOCK = 8
# Read a long input, such as a pasted document, in blocks. Spoken turns and pictures are shorter than one block.
PREFILL_ROWS = 1024


class CudaBackend(TorchBackend):
    """One conversation with 6 attention KV layers and 18 recurrent layers, on BF16 or packed weights."""

    def __init__(self, model, executor, decoder):
        super().__init__(model, executor, decoder.device, decoder.capacity)
        self._decoder = decoder
        self._cache = executor.run(
            "allocate_cache", HybridCache, self._lm.config, decoder.n_gdn, decoder.capacity, self._device,
        )

    def _forward_append(self, embeddings, rotary, requested, last, all_logits, skip_logits):
        rows = embeddings[0].to(device=self._device, dtype=torch.bfloat16)
        self._cache.kv = self._cache.kv.writable(self.length, self.length + len(rows))
        at = 0
        if not all_logits and (last or not requested):  # Only the end of the input is read.
            while len(rows) - at > PREFILL_ROWS:
                stop = at + PREFILL_ROWS
                self._decoder.append(rows[at:stop], self._cache.kv, self._cache, self.length + at, self._rotary_cursor + at,
                                     None if rotary is None else rotary[..., at:stop])
                at = stop
        hidden, captured = self._decoder.append(
            rows[at:], self._cache.kv, self._cache, self.length + at, self._rotary_cursor + at,
            None if rotary is None else rotary[..., at:], requested,
        )
        head = self.model.get_output_embeddings()
        if skip_logits:
            logits = None
        elif all_logits and len(hidden) > LOGIT_ROWS_PER_BLOCK:
            logits = torch.cat([head(block) for block in hidden.split(LOGIT_ROWS_PER_BLOCK)])
        else:
            logits = head(hidden if all_logits else hidden[-1:])
        if last:
            captured = {layer: value[-1:].clone() for layer, value in captured.items()}
        return Step(None if logits is None else logits[None], {layer: value[None] for layer, value in captured.items()})

    def _save(self):
        return self._cache.snapshot(self._owner, self.length, self._rotary_cursor)

    def _load(self, snapshot):
        self._cache.restore(snapshot)


def _restore_buffers(model, device):
    for name, module in model.named_modules():
        buffers = [key for key, value in module.named_buffers(recurse=False) if value.is_meta]
        if not buffers:
            continue
        if isinstance(module, (Qwen3RotaryEmbedding, Qwen3_5TextRotaryEmbedding, Qwen3OmniMoeRotaryEmbedding)):
            fresh = type(module)(config=module.config, device="cpu")
        elif isinstance(module, Qwen3_5VisionRotaryEmbedding):
            fresh = type(module)(2 * module.inv_freq.numel())
        elif isinstance(module, SinusoidsPositionEmbedding):
            fresh = SinusoidsPositionEmbedding(*module.positional_embedding.shape)
        else:
            raise ValueError(f"Missing buffers {buffers} in {name}")
        for key in buffers:
            if key not in module._non_persistent_buffers_set:
                raise ValueError(f"Missing checkpoint tensor {name}.{key}")
            module.register_buffer(key, getattr(fresh, key).to(device), persistent=False)


def _parameter_dtype(module, attribute, tensor, fp32_modules):
    if not tensor.is_floating_point():
        return tensor.dtype
    if module in fp32_modules or isinstance(module, Qwen3_5GatedDeltaNet) and attribute in ("A_log", "dt_bias"):
        return torch.float32
    return tensor.dtype if attribute in module._buffers else torch.bfloat16


def _shared_embeddings(talker):
    """Relink Talker modules after replacing their shared embeddings with packed modules."""
    predictor = talker.residual_predictor
    return {
        "talker.residual_predictor.q0_embedding.weight": "talker.codec_history_embeddings.0.weight",
        **{f"talker.residual_predictor.code_embeddings.{i}.weight":
           f"talker.codec_history_embeddings.{i + 1}.weight" for i in range(len(predictor.code_embeddings))},
    }


def _load_weights(model, path, shards, layouts, device, workspace, *, fp32, aliases, ignored=()):
    fp32_modules = {module for root in fp32 for module in root.modules()}
    loaded = set()
    for shard in shards:
        with safe_open(path / shard, framework="pt", device="cpu") as file:
            keys = set(file.keys())
            for key in sorted(keys):
                if key in ignored or key in aliases or key.endswith((".int8_scale", ".w4_scale")):
                    continue
                module_name, _, attr = key.rpartition(".")
                module = model.get_submodule(module_name)
                tensor = file.get_tensor(key)
                original = getattr(module, attr)
                dtype = _parameter_dtype(module, attr, tensor if key not in layouts else original, fp32_modules)
                if key in layouts:
                    bits = layouts[key]["bits"]
                    shape = tuple(layouts[key]["shape"])
                    scale = file.get_tensor(key + (".w4_scale" if bits == 4 else ".int8_scale"))
                    expected = ((shape[0], shape[1] // 2), torch.uint8, (shape[0], shape[1] // FOUR_BIT_GROUP_SIZE), torch.bfloat16)
                    if bits == 8:
                        expected = (shape, torch.int8, (shape[0],), torch.float32)
                    if (shape != tuple(original.shape)
                            or (tuple(tensor.shape), tensor.dtype, tuple(scale.shape), scale.dtype) != expected):
                        raise ValueError(f"Invalid packed tensor {key}")
                    keep_packed = key != "audio_special.weight" and (
                        isinstance(module, nn.Embedding) or (isinstance(module, nn.Linear) and shape[0] >= GEMV_MIN_OUTPUTS)
                    )
                    if keep_packed:
                        q, s = tensor.to(device), scale.to(device)
                        if isinstance(module, nn.Linear):
                            bias = module.bias
                            replacement = PackedLinear(q, s, bias, shape[1], dtype, workspace)
                        else:
                            replacement = PackedEmbedding(q, s, dtype, workspace)
                        parent, _, child = module_name.rpartition(".")
                        setattr(model.get_submodule(parent), child, replacement)
                        loaded.add(key)
                        continue
                    if bits != 8:
                        raise ValueError(f"Cannot materialize unsupported 4-bit module {key}")
                    tensor = tensor.float().mul_(scale[:, None])
                if tuple(tensor.shape) != tuple(original.shape):
                    raise ValueError(f"Incompatible checkpoint tensor {key}: {tuple(tensor.shape)}")
                value = tensor.to(device=device, dtype=dtype)
                if attr in module._parameters:
                    setattr(module, attr, nn.Parameter(value, requires_grad=False))
                else:
                    setattr(module, attr, value)
                loaded.add(key)

    if missing := layouts.keys() - loaded - aliases.keys():
        raise ValueError(f"Packed layout names absent from the shards: {sorted(missing)}")
    for duplicate, canonical in aliases.items():
        if canonical in loaded:
            parent, _, attr = duplicate.removesuffix(".weight").rpartition(".")
            setattr(model.get_submodule(parent), attr, model.get_submodule(canonical.removesuffix(".weight")))
    _restore_buffers(model, device)
    if missing := [name for name, p in model.named_parameters() if p.is_meta and name not in ignored]:
        raise ValueError(f"Checkpoint is missing model parameters: {missing[:10]}")
    return model.eval()


def _bind_media_attention(model):
    """Only stock Transformers attention needs routing in the packed model; its main thread does not route.

    Routing the whole thread costs a Python dispatch per op (+11.6 ms first-audio p50 when measured).
    """
    for layer in model.audio_tower.layers:
        layer.self_attn.forward = routed(layer.self_attn.forward)
    visual = model.thinker.model.visual
    visual.forward = routed(visual.forward)


def _load_package(path, executor, max_length, kernel_cache, decision, sessions=None):
    path = Path(path)
    device = executor.device
    if max_length is not None and max_length < 1:
        raise ValueError("max_length must be positive")
    spec = json.loads((path / "quantization.json").read_text())
    if spec["format"] != "INT8" and (spec["format"] != "W4A16" or spec["group_size"] != FOUR_BIT_GROUP_SIZE):
        raise ValueError("Unsupported quantized package format")
    layouts = spec["tensors"]
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    shards = defaultdict(dict)
    for key, entry in layouts.items():
        shards[index[key]][key] = entry
    config = EdgeInstantConfig.from_pretrained(path, local_files_only=True)
    if max_length is None:
        max_length = config.duplex_config["limits"]["context_tokens"]
    config._attn_implementation = "sdpa"
    modules = release_modules(path)
    with torch.device("meta"):
        model = EdgeInstantForConditionalGeneration(config)
        weights = build_heads(config, modules)
    kernels = load_kernels(device, kernel_cache)
    workspace = LinearWorkspace(kernels)
    duplex_shard = "model-duplex.safetensors"
    _load_weights(model, path, sorted(set(index.values()) - {duplex_shard}),
                  {key: entry for key, entry in layouts.items() if index[key] != duplex_shard},
                  device, workspace, fp32=(model.audio_tower, model.align, model.audio_special),
                  aliases={}, ignored=("thinker.lm_head.weight",))
    embedding = model.get_input_embeddings()
    model.set_output_embeddings(PackedLinear(
        embedding.packed, embedding.scale, None, embedding.embedding_dim, embedding.weight.dtype, workspace,
    ))
    _load_weights(weights, path, (duplex_shard,), shards[duplex_shard], device, workspace,
                  fp32=(weights.state_head,), aliases=_shared_embeddings(weights.talker))
    _bind_media_attention(model)
    thinker = CudaDecoder(model.thinker.model.language_model, kernels, capacity=max_length, gated=True)
    bind_speech_backbones(weights.talker, kernels, config.talker_config)
    processor = EdgeInstantProcessor.from_pretrained(path, local_files_only=True)
    components = bind_components(path, model, processor, executor, weights, modules,
                                 capture_graphs=True, decision=decision, sessions=sessions)

    def make_backend():
        return CudaBackend(model, executor, thinker)

    return model, make_backend, processor, components

def load_packed_bundle(path, *, device="cuda:0", max_length=None, kernel_cache=None, decision=None, sessions=None):
    """Read packed weights once for independent CUDA sessions."""
    executor = cuda_executor(device, route_model=False)
    return executor.run("load_quantized", _load_package, path, executor, max_length, kernel_cache, decision, sessions)
