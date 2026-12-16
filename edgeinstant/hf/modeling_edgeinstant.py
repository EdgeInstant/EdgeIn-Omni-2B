"""EdgeInstant Thinker for multimodal causal generation."""

from functools import wraps

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedModel, Qwen3_5ForConditionalGeneration
from transformers.generation import GenerationMixin
from transformers.utils import cached_file
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

from .audio_model import AudioProjector, add_audio_special, audio_blocks, encode_audio
from .configuration_edgeinstant import EdgeInstantConfig
from .media_tokens import multimodal_types


def embed_input_ids(model, ids):
    """Add a learned embedding row to each matching token's vocabulary embedding.

    The configured IDs select rows for <|audio_start|>, <|audio_end|>, and
    <|audio_pad|>, in that order. Encoded audio replaces the pad rows during
    media placement.
    """
    embeddings = model.get_input_embeddings()(ids)
    return add_audio_special(embeddings, ids, model.config.audio_special_ids, model.audio_special.weight)


def encode_media(model, inputs):
    """Encode each modality once for placement in a rendered sequence."""
    vectors = {}
    features = inputs.get("input_features")
    if features is not None:
        mask = inputs.get("feature_attention_mask")
        if mask is None:
            raise ValueError("Audio features require feature_attention_mask")
        vectors["audio"] = model.align(encode_audio(model.audio_tower, features, mask))
    mm = model.thinker.model
    device = model.get_input_embeddings().weight.device
    for kind, key, extract in (
        ("image", "pixel_values", mm.get_image_features),
        ("video", "pixel_values_videos", mm.get_video_features),
    ):
        if (pixels := inputs.get(key)) is not None:
            grid = inputs[f"{kind}_grid_thw"].to(device)
            features = extract(pixels.to(device=device, dtype=mm.visual.dtype), grid, return_dict=True)
            vectors[kind] = torch.cat(features.pooler_output)
    return vectors


def embed_media(model, inputs, *, media=None):
    """Return input embeddings, local T/H/W positions and rotary span."""
    ids = inputs["input_ids"]
    media = encode_media(model, inputs) if media is None else media
    if not media:
        return None, None, None
    if ids is None:
        raise ValueError("Media features require input_ids")
    mm = model.thinker.model
    embeds = embed_input_ids(model, ids)
    if "audio" in media:
        vectors = media["audio"]
        if isinstance(vectors, tuple):
            vectors = torch.cat(vectors)
        slots = ids.eq(model.config.audio_pad_id)
        count = int(slots.sum())
        if count != len(vectors):
            raise ValueError(f"Audio slots {count} do not match encoded vectors {len(vectors)}")
        embeds = embeds.masked_scatter(slots.unsqueeze(-1).expand_as(embeds), vectors.to(embeds))
    grids = {}
    for kind in ("image", "video"):
        if kind in media:
            rows = media[kind].to(embeds)
            masks = mm.get_placeholder_mask(ids, embeds, **{f"{kind}_features": rows})
            embeds = embeds.masked_scatter(masks[kind == "video"], rows)
            grids[f"{kind}_grid_thw"] = inputs[f"{kind}_grid_thw"].to(ids.device)
    if not grids:
        return embeds, None, None
    types = model._media_types(ids, inputs.get("mm_token_type_ids"), grids.get("image_grid_thw"), grids.get("video_grid_thw"))
    positions, _ = mm.get_rope_index(ids, types.to(ids.device), attention_mask=inputs.get("attention_mask"), **grids)
    return embeds, positions, int(positions.max().item()) + 1


def _cuda_or(kernel, portable):
    """Call an optional CUDA kernel for CUDA tensors and its PyTorch equivalent for any other device."""
    @wraps(kernel)
    def call(*args, **kwargs):
        first = args[0] if args else next(iter(kwargs.values()))
        return (kernel if first.is_cuda else portable)(*args, **kwargs)
    return call


def _causal_conv1d(x, weight, bias=None, activation=None, seq_idx=None):
    output = F.conv1d(x, weight.unsqueeze(1), bias, padding=weight.shape[-1] - 1, groups=x.shape[1])
    return F.silu(output[..., :x.shape[-1]])


class _GatedNorm(qwen.FusedRMSNormGated or nn.Module):
    """The fused norm for CUDA tensors, the stock Qwen norm for any other device. Both use the same weight."""

    @property
    def variance_epsilon(self):
        return self.eps

    def forward(self, x, gate=None, **options):
        if x.is_cuda:
            return super().forward(x, gate, **options)
        return qwen.Qwen3_5RMSNormGated.forward(self, x, gate)


def allow_cpu(model):
    """Let a model run off the GPU when flash-linear-attention or causal-conv1d is installed.

    Transformers picks their CUDA-only kernels when it builds the layers, before the model has a device.
    """
    for layer in model.modules():
        if not isinstance(layer, qwen.Qwen3_5GatedDeltaNet):
            continue
        if qwen.causal_conv1d_fn is not None:
            layer.causal_conv1d_fn = _cuda_or(layer.causal_conv1d_fn, _causal_conv1d)
            layer.causal_conv1d_update = _cuda_or(layer.causal_conv1d_update, qwen.torch_causal_conv1d_update)
        if qwen.chunk_gated_delta_rule is not None:
            layer.chunk_gated_delta_rule = _cuda_or(layer.chunk_gated_delta_rule, qwen.torch_chunk_gated_delta_rule)
            layer.recurrent_gated_delta_rule = _cuda_or(layer.recurrent_gated_delta_rule,
                                                        qwen.torch_recurrent_gated_delta_rule)
            layer.norm.__class__ = _GatedNorm


class EdgeInstantForConditionalGeneration(PreTrainedModel, GenerationMixin):
    config_class = EdgeInstantConfig
    main_input_name = "input_ids"
    _supports_sdpa = True
    _keep_in_fp32_modules_strict = ["audio_tower", "align", "audio_special"]

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        # Transformers would cast the packed integers and discard their row scales.
        options = {k: kwargs[k] for k in ("cache_dir", "revision", "subfolder", "local_files_only", "token")
                   if k in kwargs}
        if pretrained_model_name_or_path is not None and cached_file(
            pretrained_model_name_or_path, "quantization.json", _raise_exceptions_for_missing_entries=False, **options
        ):
            raise ValueError('Packed INT8 weights require edgeinstant.runtime.load(path, device="cuda:0").')
        return super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)

    def __init__(self, config: EdgeInstantConfig):
        super().__init__(config)
        # The nested Qwen configs otherwise retain their saved dtype when loaded
        # in a dtype different from the checkpoint default.
        thinker_config = config.thinker_config
        thinker_config.text_config.dtype = thinker_config.dtype
        thinker_config.vision_config.dtype = thinker_config.dtype
        self.thinker = Qwen3_5ForConditionalGeneration(thinker_config)
        allow_cpu(self.thinker)
        audio_blocks(config.audio_config)  # Reject unknown or malformed block keys when loading, not at the first audio.
        self.audio_tower = Qwen3OmniMoeAudioEncoder(config.audio_config)
        self.align = AudioProjector(config.projector_config)
        self.audio_special = nn.Embedding(len(config.audio_special_ids), thinker_config.text_config.hidden_size)
        self.post_init()

    def get_input_embeddings(self):
        # Raw token embedding table, before learned audio special embeddings.
        return self.thinker.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.thinker.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.thinker.get_output_embeddings()

    def set_output_embeddings(self, value):
        self.thinker.set_output_embeddings(value)

    def _audio_embeddings(
        self, input_ids: torch.Tensor, features: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        if input_ids is None or mask is None:
            raise ValueError("Audio features require input_ids and feature_attention_mask")
        embeddings, _, _ = embed_media(self, dict(input_ids=input_ids, input_features=features,
                                                feature_attention_mask=mask))
        return embeddings

    def _media_types(self, input_ids, types, image_grid, video_grid):
        if types is None and (image_grid is not None or video_grid is not None):
            if input_ids is None:
                raise ValueError("Multimodal position inference requires input_ids")
            config = self.config.thinker_config
            return multimodal_types(input_ids, config.image_token_id, config.video_token_id)
        return types

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        input_features=None,
        feature_attention_mask=None,
        inputs_embeds=None,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        position_ids=None,
        past_key_values=None,
        use_cache=False,
        logits_to_keep=0,
        **kwargs,
    ):
        """Run the Thinker, applying audio special embeddings when audio features are supplied."""
        if position_ids is None:
            mm_token_type_ids = self._media_types(input_ids, mm_token_type_ids, image_grid_thw, video_grid_thw)
        rope = self.thinker.model
        if past_key_values is None or past_key_values.get_seq_length() == 0:
            rope.rope_deltas = None
        if input_features is not None:
            if inputs_embeds is not None:
                raise ValueError("Pass input_ids with audio features, or supply inputs_embeds")
            inputs_embeds = self._audio_embeddings(input_ids, input_features, feature_attention_mask)
            if position_ids is None and (image_grid_thw is not None or video_grid_thw is not None):
                position_ids = rope.compute_3d_position_ids(
                    input_ids, inputs_embeds, image_grid_thw, video_grid_thw, attention_mask,
                    past_key_values=past_key_values, mm_token_type_ids=mm_token_type_ids,
                )
            input_ids = None  # Qwen takes one of token IDs and embeddings in forward.
        return self.thinker(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            past_key_values=past_key_values,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )

    @torch.no_grad()
    def generate(
        self,
        inputs=None,
        generation_config=None,
        *,
        input_ids=None,
        input_features=None,
        feature_attention_mask=None,
        mm_token_type_ids=None,
        **kwargs,
    ):
        if inputs is not None and input_ids is not None:
            raise ValueError("Pass token IDs as either inputs or input_ids")
        input_ids = inputs if input_ids is None else input_ids
        cache = kwargs.get("past_key_values")
        if cache is None or cache.get_seq_length() == 0:
            self.thinker.model.rope_deltas = None
        mm_token_type_ids = self._media_types(
            input_ids, mm_token_type_ids, kwargs.get("image_grid_thw"), kwargs.get("video_grid_thw")
        )
        if mm_token_type_ids is not None:
            kwargs["mm_token_type_ids"] = mm_token_type_ids
        if input_features is not None:
            if kwargs.get("inputs_embeds") is not None:
                raise ValueError("Pass input_ids with audio features, or supply inputs_embeds")
            kwargs["inputs_embeds"] = self._audio_embeddings(input_ids, input_features, feature_attention_mask)
        self.thinker.generation_config = self.generation_config
        return self.thinker.generate(inputs=input_ids, generation_config=generation_config, **kwargs)
