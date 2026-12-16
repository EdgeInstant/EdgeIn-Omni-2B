"""vLLM Qwen3.5 decoding with the EdgeInstant HF vision and audio encoders."""

import torch
from torch import nn
from torch.nn.functional import pad
from transformers import Qwen3OmniMoeAudioEncoderConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model, Qwen3_5VisionModel
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration
from vllm.model_executor.models.utils import WeightsMapper, maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY

from edgeinstant.hf.audio_model import AudioProjector, add_audio_special, audio_blocks, encode_audio
from edgeinstant.hf.media_inputs import mel_token_count

from .processing import DummyInputs, MultiModalProcessor, ProcessingInfo


@MULTIMODAL_REGISTRY.register_processor(MultiModalProcessor, info=ProcessingInfo, dummy_inputs=DummyInputs)
class EdgeInstantForVLLM(Qwen3_5ForConditionalGeneration):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "thinker.model.visual.": "visual.",
            "thinker.model.language_model.": "language_model.model.",
            "thinker.lm_head.": "language_model.lm_head.",
        }
    )
    get_vision_position_ids = Qwen3_5Model.get_vision_position_ids

    def __init__(self, *, vllm_config, prefix="model"):
        nn.Module.__init__(self)
        self.model_config = vllm_config.model_config
        self.multimodal_config = self.model_config.multimodal_config
        self.is_multimodal_pruning_enabled = False
        self.config = config = self.model_config.hf_config
        with self._mark_language_model(vllm_config):
            self.language_model = Qwen3_5ForCausalLM(
                vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model")
            )
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors
        config.vision_config._attn_implementation = "sdpa"
        with self._mark_tower_model(vllm_config, "media"):
            self.visual = Qwen3_5VisionModel(config.vision_config)
            audio = Qwen3OmniMoeAudioEncoderConfig(**config.audio_config)
            audio._attn_implementation = "sdpa"
            audio_blocks(audio)  # Reject unknown or malformed block keys when loading.
            self.audio_tower = Qwen3OmniMoeAudioEncoder(audio).float()
            self.align = AudioProjector(config.projector_config).float()
            self.audio_special = nn.Embedding(
                len(config.audio_special_ids), config.text_config.hidden_size, dtype=torch.float32
            )

    def get_mm_mapping(self):
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            tower_model=["visual", "audio_tower"],
            connector=["align", "audio_special"],
        )

    def get_mrope_input_positions(self, input_tokens, mm_features):
        ids = torch.tensor(input_tokens).unsqueeze(0)
        if not mm_features:
            return torch.arange(ids.numel()).expand(3, -1).clone(), 0
        (feature,) = mm_features
        fields = feature.data.get_data()
        positions, delta = Qwen3_5Model.get_rope_index(
            self, ids, fields["mm_token_type_ids"], fields.get("image_grid_thw"), fields.get("video_grid_thw")
        )
        return positions[:, 0].contiguous(), int(delta.item())

    def _vision(self, pixels, grids):
        merge = self.config.vision_config.spatial_merge_size**2
        counts = [int(grid.prod(-1).sum()) // merge for grid in grids]
        pixels = torch.cat(tuple(pixels)).to(self.visual.dtype)
        output = self.visual(pixels, grid_thw=torch.cat(tuple(grids)).to(pixels.device))
        return output.pooler_output.split(counts)

    def _audio(self, features, masks, counts):
        width = max(feature.shape[-1] for feature in features)
        features = torch.cat([pad(value, (0, width - value.shape[-1])) for value in features])
        masks = torch.cat([pad(value, (0, width - value.shape[-1])) for value in masks])
        return self.align(encode_audio(self.audio_tower, features, masks)).split(counts)

    def embed_multimodal(self, **fields):
        """Place media embeddings and add audio special rows for requests with audio features."""
        if not fields:
            return ()
        ids = fields["slot_ids"]
        embeddings = [self.language_model.embed_input_ids(row) for row in ids]
        if "input_features" in fields:
            audio_slots = [row.eq(self.config.audio_pad_id) for row in ids]
            # Count audio slots on the CPU before the encoder runs.
            lengths = fields["feature_attention_mask"]

            counts = [sum(map(mel_token_count, mask.sum(-1).tolist())) for mask in lengths]
            audio = self._audio(fields["input_features"], lengths, counts)
            for index, (row, embed, vectors, slots) in enumerate(zip(ids, embeddings, audio, audio_slots, strict=True)):
                embed = add_audio_special(embed, row, self.config.audio_special_ids, self.audio_special.weight)
                embed[slots] = vectors.to(embed)
                embeddings[index] = embed
        for pixels, grid, token in (
            ("pixel_values", "image_grid_thw", self.config.image_token_id),
            ("pixel_values_videos", "video_grid_thw", self.config.video_token_id),
        ):
            if pixels in fields:
                vectors = self._vision(fields[pixels], fields[grid])
                for row, embed, features in zip(ids, embeddings, vectors, strict=True):
                    embed[row.eq(token)] = features.to(embed)
        return tuple(embeddings)
