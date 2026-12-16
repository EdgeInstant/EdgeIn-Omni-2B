"""Pass the HF processor's unpadded render to the vLLM media encoder."""

from uuid import uuid4

import torch
from vllm.inputs.engine import mm_input, tokens_input
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems, PlaceholderRange
from vllm.multimodal.parse import MultiModalDataParser, ProcessorBatchItems
from vllm.multimodal.processing import BaseDummyInputsBuilder, BaseMultiModalProcessor, BaseProcessingInfo

_CPU_FIELDS = {"mm_token_type_ids", "image_grid_thw", "video_grid_thw", "feature_attention_mask"}
_ENCODER_FIELDS = {
    *_CPU_FIELDS, "slot_ids", "pixel_values", "pixel_values_videos", "input_features",
}


def render_prompt(encoded):
    """Create a token prompt with one encoder item for the entire media timeline."""
    ids = encoded["input_ids"][0].tolist()
    prompt = {"prompt_token_ids": ids}
    fields = {key: value for key, value in encoded.items() if key in _ENCODER_FIELDS}
    if fields.keys() - {"mm_token_type_ids"}:
        prompt["multi_modal_data"] = {"media": [fields]}
    return prompt


class MediaParser(MultiModalDataParser):
    def _get_subparsers(self):
        return {"media": lambda data: ProcessorBatchItems(data, "media")}


class ProcessingInfo(BaseProcessingInfo):
    def get_data_parser(self):
        return MediaParser()

    def get_supported_mm_limits(self):
        return {"media": 1}

    def get_mm_max_tokens_per_item(self, seq_len, mm_counts):
        return {"media": seq_len}


class DummyInputs(BaseDummyInputsBuilder):
    def get_dummy_text(self, mm_counts):
        if not mm_counts.get("media"):
            return ""
        tokenizer = self.info.get_tokenizer()
        return tokenizer.decode([self.info.get_hf_config().image_token_id])

    def get_dummy_mm_data(self, seq_len, mm_counts, mm_options):
        if not mm_counts.get("media"):
            return {}
        vision = self.info.get_hf_config().vision_config
        merge = vision.spatial_merge_size
        width = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
        return {"media": [{
            "mm_token_type_ids": torch.ones((1, 1), dtype=torch.long),
            "image_grid_thw": torch.tensor([[1, merge, merge]]),
            "pixel_values": torch.zeros((merge**2, width)),
        }]}


class MultiModalProcessor(BaseMultiModalProcessor[ProcessingInfo]):
    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        return {key: MultiModalFieldConfig.batched("media", keep_on_cpu=key in _CPU_FIELDS)
                for key in hf_inputs}

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        # The shared HF processor has already expanded the final token sequence.
        return []

    def apply(self, inputs, timing_ctx):
        ids = inputs.prompt
        if isinstance(ids, str):
            ids = self.info.get_tokenizer().encode(ids, add_special_tokens=False)
        if "media" not in inputs.mm_data_items:
            return tokens_input(ids)
        (encoded,) = inputs.mm_data_items["media"].get_all()
        config = self.info.get_hf_config()
        ids_tensor = torch.tensor(ids, dtype=torch.long)
        slots = torch.zeros_like(ids_tensor, dtype=torch.bool)
        for field, tokens in (
            ("input_features", config.audio_special_ids),
            ("pixel_values", [config.image_token_id]),
            ("pixel_values_videos", [config.video_token_id]),
        ):
            if field in encoded:
                for token in tokens:
                    slots |= ids_tensor.eq(token)
        points = slots.nonzero().flatten()
        if not len(points):
            raise ValueError("Rendered media requires media slots in the prompt")
        start, stop = int(points[0]), int(points[-1]) + 1
        fields = {**encoded, "slot_ids": ids_tensor[slots]}
        kwargs = MultiModalKwargsItems.from_hf_inputs(
            {key: value.unsqueeze(0) for key, value in fields.items()},
            self._get_mm_fields_config(fields, {}),
        )
        # The item contains prompt-specific positions. Give each render a distinct cache identity.
        uuids = inputs.mm_uuid_items or {}
        key = (uuids.get("media") or [None])[0] or uuid4().hex
        return mm_input(ids, kwargs, {"media": [key]},
                        {"media": [PlaceholderRange(start, stop - start, slots[start:stop])]})
