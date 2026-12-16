"""Configuration for the EdgeInstant Thinker."""

from transformers import PretrainedConfig
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig


def validate_audio_layout(options):
    layout = dict(audio_tap="proj2", audio_stack=1, audio_pool=1)
    if any(options.get(key, value) != value for key, value in layout.items()):
        raise ValueError("The audio encoder requires the proj2 tap and unit stack/pool")
    return layout


class EdgeInstantConfig(PretrainedConfig):
    model_type = "edgeinstant"
    sub_configs = {"thinker_config": Qwen3_5Config, "audio_config": Qwen3OmniMoeAudioEncoderConfig}

    def __init__(
        self,
        thinker_config=None,
        audio_config=None,
        projector_config=None,
        audio_pad_id=248076,
        audio_special_ids=None,
        **kwargs,
    ):
        kwargs.update(validate_audio_layout(kwargs))
        for name, value in (("thinker_config", thinker_config), ("audio_config", audio_config)):
            config_type = EdgeInstantConfig.sub_configs[name]
            setattr(self, name, value if isinstance(value, config_type) else config_type(**(value or {})))
        self.audio_pad_id = audio_pad_id
        self.audio_special_ids = list(
            (248070, 248071, 248076) if audio_special_ids is None else audio_special_ids
        )
        audio_size = self.audio_config.output_dim
        hidden_size = self.thinker_config.text_config.hidden_size
        expected = dict(
            norm_size=audio_size,
            input_size=audio_size,
            output_size=hidden_size,
            align_mode="mlp",
            audio_out_norm=False,
        )
        self.projector_config = {"intermediate_size": 8 * hidden_size, **expected, **(projector_config or {})}
        middle = self.projector_config["intermediate_size"]
        if any(self.projector_config[key] != value for key, value in expected.items()) or (
            type(middle) is not int or middle <= 0
        ):
            raise ValueError("The audio projector requires two MLP layers with no output normalization")
        kwargs.setdefault("tie_word_embeddings", self.thinker_config.tie_word_embeddings)
        super().__init__(**kwargs)

    def get_text_config(self, decoder=None, encoder=None):
        return self.thinker_config.get_text_config(decoder=decoder, encoder=encoder)
