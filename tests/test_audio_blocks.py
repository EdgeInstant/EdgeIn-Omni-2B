"""Audio block context in the package's encoder (omni-thinker 14dedfe): config checks and block semantics."""

from types import SimpleNamespace
from unittest import TestCase

import torch
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder,
    _get_feat_extract_output_lengths,
)

from edgeinstant.hf.audio_model import BLOCK_KEYS, audio_blocks, encode_audio


def tower():
    config = Qwen3OmniMoeAudioEncoderConfig(
        num_mel_bins=16, encoder_layers=1, encoder_attention_heads=2, encoder_ffn_dim=32, d_model=16,
        output_dim=8, n_window=50, n_window_infer=800, downsample_hidden_size=8, max_source_positions=1500)
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return Qwen3OmniMoeAudioEncoder(config).float().eval()


def configure(model, **keys):
    for key in BLOCK_KEYS:
        if key in keys:
            setattr(model.config, key, keys[key])
        elif hasattr(model.config, key):
            delattr(model.config, key)


class AudioBlocks(TestCase):
    def test_config_keys(self):
        config = SimpleNamespace(n_window=50)
        self.assertIsNone(audio_blocks(config))
        self.assertEqual(audio_blocks(SimpleNamespace(n_window=50, block_seconds=2, block_left_seconds=1,
                                                      block_right_seconds=.5)), (200, 100, 50))
        for keys, message in (({"block_left_seconds": 1}, "requires block_seconds"),
                              ({"block_seconds": 1.5}, "whole seconds"),
                              ({"block_seconds": 2, "block_right_seconds": .005}, "multiple of 10 ms"),
                              ({"block_seconds": 0}, "positive"),
                              ({"block_seconds": 2, "block_overlap_seconds": 1}, "Unsupported audio encoder keys")):
            with self.subTest(keys=keys), self.assertRaisesRegex(ValueError, message):
                audio_blocks(SimpleNamespace(n_window=50, **keys))

    def test_without_keys_the_encoder_is_unchanged(self):
        model = tower()
        features = torch.randn(2, 16, 900)
        mask = (torch.arange(900) < torch.tensor([[900], [430]])).long()
        configure(model)
        with torch.no_grad():
            plain = encode_audio(model, features, mask)
        self.assertEqual(len(plain), sum(_get_feat_extract_output_lengths(n) for n in (900, 430)))

    def test_each_block_is_its_window_encoded_alone(self):
        # The reference meaning of a block: encode [start - left, end + right) as its own recording and keep the
        # block's outputs. Windows here stay inside n_window_infer, where both computations are one attention span.
        model = tower()
        lengths = (730, 260)
        features = torch.randn(2, 16, max(lengths))
        mask = (torch.arange(max(lengths)) < torch.tensor(lengths)[:, None]).long()
        block, left, right = 200, 100, 50
        configure(model, block_seconds=2, block_left_seconds=1, block_right_seconds=.5)
        with torch.no_grad():
            actual = encode_audio(model, features, mask)
            configure(model)
            expected = []
            for row, length in zip(features, lengths):
                for start in range(0, length, block):
                    end = min(length, start + block)
                    first, last = max(0, start - left), min(length, end + right)
                    window = row[None, :, first:last]
                    hidden = encode_audio(model, window, torch.ones(1, last - first, dtype=torch.long))
                    skip = _get_feat_extract_output_lengths(start - first)
                    expected.append(hidden[skip:skip + _get_feat_extract_output_lengths(end - start)])
        expected = torch.cat(expected)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(len(actual), sum(_get_feat_extract_output_lengths(n) for n in lengths))
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)
