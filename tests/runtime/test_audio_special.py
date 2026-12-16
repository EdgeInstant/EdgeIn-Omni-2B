"""Check audio-boundary embeddings at the runtime's block boundaries."""

from types import SimpleNamespace
from unittest import TestCase

import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

from edgeinstant.hf.modeling_edgeinstant import embed_media
from edgeinstant.runtime import Conversation, PreparedInput
from edgeinstant.runtime.execution import ModelExecutor
from edgeinstant.runtime.hf import HFBackend
from tests.runtime.support import timing


class AudioSpecialTest(TestCase):
    def setUp(self):
        config = Qwen3_5TextConfig(
            vocab_size=32, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
            linear_key_head_dim=8, linear_value_head_dim=8,
            layer_types=["linear_attention", "full_attention"],
        )
        config._attn_implementation = "sdpa"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(41)
            self.lm = Qwen3_5TextModel(config).eval().to(torch.bfloat16)
        audio_special = torch.nn.Embedding.from_pretrained(
            torch.tensor([0.25, 0.5, 0.75])[:, None].repeat(1, 32)
        )
        self.mm = SimpleNamespace(language_model=self.lm)
        self.model = SimpleNamespace(
            training=False, thinker=SimpleNamespace(model=self.mm), audio_special=audio_special,
            config=SimpleNamespace(audio_pad_id=4, audio_special_ids=[2, 3, 4]),
            get_input_embeddings=lambda: self.lm.embed_tokens,
            get_output_embeddings=torch.nn.Identity,
        )
        self.backend = HFBackend(self.model, ModelExecutor())

    @torch.inference_mode()
    def test_segmented_audio_matches_full_sequence_at_every_suffix_layer(self):
        prefix = self.backend.tokens([1])
        first = self.backend.tokens([2, 4, 4])
        tail = self.backend.tokens([4, 4])
        suffix = self.backend.tokens([3, 5, 6])
        vectors = torch.linspace(-1, 1, 128).view(4, 32).bfloat16()
        ids = torch.cat([block.token_ids for block in (prefix, first, tail, suffix)], dim=1)
        whole, _, _ = embed_media(self.model, {"input_ids": ids}, media={"audio": vectors})
        expected = self.lm(inputs_embeds=whole, output_hidden_states=True, use_cache=False)
        self.backend.prefill(prefix, skip_logits=True)
        for block, audio in zip((first, tail), vectors.split(2), strict=True):
            prepared = self.backend.prepare({"input_ids": block.token_ids}, media={"audio": audio})
            self.assertTrue(torch.equal(prepared.embeddings[block.token_ids.eq(4)], audio))
            self.backend.prefill(prepared, skip_logits=True)
        layers = (0, 1, 2)
        actual = self.backend.prefill(suffix, layers=layers, skip_logits=True)
        for layer, hidden in zip(layers, expected.hidden_states, strict=True):
            with self.subTest(layer=layer):
                target = hidden[:, -suffix.length:].float()
                difference = actual.hidden[layer].float() - target
                relative_l2 = difference.norm(dim=-1) / target.norm(dim=-1)
                self.assertLessEqual(float(relative_l2.max()), 0 if layer == 0 else 0.02)

    @torch.inference_mode()
    def test_image_suffix_preserves_audio_end_embedding(self):
        ids = torch.tensor([[3, 7, 5]])
        pixels = torch.ones((1, 32), dtype=torch.bfloat16)
        self.mm.get_placeholder_mask = lambda ids, embeds, **kwargs: (ids.eq(7).unsqueeze(-1).expand_as(embeds), None)
        self.mm.get_rope_index = lambda ids, *args, **kwargs: (torch.arange(3).expand(3, 1, -1), None)
        self.model._media_types = lambda *args: torch.zeros_like(ids)
        output = self.backend.prepare({"input_ids": ids, "image_grid_thw": torch.tensor([[1, 2, 2]])},
                                      media={"image": pixels})
        raw = self.lm.embed_tokens(ids)
        target = torch.stack((raw[0, 0] + self.model.audio_special.weight[1].to(raw), pixels[0], raw[0, 2]))
        self.assertTrue(torch.equal(output.embeddings[0], target))

    @torch.inference_mode()
    def test_prefill_adds_audio_start_embedding(self):
        block = self.backend.tokens([2])
        step = self.backend.prefill(block, layers=(0,), skip_logits=True)
        raw = self.lm.embed_tokens(block.token_ids)
        torch.testing.assert_close(step.hidden[0], raw + self.model.audio_special.weight[0].to(raw),
                                   atol=0, rtol=0)

    @torch.inference_mode()
    def test_decode_step_adds_audio_end_embedding(self):
        self.backend.prefill(self.backend.tokens([1]), skip_logits=True)
        step = self.backend.decode_step(3, layers=(0,))
        raw = self.lm.embed_tokens(torch.tensor([[3]]))
        torch.testing.assert_close(step.hidden[0], raw + self.model.audio_special.weight[1].to(raw),
                                   atol=0, rtol=0)

    @torch.inference_mode()
    def test_history_slices_keep_one_rotary_origin_and_release_the_executor(self):
        text = self.backend.tokens([1, 5])
        tokens = torch.tensor([[7, 7, 7, 7]])
        positions = torch.tensor([[[0, 0, 0, 0]], [[0, 0, 1, 1]], [[0, 1, 0, 1]]])
        media = PreparedInput(tokens, self.lm.embed_tokens(tokens), positions, 2)
        blocks = [text, media, text]
        control = HFBackend(self.model, ModelExecutor())
        for block in blocks:
            control.prefill(block, skip_logits=True)
        replay = self.backend.replay_history(blocks, block_tokens=3)
        lengths = []
        for _ in replay:
            lengths.append(self.backend.length)
            self.assertIsNone(self.backend.executor._owner)
        self.assertEqual(lengths, [3, 6])
        self.assertEqual(self.backend.length, 8)
        self.assertEqual(self.backend.snapshot().rotary_cursor, 6)
        out = self.backend.prefill(text, layers=(2,))
        expected = control.prefill(text, layers=(2,))
        torch.testing.assert_close(out.logits, expected.logits, rtol=.02, atol=.02)

    @torch.inference_mode()
    def test_compaction_replays_audio_end_embedding(self):
        tokenizer = SimpleNamespace(eos_token_id=6, convert_tokens_to_ids=lambda _: 7)
        processor = SimpleNamespace(tokenizer=tokenizer, reply_end_ids=(6,))
        chat = Conversation(self.backend, processor, timing=timing(), system_prompt="",
                            audio_prompt="", token_budget=4, media_budget_bytes=1024)
        for ids in ([1, 5], [3, 5]):
            chat.append_user(self.backend.tokens(ids))
            chat.start_reply()
            chat.finish_reply()

        replayed = []
        hook = self.lm.layers[0].register_forward_pre_hook(
            lambda _layer, args: replayed.append(args[0])
        )
        try:
            self.assertEqual(chat.compact_history(), 1)
        finally:
            hook.remove()
        self.assertEqual(self.backend.length, 3)
        raw = self.lm.embed_tokens(torch.tensor([3]))
        torch.testing.assert_close(replayed[0][0, :1], raw + self.model.audio_special.weight[1].to(raw),
                                   atol=0, rtol=0)
