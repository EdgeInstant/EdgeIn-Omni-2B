"""The media budget evicts complete turns while preserving the retained KV order."""

import types
import unittest
import weakref

import numpy as np

from edgeinstant.runtime import Conversation, PreparedInput
from edgeinstant.runtime.backend import Step
from tests.runtime.support import timing


class Backend:
    audio_prompt = ""
    reply_prompt = ""
    feature_layers = ()
    length = 0

    def tokens(self, ids):
        return PreparedInput(np.array([ids]))

    def snapshot(self):
        return self.length

    def restore(self, length):
        self.length = length

    def prefill(self, block, **_options):
        self.length += block.length
        return Step(None, {})

    def replay_history(self, blocks, *, block_tokens):
        for block in blocks:
            self.prefill(block, skip_logits=True)
        return iter(())


class MediaBudgetTests(unittest.TestCase):
    def test_oldest_complete_turn_dropped_under_byte_budget(self):
        processor = types.SimpleNamespace(
            reply_end_ids=(7, 6),
            tokenizer=types.SimpleNamespace(eos_token_id=7, convert_tokens_to_ids=lambda _: 7),
        )
        chat = Conversation(Backend(), processor, timing=timing(), token_budget=100, media_budget_bytes=32)

        def turn(token):
            vectors = np.zeros((1, 1, 6), dtype=np.float32)
            block = PreparedInput(np.array([[token]]), embeddings=vectors)
            chat.append_user(block)
            chat.start_reply()
            chat.finish_reply()
            return weakref.ref(vectors)

        first = turn(1)
        second = turn(2)
        self.assertEqual(chat.compact_history(), 1)
        self.assertIsNone(first())
        self.assertIsNotNone(second())
        self.assertEqual(chat.media_bytes, 24)
        self.assertEqual(chat.backend.length, 3)
        self.assertEqual(chat.history[0].token_ids.tolist(), [[2]])

    def test_reserve_makes_room_before_an_active_turn(self):
        processor = types.SimpleNamespace(
            reply_end_ids=(7, 6),
            tokenizer=types.SimpleNamespace(eos_token_id=7, convert_tokens_to_ids=lambda _: 7),
        )
        chat = Conversation(Backend(), processor, timing=timing(), token_budget=100, media_budget_bytes=32)
        block = PreparedInput(np.array([[1]]), embeddings=np.zeros((1, 1, 6), dtype=np.float32))
        chat.append_user(block)
        chat.start_reply()
        chat.finish_reply()
        self.assertEqual(chat.compact_history(reserve_media=12), 1)
        self.assertEqual(chat.media_bytes, 0)
        self.assertEqual(chat.backend.length, 0)
