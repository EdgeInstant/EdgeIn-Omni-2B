"""Display-to-speech filtering preserves the original playback frontier."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from edgeinstant.runtime.conversation import ReplyDecoder
from edgeinstant.runtime.speech_text import SpeechText
from edgeinstant.runtime.text_normalization import StreamingNormalizer
from tests.runtime.test_text_normalization import FakeChat


class SpeechTextTest(unittest.TestCase):
    def speech(self, chat, normalizer=None):
        speech = SpeechText(chat, normalizer or StreamingNormalizer())
        patcher = patch.object(speech, "_feature", side_effect=chat.feature)
        patcher.start()
        self.addCleanup(patcher.stop)
        return speech

    def test_mixed_token_recomputed_and_trailing_emoji_stays_on_display(self):
        chat = FakeChat()
        speech = self.speech(chat)
        self.assertEqual(speech.push("Hi", 101, None), [101])
        self.assertEqual(speech.push("Hi😊!", 102, None), [ord("!")])
        self.assertEqual(speech.push("Hi😊!🎉", 103, None), [])
        self.assertEqual(speech.finish(), [])
        self.assertEqual(speech.text, "Hi😊!🎉")
        self.assertEqual(speech.heard_text(1, speech.text), "Hi")
        self.assertEqual(speech.heard_text(2, speech.text), "Hi😊!")
        self.assertEqual(chat.backend.branches, [[ord("!")]])
        self.assertEqual(chat.backend.history, [100])

    def test_incomplete_utf8_joiners_flags_and_keycap_never_reach_talker(self):
        chat = FakeChat()
        speech = self.speech(chat)
        self.assertEqual(speech.push("", 101, None, incomplete=True), [])
        self.assertEqual(speech.push("👩", 102, None), [])
        self.assertEqual(speech.push("👩‍", 103, None), [])
        self.assertEqual(speech.push("👩‍💻🇨🇳1", 104, None), [])
        self.assertEqual(speech.push("👩‍💻🇨🇳1️", 105, None), [])
        self.assertEqual(speech.push("👩‍💻🇨🇳1️⃣", 106, None), [])
        self.assertEqual(speech.push("👩‍💻🇨🇳1️⃣好", 107, None), [107])
        self.assertEqual(speech.heard_text(1, speech.text), speech.text)
        self.assertEqual(chat.backend.branches, [])

    def test_formatting_marks_stay_on_display_only(self):
        chat = FakeChat()
        speech = self.speech(chat)
        self.assertEqual(speech.push("Hi", 101, None), [101])
        self.assertEqual(speech.push("Hi • `x`。", 102, None), list(map(ord, "  x。")))
        self.assertEqual(speech.finish(), [])
        self.assertEqual(speech.text, "Hi • `x`。")

    def test_address_lookahead_preserves_unsplit_text_features(self):
        chat = FakeChat()
        speech = self.speech(chat, StreamingNormalizer())
        self.assertEqual(speech.push("Services", 101, None), [101])
        self.assertEqual(speech.push("Services rendered", 102, None), [102])
        self.assertEqual(speech.push("Services rendered for", 103, None), [103])
        self.assertEqual(speech.finish(), [])
        self.assertEqual(chat.backend.branches, [])
        self.assertEqual(speech.heard_text(2, speech.text), "Services rendered")

    def test_address_prefix_holds_features_until_the_host_is_known(self):
        chat = FakeChat()
        speech = self.speech(chat, StreamingNormalizer("english"))
        self.assertEqual(speech.push("Visit", 101, None), [101])
        self.assertEqual(speech.push("Visit https", 102, None), [])
        self.assertEqual(speech.push("Visit https://", 103, None), [])
        self.assertEqual(speech.push("Visit https://example.com", 104, None), [])
        speech.finish()
        spoken = "".join(chr(token) for branch in chat.backend.branches for token in branch)
        self.assertEqual(spoken.strip(), "h t t p s colon slash slash example dot com")

    def test_numeric_normalization_does_not_read_a_keycap_digit(self):
        speech = self.speech(FakeChat(), StreamingNormalizer())
        self.assertEqual(speech.push("1", 101, None), [])
        self.assertEqual(speech.push("1️⃣", 102, None), [])
        self.assertEqual(speech.push("1️⃣好", 103, None), [103])
        self.assertEqual(speech.finish(), [])
        self.assertEqual(speech.heard_text(1, speech.text), "1️⃣好")

    def test_reply_uses_only_spoken_positions_and_keeps_markup_in_model_history(self):
        tags = {tag: i for i, tag in enumerate(
            ("<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"), 1)}
        for tokens, spoken in (
            ([80, 1, 81, 2, 3, 82, 4, 5, 83, 6, 84], [80, 84]),
            ([80, 3, 82], [80]),
            ([90, 3, 82, 4, 91, 3, 82, 4, 90], []),
            ([80, 90, 3, 82, 4, 91, 84, 91, 85, 90], [80, 92, 84, 91, 85]),
            ([80, 3, 82, 4, 91, 84], [80, 92, 84]),
            ([80, 90, 3, 82, 4, 91, 86], [80, 86]),
        ):
            with self.subTest(tokens=tokens):
                past = []
                feature_layers = []

                def decode_token(token, *, layers):
                    past.append(token)
                    feature_layers.append(layers)
                    return len(past)

                chat = SimpleNamespace(
                    processor=SimpleNamespace(tokenizer=SimpleNamespace(
                        all_special_ids=(100,), convert_tokens_to_ids=tags.get,
                        decode=lambda ids, **_: {86: " next", 90: "\n\n", 91: "\n"}.get(ids[0], "word"),
                        encode=lambda *_a, **_kw: [92])),
                    stop_tokens={100}, decode_token=decode_token)
                decoder = ReplyDecoder(chat, None, len(tokens) + 1)
                for token in tokens + [100]:
                    decoder.step(token)
                self.assertEqual([token for token, _ in decoder.visible], spoken)
                for token, position in decoder.visible:
                    if token == 92:
                        self.assertIn(past[position - 1], (90, 91))
                    else:
                        self.assertEqual(past[position - 1], token)
                    self.assertIsNone(feature_layers[position - 1])
                for index, token in enumerate(past):
                    if token in tags.values() or token in (81, 82, 83):
                        self.assertEqual(feature_layers[index], ())
                self.assertEqual(past, tokens)
                self.assertEqual(decoder.reason, "stop")


if __name__ == "__main__":
    unittest.main()
