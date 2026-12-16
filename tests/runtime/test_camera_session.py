"""Exercise camera transactions using the public session and playback acknowledgements."""

from time import monotonic
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from edgeinstant.runtime import Conversation, DuplexSession, ModelExecutor, PreparedInput
from edgeinstant.runtime.conversation import AudioPiece, CameraPair, StillImage
from edgeinstant.runtime.detection import StateReading, TurnDetector
from edgeinstant.runtime.policy import Action
from edgeinstant.runtime.timing import CameraSettings, RuntimeSettings
from tests.runtime.support import timing
from tests.runtime.test_media_retention import Backend


class Player:
    sample_rate = 24000
    samples_per_frame = 10
    text = "OK"
    heard_text = ""
    done = False
    emitted = played = 0

    def advance_stage(self):
        self.emitted += 10
        self.done = self.emitted == 20
        return True, {"sample_start": self.emitted - 10, "sample_end": self.emitted}

    def acknowledge(self, end):
        first = end > 0 and self.played == 0
        self.played = end
        if end:
            self.heard_text = self.text
        return first


class SessionFixture:
    def __init__(self, actions=(), *, camera=True, max_frames=33):
        backend = Backend()
        backend.executor = ModelExecutor()
        backend.embedding_bytes = 12
        self.prefills = []
        prefill = backend.prefill

        def append(block, **kwargs):
            self.prefills.append(block)
            return prefill(block, **kwargs)

        backend.prefill = append
        backend.prepare = lambda inputs, media=None: PreparedInput(
            inputs["input_ids"], embeddings=None if not media else next(iter(media.values())),
        )
        tokenizer = SimpleNamespace(
            eos_token_id=7, all_special_ids=(7,), convert_tokens_to_ids=lambda _: 7,
        )

        def render(clip, blocks, times, tensors, *, image_grid, text):
            return {"input_ids": np.array([[60] + [61] * 8 * len(times) + ([62] if image_grid is not None else [])])}

        processor = SimpleNamespace(
            tokenizer=tokenizer, reply_end_ids=(7, 6), audio_pad_id=31,
            feature_extractor=SimpleNamespace(hop_length=160), state_prefix_ids=(30,),
            text_ids=lambda _: (11,), apply_chat_template=lambda *args, **kwargs: {"input_ids": np.array([[12]])},
            system_ids=lambda _: (13, 14, 15),
            microphone_token_count=lambda *_: 1, camera_reserve=lambda _: (12, 8),
            camera_turn=render, microphone_chunk=lambda count, first: {
                "input_ids": np.array([[30, 31] if first else [31]]),
            },
            microphone_suffix=lambda _, grid=None: {"input_ids": np.array([[32, 33] if grid is None else [32, 62, 33]])},
        )
        spec = timing()
        self.chat = Conversation(backend, processor, timing=spec, system_prompt="system",
                                 token_budget=128, media_budget_bytes=1_000_000)
        self.chat.encode_audio = lambda wave, _: AudioPiece(1, torch.tensor([[wave[0], wave[-1], len(wave)]]), len(wave))
        self.chat.user_audio = lambda wave, _: (wave, spec.sample_rate)
        self.image = Image.new("RGB", (32, 32))
        grid, vectors = torch.tensor([[1, 2, 2]]), torch.ones(1, 3)
        self.chat.encode_camera_pair = lambda first, last, settings: CameraPair(
            first.sample, last.sample, grid, vectors,
        )
        self.picture = StillImage(self.image, grid, vectors)
        self.chat.encode_image = lambda image: self.picture
        self.state = 1

        def read(*_args):
            return StateReading(tuple(float(self.state == i) for i in range(6)), 0., 0.)

        detector = TurnDetector(read, spec, RuntimeSettings(8, .5, 3, 3, 42, 896, 3), since_playing=50)
        actions = iter(actions)
        policy = SimpleNamespace(layers=(), trigger=.5, playback_trigger=.5,
                                 evaluate=lambda *_args, **_kwargs: Action(next(actions), (1., 0., 0.)))
        self.events = []
        self.session = DuplexSession(
            self.chat, detector, policy, lambda *args, **kwargs: Player(), event_sink=self.events.append,
            camera=CameraSettings(fps=2, max_pixels=147456, max_frames=max_frames) if camera else None,
        )
        self.clock = monotonic() - 5

    def camera(self, offset):
        return self.session.stage_camera_frame(self.image, captured=self.clock + offset)

    def mic(self, state, frames=1, *, playing=False):
        self.state = state
        events = []
        for _ in range(frames):
            pcm = np.full(self.session.timing.frame_samples, self.session.ring.end + 1, dtype=np.float32)
            events.extend(self.session.feed(pcm, playing=playing))
            if self.session._candidate is not None:
                events.extend(self.session.tick())
        # Speech start/stop notifications are covered by their own test.
        return [event for event in events if event["type"] not in ("speech_started", "speech_stopped")]

    def last_camera(self):
        return next(block.camera for block in reversed(self.chat.history) if block.camera is not None)

    def complete(self):
        self.session.tick()
        self.session.acknowledge(self.session.reply.number, 1)
        self.session.tick()
        events = self.session.acknowledge(self.session.reply.number, 20)
        while self.session.ready():
            events.extend(self.session.tick())
        return events


class CameraSessionTests(TestCase):
    def test_stop_camera_forgets_pending_pair_even_without_microphone(self):
        fx = SessionFixture()
        for when in (0, .5, 1):
            fx.camera(when)
        fx.session.stop_camera()
        fx.session.user("Now?", respond=True)
        self.assertFalse(any(b.camera for b in fx.chat.history))
        fx.complete()
        fx.camera(1.01)
        self.assertFalse(fx.session._camera_frames)
        fx.camera(1.51)
        self.assertEqual(len(fx.session._camera_frames), 1)

    def test_saturated_audio_history_admits_the_first_photo_or_camera_question(self):
        for camera in (False, True):
            fx = SessionFixture(["answer"] * 12, camera=camera)
            for _ in range(11):
                fx.mic(1)
                fx.mic(2, 2)
                fx.complete()
            fx.chat.token_budget = fx.chat.backend.length + 14  # only a plain voice question fits
            if camera:
                for index in range(8):
                    fx.camera(index / 2)
            else:
                fx.session.stage_image(fx.image)
            fx.mic(1)
            events = fx.mic(2, 2)
            self.assertIn("history_compacted", [e["type"] for e in events])
            self.assertIsNotNone(fx.session.reply)
            if camera:
                self.assertEqual(len(fx.last_camera().times), 4)

    def test_staged_picture_keeps_its_legacy_decision_suffix(self):
        fx = SessionFixture(["answer"])
        fx.session.stage_image(fx.image)
        fx.mic(1)
        fx.mic(2, 2)
        candidate = next(event for event in fx.events if event["type"] == "candidate")
        self.assertEqual(candidate["history"][-1].token_ids[0].tolist(), [32, 62, 33])

    def test_ignore_is_audio_only_and_an_unplayed_camera_reply_rolls_back(self):
        fx = SessionFixture(["ignore", "answer", "answer"])
        fx.camera(0)
        fx.camera(.5)
        fx.mic(1)
        self.assertEqual([e["action"] for e in fx.mic(2, 2)], ["ignore"])
        self.assertTrue(all(block.camera is None for block in fx.chat.history))

        fx.camera(.5)
        fx.mic(1)
        self.assertEqual([e["type"] for e in fx.mic(2, 2)], ["decision", "start"])
        first = fx.last_camera()
        self.assertEqual(first.clip.samples, 6 * fx.session.timing.frame_samples)
        self.assertEqual(first.audio[:, :2].tolist(), [[1, 3], [4, 6]])
        self.assertEqual(fx.session.interrupt()[0]["type"], "stop")
        self.assertTrue(all(block.camera is None for block in fx.chat.history))

        fx.camera(1.)
        fx.mic(1)
        fx.mic(2, 2)
        again = fx.last_camera()
        self.assertEqual(again.clip.samples, 9 * fx.session.timing.frame_samples)
        self.assertEqual(again.audio[:, :2].tolist(), [[1, 3], [4, 6], [7, 9]])
        probes = [e for e in fx.events if e["type"] == "candidate"]
        self.assertEqual(len(probes), 3)
        self.assertTrue(all(b.camera is None for e in probes for b in e["history"]))

    def test_first_playback_ack_keeps_the_camera_history_checkpoint(self):
        fx = SessionFixture(["answer"])
        fx.session.user("Earlier turn", respond=True)
        fx.complete()
        fx.session.stage_image(fx.image)
        for index in range(60):
            if index in (0, 4, 34, 38):
                fx.camera(index * .16)
            fx.mic(1)
        fx.mic(2, 3)
        self.assertEqual(len(fx.last_camera().times), 2)
        self.assertIs(fx.last_camera().image, fx.picture)
        checkpoint = fx.session.reply.history_checkpoint
        fx.session.tick()
        fx.session.acknowledge(fx.session.reply.number, 1)
        self.assertIs(fx.session.reply.history_checkpoint, checkpoint)
        self.assertIsNone(fx.session.reply.before_user)
        fx.session.tick()
        fx.prefills.clear()
        events = fx.session.acknowledge(fx.session.reply.number, 20)
        self.assertEqual(events[-1]["type"], "end")
        self.assertEqual([b.token_ids[0, 0] for b in fx.prefills], [7])
        self.assertEqual(len(fx.last_camera().times), 2)
        self.assertTrue(fx.session.ready())
        while fx.session.ready():
            fx.session.tick()
        self.assertTrue(all(block.camera is None for block in fx.chat.history))
        # At 10.08 s the 4 s group boundary excludes only the first temporal patch.
        self.assertEqual(fx.chat.history[-2].token_ids.tolist(), [[60, *([61] * 8), 62]])
        self.assertEqual(fx.chat.history[-2].embeddings[-1, 1], 63)
        self.assertEqual(fx.chat.history[-1].token_ids.tolist(), [[7, 6]])
        self.assertIs(fx.chat.history[-1], fx.prefills[-1])
        self.assertTrue(all(a is b for a, b in zip(checkpoint.records, fx.chat.history)))

    def test_only_camera_turns_are_sealed_and_short_video_needs_no_replay(self):
        for camera in (False, True):
            fx = SessionFixture(["answer"], camera=camera)
            if camera:
                fx.camera(0.)
                fx.camera(.5)
            fx.session.stage_image(fx.image)
            fx.mic(1)
            fx.mic(2, 2)
            candidate = next(e for e in fx.events if e["type"] == "candidate")
            current = fx.chat.history
            with patch.object(fx.chat, "_camera_history", wraps=fx.chat._camera_history) as seal, \
                    patch.object(fx.chat.backend, "replay_history") as replay:
                fx.complete()
                self.assertEqual(seal.call_count, int(camera))
                replay.assert_not_called()
            self.assertTrue(all(block.camera is None for block in fx.chat.history))
            if camera:
                self.assertIs(fx.chat.history[-2].embeddings, current[-1].embeddings)
                self.assertEqual(fx.chat.history[-2].token_ids.tolist(), [[60, *([61] * 8), 62]])
            else:
                self.assertTrue(all(a is b for a, b in zip(candidate["history"], fx.chat.history)))

    def test_camera_history_preserves_original_group_boundaries(self):
        from edgeinstant.hf.video_media import camera_history_start

        for duration, offset in ((5., 0), (8., 0), (8.001, 2), (10., 2), (10.08, 4), (16.5, 10)):
            self.assertEqual(camera_history_start(duration), offset)

    def test_typed_turn_limits_history_even_when_the_microphone_clock_is_stopped(self):
        fx = SessionFixture()
        fx.chat.token_budget = 256  # Fit this turn and another full camera window.
        for frame in range(20):
            fx.camera(frame / 2)
        fx.session.user("Identify the object", respond=True)
        self.assertEqual(len(fx.last_camera().times), 10)
        fx.complete()
        self.assertEqual(fx.chat.history[-2].token_ids.tolist(), [[60, *([61] * 8 * 8)]])

    def test_unfittable_camera_answers_on_the_prepared_audio_prefix(self):
        fx = SessionFixture(["answer"])
        fx.chat.token_budget = 18
        fx.camera(0)
        fx.mic(1)
        fx.camera(.5)
        events = fx.mic(2, 2)
        self.assertEqual([event["type"] for event in events], ["decision", "media_budget", "start"])
        self.assertEqual(events[1]["action"], "omitted")
        self.assertTrue(all(block.camera is None for block in fx.chat.history))

    def test_fast_speech_seals_the_previous_turn_once(self):
        fx = SessionFixture(["answer"])
        fx.camera(0.)
        fx.camera(.5)
        fx.session.user("Earlier", respond=True)
        fx.session.tick()
        fx.session.acknowledge(fx.session.reply.number, 1)
        fx.session.tick()
        self.assertEqual(fx.session.acknowledge(fx.session.reply.number, 20)[-1]["type"], "end")
        self.assertTrue(fx.session.ready())
        with patch.object(fx.chat, "_camera_history", wraps=fx.chat._camera_history) as seal:
            fx.mic(1, 2)
            seal.assert_not_called()
            fx.session.tick()
            seal.assert_called_once()
        self.assertIsNone(fx.session._idle_history)
        self.assertTrue(all(block.camera is None for block in fx.chat.history))

    def test_automatic_and_explicit_audio_use_frames_before_question_onset(self):
        for automatic in (False, True):
            with self.subTest(automatic=automatic):
                fixture = SessionFixture(["answer"])
                fixture.camera(0.)
                fixture.mic(0, 6)
                fixture.camera(.96)
                fixture.mic(0, 6)
                fixture.mic(1)
                if automatic:
                    events = fixture.mic(2, 2)
                else:
                    wave = np.zeros(1600, dtype=np.float32)
                    events = fixture.session.user(audio=wave, sampling_rate=16000, respond=True)
                self.assertEqual(events[-1]["type"], "start")
                self.assertEqual(fixture.last_camera().times, (.48,))

    def test_early_arrivals_do_not_advance_future_capture_slots(self):
        fixture = SessionFixture()
        for when in (0., .48, .90, .99, 1.46, 1.9, 2.0):
            fixture.camera(when)
            fixture.mic(0)
        retained = [(frame.start, frame.sample) for frame in fixture.session._camera_frames]
        samples = fixture.session.timing.frame_samples
        self.assertEqual(retained, [(0, samples), (3 * samples, 4 * samples)])
        self.assertEqual(fixture.session._first_camera.sample, 6 * samples)

    def test_typed_question_uses_camera_without_microphone(self):
        fx = SessionFixture()
        for when in (0, .44, .5, 1.):
            fx.camera(when)
        fx.session.user("What do you see?", respond=True)
        block = fx.last_camera()
        self.assertEqual(block.text, "What do you see?")
        self.assertIsNone(block.audio)
        self.assertEqual(block.times, (0.,))

    def test_same_sample_captures_keep_earlier_pairs_in_the_audio_window(self):
        fx = SessionFixture(["answer"])
        fx.camera(0.)
        fx.mic(0, 4)
        for when in (.5, 1., 1.5):
            fx.camera(when)
        fx.mic(1)
        fx.mic(2, 2)
        self.assertEqual(fx.last_camera().times, (.32, .64))

    def test_current_camera_window_respects_configured_max_frames(self):
        for configured, captured in ((3, 5), (66, 75)):
            with self.subTest(configured=configured):
                fx = SessionFixture(max_frames=configured)
                fx.chat.token_budget = 512
                for index in range(captured):
                    fx.camera(index / 2)
                fx.session.user("What do you see?", respond=True)
                self.assertEqual(len(fx.last_camera().times), configured // 2)

    def test_current_camera_evicts_oldest_turn_before_thinning(self):
        fx = SessionFixture()
        fx.session.user("Earlier turn", respond=True)
        fx.complete()
        earlier = fx.chat.history
        for when in (0, .5, 1., 1.5):
            fx.camera(when)
        fx.chat.token_budget = 30
        events = fx.session.user("What is that?", respond=True)
        self.assertEqual(len(fx.last_camera().times), 2)
        self.assertEqual(events[0]["dropped_turns"], 1)
        self.assertEqual(fx.chat.history[0], earlier[0])

    def test_frame_selection_works_before_and_after_ffmpeg_renamed_its_option(self):
        from edgeinstant.hf import video_media

        for help_text, option in (("-vsync  set video sync method\n", "-vsync"),
                                  ("-vsync  deprecated\n-fps_mode[:<spec>]  set framerate mode\n", "-fps_mode")):
            video_media._keep_every_frame.cache_clear()
            with patch.object(video_media.subprocess, "run", return_value=SimpleNamespace(stdout=help_text)):
                self.assertEqual(video_media._keep_every_frame("ffmpeg"), (option, "passthrough"))
        video_media._keep_every_frame.cache_clear()

    def test_idle_eviction_reserves_the_next_plain_or_camera_turn(self):
        for camera in (False, True):
            with self.subTest(camera=camera):
                fx = SessionFixture(["answer"], camera=camera)
                fx.session.user("Oldest", respond=True)
                fx.complete()
                if camera:
                    fx.camera(0.)
                    fx.camera(.5)
                fx.session.user("Latest", respond=True)
                fx.session.tick()
                fx.session.acknowledge(fx.session.reply.number, 1)
                fx.session.tick()
                fx.chat.token_budget = 19 if not camera else 27
                fx.chat.backend.replay_history = replay = Mock(wraps=fx.chat.backend.replay_history)
                self.assertEqual(fx.session.acknowledge(fx.session.reply.number, 20)[-1]["type"], "end")
                replay.assert_not_called()
                events = fx.session.tick()
                self.assertEqual(events[-1]["type"], "history_compacted")
                self.assertEqual(events[-1]["dropped_turns"], 1)
                replay.assert_called_once()
                self.assertIsNone(fx.session._idle_history)

    def _pending_camera_eviction(self):
        fx = SessionFixture()
        fx.session.user("Earlier", respond=True)
        fx.complete()
        for frame in range(20):
            fx.camera(frame / 2)
        fx.session.user("What is that?", respond=True)
        fx.session.tick()
        fx.session.acknowledge(fx.session.reply.number, 1)
        fx.session.tick()
        fx.chat.token_budget = 161  # system + 8 retained pairs + reply + next full turn
        fx.session.acknowledge(fx.session.reply.number, 20)
        fx.prefills.clear()
        return fx

    def test_trim_and_eviction_prefill_the_final_history_once(self):
        fx = self._pending_camera_eviction()
        self.assertEqual(fx.session.tick()[0]["dropped_turns"], 1)
        self.assertEqual([b.token_ids[0, 0] for b in fx.prefills], [13, 60, 7])
        self.assertEqual(fx.chat.history[-2].length, 65)
        self.assertEqual(fx.chat.backend.length, 70)
        self.assertEqual(fx.chat.snapshot().turn_ends, ((3, 70),))

    def test_failed_eviction_preserves_the_untrimmed_camera_turn(self):
        fx = self._pending_camera_eviction()
        before = fx.chat.snapshot()
        with patch.object(fx.chat.backend, "replay_history", side_effect=RuntimeError("failed replay")):
            with self.assertRaisesRegex(RuntimeError, "failed replay"):
                fx.session._compact_idle_history()
        self.assertEqual(fx.chat.snapshot(), before)

    def test_camera_checkpoint_expires_if_history_changes_after_playback(self):
        fx = SessionFixture()
        fx.chat.token_budget = 256
        fx.camera(0.)
        fx.camera(.5)
        fx.session.user("First", respond=True)
        fx.complete()
        fx.session.stop_camera()
        fx.session.user("Next", respond=True)
        fx.complete()
        for frame in range(20):
            fx.camera(1 + frame / 2)
        fx.session.user("Last", respond=True)
        fx.session.tick()
        fx.session.acknowledge(fx.session.reply.number, 1)
        fx.session.tick()
        fx.session.acknowledge(fx.session.reply.number, 20)
        # The caller removes only the first video before the next idle tick.
        self.assertEqual(fx.chat.compact_history(reserve=157), 0)
        before = fx.chat.snapshot()
        with self.assertLogs("edgeinstant.runtime.duplex", level="ERROR"):
            events = fx.session.tick()
        self.assertIn("Snapshot predates", events[0]["message"])
        self.assertTrue(fx.session.failed)
        self.assertEqual(fx.chat.snapshot(), before)

    def test_reclaim_video_in_age_order_before_any_audio_or_picture(self):
        fx = SessionFixture(["answer"] * 4)
        for turn in range(4):
            fx.session.stage_image(fx.image)
            fx.camera(turn)
            fx.mic(1)
            fx.camera(turn + .5)
            fx.mic(2, 2)
            fx.complete()
        chat = fx.chat
        original = chat.history
        chat.token_budget = chat.backend.length + 7
        with patch.object(chat.backend, "replay_history", wraps=chat.backend.replay_history) as replay:
            self.assertEqual(chat.compact_history(reserve=8, margin=(8, 0)), 0)
            replay.assert_called_once_with(list(chat.history), block_tokens=chat.timing.history_block_tokens)
        self.assertEqual(len(chat.history), len(original))
        for i, (user, reply) in enumerate(zip(chat.history[1::2], chat.history[2::2])):
            self.assertIs(reply, original[2*i + 2])
            self.assertIs(user.embeddings, original[2*i + 1].embeddings)
            self.assertIn(62, user.token_ids[0])
            self.assertEqual(61 in user.token_ids[0], i >= 2)
        chat.token_budget = chat.backend.length - 1
        self.assertEqual(chat.compact_history(), 1)
        self.assertIs(chat.history[0], original[0])
        self.assertIs(chat.history[-1], original[-1])
        self.assertEqual(len(chat.history), len(original) - 2)
        self.assertEqual(sum(b.without_video is not None for b in chat.history), 2)
        for block, token in chat._turn_ends:
            self.assertEqual(token, sum(b.length for b in chat.history[:block]))
        self.assertEqual(chat.backend.length, chat._turn_ends[-1][1])

    def test_failed_video_rebuild_leaves_original_turns_intact(self):
        fx = SessionFixture()
        fx.camera(0.)
        fx.camera(.5)
        fx.session.user("Look here", respond=True)
        fx.complete()
        chat = fx.chat
        before = chat.snapshot()
        chat.token_budget = chat.backend.length - 1
        with patch.object(chat.backend, "replay_history", side_effect=RuntimeError("replay failed")):
            with self.assertRaisesRegex(RuntimeError, "replay failed"):
                chat.compact_history()
        self.assertEqual(chat.snapshot(), before)

    def test_late_history_slice_failure_restores_the_whole_prefix(self):
        fx = SessionFixture()
        for text in ("Oldest", "Latest"):
            fx.session.user(text, respond=True)
            fx.complete()
        chat = fx.chat
        before = chat.snapshot()

        def fail(blocks, *, block_tokens):
            chat.backend.prefill(blocks[0])
            yield
            raise RuntimeError("second slice")

        chat.backend.replay_history = fail
        chat.token_budget = chat.backend.length - 1
        steps = chat.compact_history_steps()
        next(steps)
        self.assertEqual(chat.history, before.records)
        with self.assertRaisesRegex(RuntimeError, "second slice"):
            next(steps)
        self.assertEqual(chat.snapshot(), before)

    def test_camera_reply_reserves_room_for_the_final_playback_closer(self):
        fx = SessionFixture()
        fx.camera(0.)
        fx.camera(.5)
        fx.session.max_new_tokens = 2
        fx.chat.token_budget = 16
        backend = fx.chat.backend
        prefill = backend.prefill

        def bounded(block, **options):
            if backend.length + block.length > fx.chat.token_budget:
                raise ValueError("Physical KV capacity exceeded")
            return prefill(block, **options)

        backend.prefill = bounded
        fx.session.user("Describe it", respond=True)
        self.assertTrue(fx.last_camera().times)
        fx.chat._append(backend.tokens([14, 15]))
        self.assertEqual(fx.complete()[-1]["type"], "end")
        self.assertFalse(fx.session.failed)

    def test_playback_budget_never_replays_history(self):
        for camera in (False, True):
            with self.subTest(camera=camera):
                fx = SessionFixture(["yield"], camera=camera)
                if camera:
                    fx.camera(0.)
                    fx.camera(.5)
                fx.session.user("What is that?", respond=True)
                fx.session.tick()
                fx.session.acknowledge(fx.session.reply.number, 1)
                live = fx.chat.history
                fx.chat.token_budget = max(14, fx.chat.backend.length + 1)
                with patch.object(fx.chat, "compact_history_steps", side_effect=AssertionError("Budget replay during playback")):
                    events = fx.mic(4, 2, playing=True)
                    if fx.session._candidate is not None:
                        events.extend(fx.session.tick())
                events = [event for event in events if event["type"] != "audio"]
                expected = ["decision", "stop_requested"]
                self.assertEqual([e["type"] for e in events], expected)
                self.assertEqual(next(e["action"] for e in events if e["type"] == "decision"), "yield")
                self.assertEqual(tuple(map(id, fx.chat.history)), tuple(map(id, live)))
                self.assertFalse(fx.session.failed)
                fx.chat.token_budget = 128
                self.assertEqual(fx.session.confirm_stop(fx.session.reply.number, 1)[0]["type"], "stop")
                self.assertIsNone(fx.session.reply)
                if camera:
                    self.assertIsNotNone(fx.session._onset)
                    self.assertTrue(fx.session.ready())
                    fx.session.tick()
                    self.assertTrue(all(block.camera is None for block in fx.chat.history))

    def test_camera_resize_grid_is_independent_of_window_padding(self):
        from transformers import Qwen3VLVideoProcessor
        from edgeinstant.hf.video_media import VIDEO_MIN_PIXELS, video_inputs

        processor = Qwen3VLVideoProcessor()
        frames = np.zeros((8, 275, 534, 3), dtype=np.uint8)
        metadata = {"fps": 2, "duration": 4.}
        first = video_inputs(processor, frames[:3], metadata, 147456, VIDEO_MIN_PIXELS, pad_frames=True)
        whole = video_inputs(processor, frames, metadata, 147456, VIDEO_MIN_PIXELS, pad_frames=True)
        first_shape, whole_shape = first["video_grid_thw"][0, 1:], whole["video_grid_thw"][0, 1:]
        self.assertTrue(torch.equal(first_shape, whole_shape))
        rows = int(first_shape.prod())
        self.assertTrue(torch.equal(first["pixel_values_videos"][:rows], whole["pixel_values_videos"][:rows]))
