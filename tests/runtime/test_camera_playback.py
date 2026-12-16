"""Live camera work yields to audio output and retains the incoming time base."""

from unittest import TestCase

from tests.runtime.test_camera_session import SessionFixture


class CameraPlaybackTests(TestCase):
    def test_a_typed_followup_uses_the_pending_frame_after_final_ack(self):
        fx = SessionFixture()
        fx.camera(0.)
        fx.session.user("Describe it", respond=True)
        fx.session.tick()
        fx.session.acknowledge(fx.session.reply.number, 10)
        fx.camera(.5)
        fx.session.tick()
        fx.session.acknowledge(fx.session.reply.number, 20)
        self.assertTrue(fx.session._pending_camera)

        fx.session.user("What is visible now?", respond=True)
        self.assertFalse(fx.session._pending_camera)
        self.assertEqual(fx.last_camera().times, (0.,))

    def test_camera_waits_until_the_playback_buffer_is_full(self):
        fx = SessionFixture()
        fx.session.user("Talk to me", respond=True)
        voice = fx.session.reply.voice

        def pcm():
            start = voice.emitted
            voice.emitted += voice.samples_per_frame
            return True, {"sample_start": start, "sample_end": voice.emitted}

        voice.advance_stage = pcm
        fx.camera(0.)
        self.assertEqual(len(fx.session._camera_frames), 0)
        for _ in range(fx.session.timing.voice_lead_frames):
            self.assertEqual([event["type"] for event in fx.session.tick()], ["audio"])
            self.assertEqual(len(fx.session._camera_frames), 0)
        self.assertTrue(fx.session.ready())
        self.assertEqual(fx.session.tick(), [])
        self.assertFalse(fx.session._camera_frames)
        self.assertEqual(fx.session._first_camera.sample, 0)
        fx.camera(.5)
        self.assertEqual(fx.session.tick(), [])
        self.assertEqual(len(fx.session._camera_frames), 1)
        self.assertFalse(fx.session.ready())

    def test_yield_is_serviced_before_queued_camera(self):
        fx = SessionFixture(["yield"])
        fx.session.user("Talk to me", respond=True)
        turn = fx.session.reply.number
        self.assertEqual(fx.session.tick()[0]["type"], "audio")
        fx.session.acknowledge(turn, 1)
        fx.camera(0.)
        self.assertEqual(fx.session.tick()[0]["type"], "audio")
        events = fx.mic(4, 2, playing=True)
        self.assertEqual([event["type"] for event in events], ["decision", "stop_requested"])
        self.assertEqual(events[0]["action"], "yield")
        self.assertFalse(fx.session._camera_frames)

    def test_camera_waits_for_rebuild_without_delaying_the_microphone(self):
        fx = SessionFixture()
        fx.session.user("Oldest", respond=True)
        fx.complete()
        fx.session.user("Latest", respond=True)
        fx.session.tick()
        fx.session.acknowledge(2, 1)
        fx.session.tick()
        fx.chat.token_budget = 27
        fx.session.acknowledge(2, 20)

        def replay(blocks, *, block_tokens):
            for block in blocks:
                fx.chat.backend.prefill(block)
                yield

        fx.chat.backend.replay_history = replay
        before = fx.chat.history
        self.assertEqual(fx.session.tick(), [])
        for offset in (0., .5, 1.):
            fx.camera(offset)
            fx.mic(1)
            self.assertTrue(fx.session.ready())
        self.assertEqual(len([e for e in fx.events if e["type"] == "state"]), 3)
        self.assertFalse(fx.session._camera_frames)
        self.assertEqual(fx.chat.history, before)
        while fx.session.ready():
            fx.session.tick()
        self.assertEqual(fx.chat.backend.length, sum(b.length for b in fx.chat.history))
        self.assertEqual([e["dropped_turns"] for e in fx.events if e["type"] == "history_compacted"], [1])
        fx.camera(1.5)
        width = fx.session.timing.frame_samples
        self.assertEqual([(v.start, v.sample) for v in fx.session._camera_frames],
                         [(0, width), (2 * width, 3 * width)])

    def test_pending_camera_keeps_the_latest_eligible_capture_and_mic_sample(self):
        fx = SessionFixture()
        fx.session.user("Talk to me", respond=True)
        fx.camera(0.)
        fx.mic(0, 2)
        fx.camera(.44)
        fx.camera(.5)
        fx.mic(0, 3)
        self.assertEqual(len(fx.session._camera_frames), 0)
        # The fixture's Talker finishes after emitting two frames.
        for _ in range(2):
            self.assertEqual([event["type"] for event in fx.session.tick()], ["audio"])
        self.assertTrue(fx.session.ready())
        self.assertEqual(fx.session.tick(), [])
        self.assertFalse(fx.session._camera_frames)
        self.assertEqual(fx.session._first_camera.sample, 2 * fx.session.timing.frame_samples)
