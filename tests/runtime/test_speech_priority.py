"""Check model priority while an active reply runs low on queued audio."""

from threading import Event, Thread, current_thread
from unittest import TestCase
from unittest.mock import patch

from edgeinstant.runtime.execution import ModelExecutor
from tests.runtime.test_camera_session import SessionFixture


class SpeechPriorityTests(TestCase):
    def test_urgent_playback_only_advances_waiting_realtime_operations(self):
        executor = ModelExecutor()
        running = Event()
        release = Event()
        order = []
        original_wait = executor._gate.wait_for

        def wait_for(predicate):
            waiting[current_thread().name].set()
            return original_wait(predicate)

        def hold():
            running.set()
            release.wait(3)
            order.append("running prefill")

        def prefill():
            with executor.realtime():
                executor.run("prefill", order.append, "queued prefill")

        def voice():
            with executor.realtime(), executor.urgent_playback():
                executor.run("arbitrary voice stage", order.append, "voice")

        def rebuild():
            with executor.realtime():
                executor.rebuild_history(lambda: order.append("history"))

        def background():
            with executor.urgent_playback():
                executor.run("arbitrary voice stage", order.append, "background")

        holder = Thread(target=executor.run, args=("prefill", hold))
        waiters = [Thread(name=fn.__name__, target=fn) for fn in (rebuild, prefill, background, voice)]
        waiting = {thread.name: Event() for thread in (holder, *waiters)}
        with patch.object(executor._gate, "wait_for", side_effect=wait_for):
            try:
                holder.start()
                self.assertTrue(running.wait(3))
                for thread in waiters:
                    thread.start()
                    self.assertTrue(waiting[thread.name].wait(3))
                self.assertEqual(order, [])
            finally:
                release.set()
                for thread in (holder, *waiters):
                    if thread.ident is not None:
                        thread.join(3)
        self.assertEqual(order, ["running prefill", "voice", "queued prefill", "history", "background"])

    def test_only_voice_ticks_after_first_pcm_and_below_the_lead_get_priority(self):
        fx = SessionFixture()
        fx.camera(0.)
        fx.session.user("Talk to me", respond=True)
        voice = fx.session.reply.voice
        voice.sample_rate = 1000
        voice.samples_per_frame = 100
        status = []

        def pcm():
            status.append(getattr(fx.chat.backend.executor._mode, "urgent_playback", False))
            start = voice.emitted
            voice.emitted += voice.samples_per_frame
            return True, {"sample_start": start, "sample_end": voice.emitted}

        settle = fx.session._settle

        def settle_without_priority():
            self.assertFalse(getattr(fx.chat.backend.executor._mode, "urgent_playback", False))
            settle()

        voice.advance_stage = pcm
        fx.session._settle = settle_without_priority
        for _ in range(4):
            self.assertEqual([event["type"] for event in fx.session.tick()], ["audio"])
        self.assertEqual(status, [False, True, True, False])
        fx.session.acknowledge(fx.session.reply.number, 200)
        self.assertEqual([event["type"] for event in fx.session.tick()], ["audio"])
        self.assertEqual(status, [False, True, True, False, True])
