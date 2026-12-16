"""Acoustic clock, bounded state and calibrated decision behavior."""

from unittest import TestCase

import numpy as np

from edgeinstant.runtime.decision import choose_action
from edgeinstant.runtime.detection import StateReading, TurnDetector
from edgeinstant.runtime.timing import RuntimeSettings
from tests.runtime.support import timing


class TurnDetection(TestCase):
    def test_observations_follow_frames_and_consume_playback_ack(self):
        spec = timing(state_frames=2, piece_frames=2, ring_capacity=4)
        states = iter((
            StateReading((.6, .2, .1, .05, .05, 0.), 0., 0.),
            StateReading((.4, .2, .2, .1, .1, 0.), 0., 0.),
            StateReading((.1, .7, .1, 0., .1, 0.), 0., 0.),
        ))
        calls = []

        def read(window, playing, flags, since):
            calls.append((window.copy(), playing, flags, since))
            return next(states)

        detector = TurnDetector(read, spec, RuntimeSettings(8, .5, 3, 3, 42, 896, 3), since_playing=51)
        a = detector.feed(np.ones(spec.frame_samples), False)
        detector.acknowledge()
        b = detector.feed(np.full(spec.frame_samples, 2.), None)
        c = detector.feed(np.full(spec.frame_samples, 3.), None)
        self.assertEqual((a.frame, b.frame, c.frame), (0, 1, 2))
        self.assertEqual((a.silence, b.silence, c.silence), (1, 2, 0))
        self.assertTrue(b.audible)
        self.assertFalse(c.audible)
        self.assertEqual(c.since_play, 1)
        self.assertEqual(len(c.recent), 2)
        self.assertAlmostEqual(b.held(playing=False), .6)
        np.testing.assert_array_equal(calls[0][0], np.repeat([0., 1.], spec.frame_samples))
        np.testing.assert_array_equal(calls[2][0], np.repeat([2., 3.], spec.frame_samples))
        self.assertEqual([entry[1:] for entry in calls], [
            (False, (0, 0), 0), (True, (0, 1), 51), (False, (1, 0), 1),
        ])

    def test_one_frame_over_the_playback_trigger_asks_the_head(self):
        spec = timing(state_frames=2, piece_frames=2, ring_capacity=4)
        states = iter((
            StateReading((.9, 0., .1, 0., .1, 0.), 0., 0.),
            StateReading((.1, 0., .1, 0., .8, 0.), 0., 0.),
        ))
        detector = TurnDetector(lambda *_: next(states), spec, RuntimeSettings(8, .5, 3, 3, 42, 896, 1),
                                since_playing=51)
        detector.feed(np.ones(spec.frame_samples), True)
        observation = detector.feed(np.ones(spec.frame_samples), True)
        # During playback the current frame alone counts; at rest both frames must agree.
        self.assertAlmostEqual(observation.held(playing=True), .8)
        self.assertAlmostEqual(observation.held(playing=False),
                               min(observation.recent[1].endpoint, observation.current.endpoint))

    def test_answer_floor_only_demotes_a_winning_idle_answer(self):
        p = (.50, .30, .20)
        self.assertEqual(choose_action(p, playing=False, minimum_answer=.51), "listen")
        self.assertEqual(choose_action(p, playing=False, minimum_answer=.50), "answer")
        self.assertEqual(choose_action(p, playing=True, minimum_answer=.90), "yield")
        self.assertEqual(choose_action((.35, .25, .40), playing=False, minimum_answer=.90), "ignore")
