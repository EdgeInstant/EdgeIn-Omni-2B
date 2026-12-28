"""Realtime work gets the next operation and unplayed explicit turns roll back."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event, Thread, get_ident
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from edgeinstant.runtime import Conversation, DuplexSession, MicrophoneRing, PreparedInput, Transport
from edgeinstant.runtime.conversation import AudioPiece, StillImage
from edgeinstant.runtime.cuda_execution import cuda_executor
from edgeinstant.runtime.detection import StateReading, TurnDetector
from edgeinstant.runtime.execution import AcousticExecutor, ModelExecutor
from edgeinstant.runtime.policy import Action
from edgeinstant.runtime.timing import RuntimeSettings
from tests.runtime.support import LIMITS, timing as fixture_timing
from tests.runtime.test_media_retention import Backend


class SchedulingTests(unittest.TestCase):
    def test_missing_duplex_settings_fail_instead_of_using_code_defaults(self):
        from edgeinstant.hf.configuration_edgeinstant import EdgeInstantConfig

        config = EdgeInstantConfig(duplex_config={"runtime": {"max_new_tokens": 13}})
        with self.assertRaises(TypeError):
            RuntimeSettings(**config.duplex_config["runtime"])
        self.assertNotIn("limits", config.duplex_config)

    def test_library_load_preserves_process_cuda_settings(self):
        import torch
        from edgeinstant.runtime.hf import load_release
        from edgeinstant.runtime.quantized import load_packed_bundle

        stream = SimpleNamespace(device=torch.device("cuda:0"), synchronize=lambda: None)
        with (
            patch.dict("os.environ", {}, clear=True),
            patch("torch.cuda.device_count", return_value=1),
            patch("torch.cuda.memory_reserved", return_value=0),
            patch("torch.cuda.default_stream", return_value=stream),
            patch.object(ModelExecutor, "run", return_value=(None, None)),
            patch("edgeinstant.runtime.cuda_execution.allocator_settings") as allocator,
            patch("torch.backends.cuda.enable_cudnn_sdp") as attention,
        ):
            load_release(".", device="cuda:0")
            load_packed_bundle(".", device="cuda:0")
            allocator.assert_not_called()
            attention.assert_not_called()

    def test_default_cuda_path_resolves_on_the_installed_torch(self):
        # No mocks: every private torch entry point on the default CUDA path must exist in this torch.
        import torch
        from edgeinstant.runtime.cuda_execution import allocator_settings

        self.assertTrue(callable(allocator_settings()))
        for name in ("_scaled_dot_product_flash_attention", "_scaled_dot_product_efficient_attention",
                     "_scaled_dot_product_attention_math"):
            self.assertTrue(hasattr(torch.ops.aten, name), name)
        self.assertIn("enable_gqa", str(torch.ops.aten._scaled_dot_product_attention_math.default._schema))

    def test_a_package_older_than_the_runtime_is_named_as_such(self):
        import json
        from tempfile import TemporaryDirectory
        from edgeinstant.runtime import loader

        with TemporaryDirectory() as directory:
            runtime = {"max_new_tokens": 320, "silence_probability": .5, "onset_frames": 3, "decision_interval": 3,
                       "seed": 42, "max_speech_tokens": 896}
            decision = {"architecture": {}, "weights": "decision.safetensors", "trigger": .55, "minimum_answer": .548}
            config = Path(directory) / "config.json"
            config.write_text(json.dumps({"duplex_config": {"runtime": runtime, "decision": decision}}))
            with self.assertRaisesRegex(ValueError, r"older than this runtime.*runtime has no playback_interval.*"
                                                    r"decision has no playback_trigger.*released with this version"):
                loader.load(directory, "cpu")
            config.write_text(json.dumps({"duplex_config": {
                "runtime": {**runtime, "playback_interval": 1, "tool_timeout_seconds": 15},
                "decision": {**decision, "playback_trigger": .7}}}))
            with self.assertRaisesRegex(ValueError, "not built for this runtime.*unknown tool_timeout_seconds"):
                loader.load(directory, "cpu")

    def test_load_defaults_to_cuda_when_available(self):
        import warnings
        from edgeinstant.runtime import loader

        for available, device in ((True, "cuda:0"), (False, "cpu")):
            with (
                self.subTest(available=available),
                patch("torch.cuda.is_available", return_value=available),
                patch.object(loader, "load_release", side_effect=StopIteration) as release, patch.object(loader, "check_package"),
                patch.object(loader, "bf16_kernels", return_value=None),
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always")
                with self.assertRaises(StopIteration):
                    loader.load("/no/package")
                self.assertEqual(release.call_args.kwargs["device"], device)
                self.assertEqual([str(w.message) for w in caught],
                                 [] if available else ["CUDA unavailable. Using CPU. Real-time audio may be slow."])
                # The warning names the caller's line, not the loader's.
                self.assertTrue(all(w.filename == __file__ for w in caught))
        with (
            patch("torch.cuda.is_available") as probe,
            patch.object(loader, "load_release", side_effect=StopIteration) as release, patch.object(loader, "check_package"),
        ):
            steps = []
            with self.assertRaises(StopIteration):
                loader.load("/no/package", "cpu", progress=steps.append)
            probe.assert_not_called()
            self.assertEqual(steps, ["Loading the model on cpu"])
            self.assertEqual(release.call_args.kwargs["device"], "cpu")

    def test_plain_projections_fuse_without_changing_their_results(self):
        import torch
        from edgeinstant.runtime._cuda_linear import FusedProjection

        for bias in (False, True):
            layers = [torch.nn.Linear(1024, width, bias=bias) for width in (300, 500, 400)]
            x = torch.randn(2, 1024)
            expected = [layer(x) for layer in layers]
            fused = FusedProjection(layers)
            self.assertEqual(len(fused.parts), 1)
            torch.testing.assert_close(fused(x), torch.cat(expected, dim=-1))
            for layer, value in zip(layers, expected):
                torch.testing.assert_close(layer(x), value)
                self.assertEqual(layer.weight.untyped_storage().data_ptr(), fused.parts[0].weight.untyped_storage().data_ptr())

    def test_joined_projections_are_reused_without_a_copy(self):
        import torch
        from edgeinstant.runtime._cuda_linear import FusedProjection

        layers = [torch.nn.Linear(8, width, bias=False) for width in (3, 5, 2)]
        x = torch.randn(1, 8)
        expected = torch.cat([layer(x) for layer in layers], dim=-1)
        joined = FusedProjection(layers, "cpu").parts[0].weight
        again = FusedProjection(layers).parts[0].weight
        self.assertEqual(joined.data_ptr(), again.data_ptr())
        self.assertEqual(again.shape, (10, 8))
        torch.testing.assert_close(torch.nn.functional.linear(x, again), expected)

    def test_half_stored_layer_computes_in_float32(self):
        import torch
        from edgeinstant.runtime._cuda_linear import HalfStoredLinear

        layer = torch.nn.Linear(16, 4)
        half = HalfStoredLinear(layer)
        x = torch.randn(3, 16)
        self.assertEqual({p.dtype for p in half.parameters()}, {torch.float32})
        self.assertEqual(half.stored.dtype, torch.bfloat16)
        self.assertEqual(half(x).dtype, torch.float32)
        torch.testing.assert_close(half(x), layer(x), atol=.05, rtol=.05)

    def test_grouped_attention_matches_the_stock_kernel_in_any_block_size(self):
        import torch
        from edgeinstant.runtime import _cuda_decoder

        q = torch.randn(8, 40, 16).bfloat16()
        k, v = torch.randn(2, 2, 90, 16).bfloat16().unbind(0)
        mask = torch.ones((40, 90), dtype=torch.bool).tril(50)
        repeat = lambda x: x.float().repeat_interleave(4, dim=0)
        expected = torch.nn.functional.scaled_dot_product_attention(q.float(), repeat(k), repeat(v), mask)
        for cells in (2**20, 90 * 7, 1):
            with patch.object(_cuda_decoder, "ATTENTION_CELLS", cells):
                torch.testing.assert_close(_cuda_decoder.grouped_attention(q, k, v, mask, 16 ** -.5).float(), expected,
                                           atol=.02, rtol=.02)

    def test_the_cache_grows_in_steps_and_keeps_its_rows(self):
        from edgeinstant.runtime import _cuda_cache

        with patch.object(_cuda_cache, "KV_STEP", 4):
            arena = _cuda_cache.KVArena(1, 1, 4, 2, "cpu", limit=10)
            arena.keys.fill_(3)
            arena.values.fill_(5)
            self.assertIs(arena.writable(3, 4), arena)
            grown = arena.writable(4, 5)
            self.assertEqual(grown.keys.shape[2], 8)
            # The last step stops at the decoder's capacity: the kernels size their workspace by it.
            self.assertEqual(grown.writable(8, 9).keys.shape[2], 10)
            self.assertEqual((grown.keys[:, :, :4].unique().tolist(), grown.values[:, :, :4].unique().tolist()), ([3], [5]))

    def test_an_empty_snapshot_holds_no_cache(self):
        import gc
        import weakref
        import torch
        from edgeinstant.runtime._cuda_cache import HybridCache

        cfg = SimpleNamespace(linear_key_head_dim=2, linear_num_key_heads=1, linear_value_head_dim=2, head_dim=2,
                              linear_num_value_heads=1, layer_types=["a", "b"], num_key_value_heads=1, linear_conv_kernel_dim=2)
        cache = HybridCache(cfg, 1, 8, "cpu")
        empty, first = cache.snapshot("me", 0, 0), weakref.ref(cache.kv)
        cache.kv.keys.zero_()
        kept = cache.snapshot("me", 4, 4)
        cache.restore(empty)
        cache.kv = cache.kv.writable(0, 2)  # A new branch must not write over what the longer snapshot keeps.
        self.assertIsNot(cache.kv, kept.kv)
        cache.kv.keys.fill_(1)
        self.assertEqual(kept.kv.keys.sum().item(), 0)
        del kept
        gc.collect()
        self.assertIsNone(first())

    def test_a_long_input_is_read_in_blocks_that_cover_it_once(self):
        import torch
        from edgeinstant.runtime import quantized

        calls = []

        class Decoder:
            def append(self, rows, kv, cache, start, cursor, positions, requested=()):
                calls.append((rows[:, 0].tolist(), start, cursor, None if positions is None else positions[0, 0].tolist(), requested))
                return rows, {}

        backend = object.__new__(quantized.CudaBackend)
        backend._decoder, backend._device, backend._length, backend._rotary_cursor = Decoder(), "cpu", 5, 7
        kv = SimpleNamespace(writable=lambda length, end: kv)
        backend._cache = SimpleNamespace(kv=kv)
        backend.model = SimpleNamespace(get_output_embeddings=lambda: lambda x: x)
        rows = torch.arange(10.)[None, :, None]
        with patch.object(quantized, "PREFILL_ROWS", 4):
            step = backend._forward_append(rows, None, set(), True, False, False)
            self.assertEqual([call[:3] for call in calls], [([0, 1, 2, 3], 5, 7), ([4, 5, 6, 7], 9, 11), ([8, 9], 13, 15)])
            self.assertEqual(step.logits.item(), 9)
            calls.clear()
            backend._forward_append(rows, torch.arange(10).expand(3, 1, -1), {8}, True, False, False)
            self.assertEqual([call[3] for call in calls], [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]])
            self.assertEqual([call[4] for call in calls], [(), (), {8}])
            calls.clear()
            backend._forward_append(rows, None, set(), False, True, False)
            self.assertEqual(len(calls), 1)

    def test_state_graphs_are_warmed_largest_first(self):
        executor, seen = AcousticExecutor(ModelExecutor(), lambda batch: seen.append(len(batch)) or [None] * len(batch),
                                          sizes=(1, 2, 4)), []
        executor.warmup("window", (0,))
        self.assertEqual(seen, [4, 2, 1])

    def test_bf16_uses_the_cuda_kernels_and_says_so_when_it_cannot(self):
        import warnings
        import torch
        from edgeinstant.runtime import _cuda_kernels, loader

        with patch.object(_cuda_kernels, "load_kernels", return_value="kernels") as compiled:
            self.assertEqual(loader.bf16_kernels("cuda:0", torch.bfloat16, "cache"), "kernels")
            compiled.assert_called_once_with(torch.device("cuda:0"), "cache")
            self.assertIsNone(loader.bf16_kernels("cpu", torch.bfloat16))
            self.assertIsNone(loader.bf16_kernels("cuda:0", torch.float32))
            compiled.assert_called_once()
        with (
            patch.object(_cuda_kernels, "load_kernels", side_effect=RuntimeError("build failed:\nnvcc not found")),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            self.assertIsNone(loader.bf16_kernels("cuda:0", torch.bfloat16))
        self.assertIn("nvcc not found", str(caught[0].message))

    def test_allocator_settings_fall_back_to_the_pre_2_9_entry_point(self):
        import torch
        from edgeinstant.runtime.cuda_execution import allocator_settings

        with (
            patch.object(torch._C, "_accelerator_setAllocatorSettings", None, create=True),
            patch("torch.cuda.memory._set_allocator_settings", create=True) as older,
        ):
            self.assertIs(allocator_settings(), older)

    def test_attention_is_local_to_the_cuda_worker(self):
        import torch
        from edgeinstant.runtime import cuda_execution

        flags = (torch.backends.cuda.flash_sdp_enabled, torch.backends.cuda.mem_efficient_sdp_enabled,
                 torch.backends.cuda.math_sdp_enabled, torch.backends.cuda.cudnn_sdp_enabled)
        original = [flag() for flag in flags]
        x = torch.ones((1, 1, 2, 8))
        sdpa = torch.nn.functional.scaled_dot_product_attention
        entered, release = Event(), Event()

        def forward():
            entered.set()
            release.wait(timeout=5)
            return sdpa(x, x, x)

        worker = cuda_execution._CudaStream(None)
        with (
            worker.thread,
            patch("torch.cuda.stream", return_value=nullcontext()),
            patch.object(cuda_execution, "attention", return_value=x) as local_attention,
        ):
            pending = worker.thread.submit(worker._run, forward, (), {})
            try:
                self.assertTrue(entered.wait(timeout=5))
                self.assertEqual([flag() for flag in flags], original)
                sdpa(x, x, x)
                local_attention.assert_not_called()
            finally:
                release.set()
            self.assertIs(pending.result(timeout=5), x)
            local_attention.assert_called_once()
            self.assertEqual([flag() for flag in flags], original)

    def test_packed_worker_intercepts_only_stock_attention(self):
        import torch
        from edgeinstant.runtime import cuda_execution, quantized

        def forward(x):
            return torch.nn.functional.scaled_dot_product_attention(x, x, x)

        x = torch.ones(1, 1, 2, 8)
        audio = SimpleNamespace(forward=forward)
        vision = SimpleNamespace(forward=forward)
        model = SimpleNamespace(
            audio_tower=SimpleNamespace(layers=[SimpleNamespace(self_attn=audio)]),
            thinker=SimpleNamespace(model=SimpleNamespace(visual=vision)),
        )
        stream = SimpleNamespace(device=torch.device("cuda:0"), synchronize=lambda: None)
        with (
            patch("torch.cuda.default_stream", return_value=stream),
            patch("torch.cuda.current_stream", return_value=stream),
            patch("torch.cuda.stream", return_value=nullcontext()),
            patch.object(quantized, "_load_package", side_effect=lambda path, executor, *_: executor),
            patch.object(cuda_execution, "attention", return_value=x) as attention,
        ):
            executor = quantized.load_packed_bundle(".")
            executor.run("other", forward, x)
            attention.assert_not_called()
            quantized._bind_media_attention(model)
            for module in (audio, vision):
                self.assertIs(executor.run("media", module.forward, x), x)
            self.assertEqual(attention.call_count, 2)
            executor.run("other", forward, x)
            self.assertEqual(attention.call_count, 2)

    def test_resident_submission_preserves_nested_inference_scope(self):
        import torch

        caller = get_ident()
        with ThreadPoolExecutor(max_workers=1) as device:
            def submit(call, args, kwargs):
                return device.submit(call, *args, **kwargs).result(timeout=3)

            executor = ModelExecutor(submit=submit)

            def nested():
                return get_ident(), torch.is_inference_mode_enabled()

            def model_work():
                return executor.run("nested", nested)

            with executor.realtime():
                worker, inference = executor.run("test", model_work)
            self.assertNotEqual(worker, caller)
            self.assertTrue(inference)
            self.assertEqual(executor.run("second", model_work), (worker, True))

    def test_acoustic_submission_does_not_wait_on_the_callers_stream(self):
        import torch

        primary = SimpleNamespace(device=torch.device("cuda:0"), synchronize=lambda: None)
        acoustic = object()
        with (
            patch("torch.cuda.default_stream", return_value=primary),
            patch("torch.cuda.Stream", return_value=acoustic),
            patch("torch.cuda.stream", side_effect=lambda _: nullcontext()) as use_stream,
            patch("torch.cuda.current_stream") as caller_stream,
        ):
            executor = cuda_executor("cuda:0").state_executor(lambda batch: [get_ident() for _ in batch], sizes=(1, 2, 4, 8))
            features = np.zeros((1, 1, 1))
            worker = executor.read(features, False, (0,), 0)
            self.assertNotEqual(worker, get_ident())
            self.assertEqual(executor.read(features, False, (0,), 0), worker)
        caller_stream.assert_not_called()
        self.assertEqual([call.args for call in use_stream.call_args_list], [(acoustic,), (acoustic,)])

    def test_background_waits_for_device_before_yielding(self):
        steps = []
        executor = ModelExecutor(finish_background=lambda: steps.append("completed"))
        with executor.realtime():
            executor.run("realtime_work", steps.append, "realtime")
            for index in range(2):
                executor.rebuild_history(lambda: steps.append(index))
        executor.run("background_work", steps.append, "submitted")
        self.assertEqual(steps, ["realtime", 0, "completed", 1, "completed", "submitted", "completed"])

    def test_realtime_operation_runs_before_already_waiting_http(self):
        executor = ModelExecutor()
        occupied = Event()
        release = Event()
        frame_queued = Event()
        http_queued = Event()
        order = []

        def hold():
            occupied.set()
            release.wait()

        def http():
            http_queued.set()
            executor.run("http", order.append, "http")

        def frame():
            with executor.realtime():
                frame_queued.set()
                executor.run("state", order.append, "frame")

        threads = [
            Thread(target=executor.run, args=("occupied", hold)),
            Thread(target=http),
            Thread(target=frame),
        ]
        try:
            for thread, ready in zip(threads, (occupied, http_queued, frame_queued), strict=True):
                thread.start()
                self.assertTrue(ready.wait(5))
        finally:
            release.set()
            for thread in threads:
                if thread.ident is not None:
                    thread.join(5)
        self.assertEqual(order, ["frame", "http"])

    def test_disconnected_transport_discards_backlogged_commands(self):
        entered, release = Event(), Event()
        calls = []

        def feed(frame, *, playing):
            calls.append(frame[0])
            entered.set()
            release.wait()
            return []

        session = SimpleNamespace(timing=fixture_timing(), feed=feed, failed=False, ready=lambda: False,
                                  close=lambda: calls.append("closed") or [], realtime_work=ModelExecutor().realtime,
                                  tool_deadline=None)
        transport = Transport(session, input_capacity=1)
        try:
            transport.feed([1])
            self.assertTrue(entered.wait(5))
            transport.feed([2])
            transport.close()
        finally:
            release.set()
            self.assertTrue(transport.join(5))
        self.assertEqual(calls, [1, "closed"])

    def test_disconnect_before_transport_worker_starts(self):
        release, closed = Event(), Event()
        session = SimpleNamespace(timing=fixture_timing(), tool_deadline=None, close=lambda: closed.set() or [],
                                  realtime_work=ModelExecutor().realtime)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(release.wait, 5)
            transport = Transport(session, worker_pool=pool)
            transport.close()
            release.set()
            try:
                self.assertTrue(transport.join(2))
                self.assertTrue(closed.is_set())
            finally:
                transport.close()  # Unblock the pool if the assertion failed.

    def test_transport_pool_reuses_the_worker_after_close(self):
        threads = []
        with ThreadPoolExecutor(max_workers=1) as pool:
            for _ in range(2):
                entered = Event()

                def feed(frame, *, playing):
                    threads.append(get_ident())
                    entered.set()
                    return []

                session = SimpleNamespace(timing=fixture_timing(), feed=feed, failed=False, ready=lambda: False, close=lambda: [],
                                          realtime_work=ModelExecutor().realtime, tool_deadline=None)
                transport = Transport(session, worker_pool=pool)
                try:
                    transport.feed([1])
                    self.assertTrue(entered.wait(5))
                    self.assertFalse(transport.join(timeout=0))
                finally:
                    transport.close()
                    self.assertTrue(transport.join(5))
        self.assertEqual(len(set(threads)), 1)

    def test_pcm_is_published_on_every_tick_and_ack_limits_truncation(self):
        class Voice:
            sample_rate, samples_per_frame = 24000, 1920
            heard_text = ""

            def __init__(self, limit):
                self.limit = limit
                self.emitted = self.played = 0
                self.done = False

            def acknowledge(self, end):
                advance = end > self.played
                self.played = end
                return advance

            def advance_stage(self):
                start = self.emitted
                self.emitted += self.samples_per_frame
                self.done = self.emitted == self.limit
                return True, dict(sample_start=start, sample_end=self.emitted)

        for frame_count in (2, 5, 6):
            backend = Backend()
            backend.executor = ModelExecutor()
            tokenizer = SimpleNamespace(eos_token_id=7, all_special_ids=(7,), convert_tokens_to_ids=lambda _: 7)
            chat = Conversation(backend, SimpleNamespace(reply_end_ids=(7, 6), tokenizer=tokenizer), timing=fixture_timing(), **LIMITS)
            chat.append_user(backend.tokens([10]))
            voice = Voice(frame_count * 1920)
            detector = SimpleNamespace(
                timing=chat.timing, settings=SimpleNamespace(max_new_tokens=8, seed=42),
                ring=MicrophoneRing(chat.timing.ring_capacity, timing=chat.timing), acknowledge=lambda: None,
            )
            session = DuplexSession(chat, detector, None, lambda *args, **kwargs: voice)
            session.begin_response()
            for index in range(1, frame_count + 1):
                events = session.tick()
                self.assertEqual([row["sample_end"] for row in events], [1920 * index])
            session.acknowledge(1, 399)
            self.assertEqual(session.interrupt()[0]["type"], "stop_requested")
            self.assertEqual(session.confirm_stop(1, 399)[0]["played_samples"], 399)
            self.assertEqual(chat.history, ())

    def test_acoustic_batches_return_only_the_callers_own_reading(self):
        calls = []
        started, release, queued = Event(), Event(), Event()

        def forward(batch):
            calls.append(tuple(int(window[0]) for window, *_ in batch))
            if len(calls) == 1:
                started.set()
                if not release.wait(5):
                    raise TimeoutError("Test did not release the acoustic stream")
            return [window[0] + since for window, _, _, since in batch]

        class Pending(list):
            def append(self, item):
                super().append(item)
                if len(self) == 3:
                    queued.set()

        executor = AcousticExecutor(ModelExecutor(), forward, sizes=(1, 2, 4, 8))
        executor._waiting = Pending()

        def observe(index):
            return executor.read(np.array([index + 10]), False, (), index)

        with ThreadPoolExecutor(max_workers=4) as pool:
            first = pool.submit(executor.read, np.array([0]), False, (), 0)
            try:
                self.assertTrue(started.wait(2))
                self.assertEqual(calls, [(0,)])
                pending = [pool.submit(observe, index) for index in range(3)]
                self.assertTrue(queued.wait(2))
            finally:
                release.set()
            self.assertEqual(first.result(timeout=2), 0)
            self.assertEqual([item.result(timeout=2) for item in pending], [10, 12, 14])
        members = calls[-1]
        self.assertEqual(len(members), 4)
        self.assertEqual(set(members), {10, 11, 12})

    def test_delayed_candidate_cannot_read_past_its_observation(self):
        timing = fixture_timing(ring_capacity=12, state_frames=2, piece_frames=8)
        states = iter((1, 2, 2, *([5] * 7)))

        def read(*_args):
            state = next(states)
            return StateReading(tuple(float(state == index) for index in range(6)), 0., 0.)

        def encode(wave, rate):
            return AudioPiece(1, np.array([[wave[0], wave[-1]]]))

        chat = SimpleNamespace(
            encode_audio=encode, audio_suffix=lambda _: {"input_ids": np.zeros((1, 1))},
            processor=SimpleNamespace(state_prefix_ids=(1,)), reply_closer_tokens=2, token_budget=100, media_budget_bytes=1_000_000,
            backend=SimpleNamespace(executor=ModelExecutor()),
        )
        detector = TurnDetector(read, timing, RuntimeSettings(8, .5, 3, 3, 42, 896, 3), since_playing=50)
        policy = SimpleNamespace(trigger=.5, playback_trigger=.5)
        session = DuplexSession(chat, detector, policy, None)
        frame = np.zeros(timing.frame_samples, dtype=np.float32)
        for _ in range(3):
            self.assertEqual(session.feed(frame), [])
        self.assertTrue(session.ready())
        for _ in range(7):
            self.assertEqual(session.feed(frame), [])
        self.assertEqual(detector.ring.first, 8)
        self.assertEqual(session.tick(), [])
        self.assertFalse(session.ready())
        self.assertFalse(session.failed)

    def test_playback_candidate_runs_once_the_configured_lead_is_buffered(self):
        timing = fixture_timing()
        backend = Backend()
        backend.executor = ModelExecutor()
        tokenizer = SimpleNamespace(eos_token_id=7, all_special_ids=(7,), convert_tokens_to_ids=lambda _: 7)
        chat = Conversation(backend, SimpleNamespace(reply_end_ids=(7, 6), tokenizer=tokenizer),
                            timing=timing, **LIMITS)
        lead_samples = timing.playback_decision_lead_ms * 24
        voice = SimpleNamespace(done=False, emitted=3840 + lead_samples - 1, played=3840, sample_rate=24000,
                                samples_per_frame=1920)
        interrupt = StateReading((0., 0., 0., 0., 1., 0.), 0., 0.)
        detector = TurnDetector(lambda *_: interrupt, timing, RuntimeSettings(8, .5, 3, 3, 42, 896, 3),
                                since_playing=50)
        session = DuplexSession(chat, detector, SimpleNamespace(trigger=.55, playback_trigger=.55), lambda *_a, **_kw: voice)
        chat.append_user(backend.tokens([10]))
        session.begin_response()
        voice.advance_stage = lambda: (True, None)
        session._prepare_candidate = lambda *_a, **_kw: (None, SimpleNamespace(suffix=None))
        session.decision.evaluate = lambda *_a, **_kw: Action("yield", (1., 0., 0.))
        speech = np.ones(session.timing.frame_samples, dtype=np.float32) * .1
        session.feed(speech, playing=True)
        session.feed(speech, playing=True)
        self.assertEqual(session.tick(), [])
        voice.emitted += 1
        self.assertLess(voice.emitted - voice.played, session.timing.voice_lead_frames * voice.samples_per_frame)
        events = session.tick()
        self.assertEqual([e["type"] for e in events], ["decision", "stop_requested"])
        self.assertEqual(events[-1]["reason"], "yield")

    def test_idle_speech_keeps_the_idle_trigger_and_interval(self):
        # Distinct values for the two modes, so a mix-up in either direction fails.
        timing = fixture_timing()
        backend = Backend()
        backend.executor = ModelExecutor()
        tokenizer = SimpleNamespace(eos_token_id=7, all_special_ids=(7,), convert_tokens_to_ids=lambda _: 7)
        chat = Conversation(backend, SimpleNamespace(reply_end_ids=(7, 6), tokenizer=tokenizer),
                            timing=timing, **LIMITS)
        speech = StateReading((0., 1., 0., 0., 0., 0.), 0., 0.)
        pause = StateReading((.1, 0., .5, .4, 0., 0.), 0., 0.)  # endpoint 0.6: over 0.55, under 0.7
        readings = iter([speech, speech, pause, pause, pause, pause, pause])
        detector = TurnDetector(lambda *_: next(readings), timing, RuntimeSettings(8, .5, 3, 3, 42, 896, 1),
                                since_playing=50)
        session = DuplexSession(chat, detector, SimpleNamespace(trigger=.55, playback_trigger=.7),
                                lambda *_a, **_kw: None)
        frame = np.zeros(timing.frame_samples, dtype=np.float32)
        for _ in range(4):
            session.feed(frame, playing=False)
        first = session._candidate
        self.assertIsNotNone(first)  # The idle trigger 0.55 applies, not the playback trigger 0.7.
        session._candidate, session._last_decision = None, first[0].frame + 1
        session.feed(frame, playing=False)
        session.feed(frame, playing=False)
        self.assertIsNone(session._candidate)  # Two frames later: the idle interval is 3, not the playback 1.
        session.feed(frame, playing=False)
        self.assertIsNotNone(session._candidate)

    def test_playback_asks_the_head_on_one_frame_and_again_each_frame(self):
        timing = fixture_timing()
        backend = Backend()
        backend.executor = ModelExecutor()
        tokenizer = SimpleNamespace(eos_token_id=7, all_special_ids=(7,), convert_tokens_to_ids=lambda _: 7)
        chat = Conversation(backend, SimpleNamespace(reply_end_ids=(7, 6), tokenizer=tokenizer),
                            timing=timing, **LIMITS)
        voice = SimpleNamespace(done=False, emitted=0, played=0, sample_rate=24000, samples_per_frame=1920)
        low, high = StateReading((0., 0., 0., 0., .1, 0.), 0., 0.), StateReading((0., 0., 0., 0., .8, 0.), 0., 0.)
        readings = iter([low, high, high, StateReading((0., 0., 0., 0., .6, 0.), 0., 0.)])
        detector = TurnDetector(lambda *_: next(readings), timing, RuntimeSettings(8, .5, 3, 3, 42, 896, 1),
                                since_playing=50)
        session = DuplexSession(chat, detector, SimpleNamespace(trigger=.55, playback_trigger=.7),
                                lambda *_a, **_kw: voice)
        chat.append_user(backend.tokens([10]))
        session.begin_response()
        voice.played = 1  # Something has played, so speech goes to the playback decision.
        speech = np.ones(session.timing.frame_samples, dtype=np.float32) * .1
        session.feed(speech, playing=True)
        session.feed(speech, playing=True)
        first = session._candidate
        self.assertIsNotNone(first)  # 0.8 after 0.1: one frame over 0.7 is enough, no two-frame minimum.
        session._last_yield = first[0].frame + 1  # As if the head had just answered continue.
        session._candidate = None
        session.feed(speech, playing=True)
        self.assertIsNotNone(session._candidate)  # The head may be asked again on the very next frame.
        session._last_yield, session._candidate = session._candidate[0].frame + 1, None
        session.feed(speech, playing=True)
        self.assertIsNone(session._candidate)  # 0.6 is under the playback trigger.

    def test_duplex_drains_visible_positions_before_decoding_or_ending_input(self):
        vocabulary = ["<stop>", "<think>", "</think>", "<tool_call>", "</tool_call>",
                      "Checking.", "private", "\n\n", "Done", "lookup", "now.", " "]
        generated = [5, 1, 6, 2, 7, 8, 3, 9, 4, 7, 10]
        remaining = iter(generated)
        actions, spoken = [], []
        tokenizer = SimpleNamespace(
            all_special_ids=(0,),
            convert_tokens_to_ids=lambda tag: vocabulary.index(tag) if tag in vocabulary else None,
            decode=lambda ids, **_: "".join(vocabulary[token] for token in ids),
            encode=lambda *_a, **_kw: [11],
        )

        def decode(token, *, layers):
            actions.append(("decode", token))
            return SimpleNamespace(greedy=lambda: next(remaining))

        def queue(token, _step, _raw):
            self.assertFalse(voice.input_ended)
            actions.append(("queue", token))
            spoken.append(token)
            voice.text = tokenizer.decode(spoken)
            return voice.text

        def end_input():
            actions.append(("end_input", None))
            voice.input_ended = True

        def advance_stage():
            voice.done = voice.input_ended
            return voice.done, None

        voice = SimpleNamespace(done=False, input_ended=False, emitted=0, played=0,
                                sample_rate=24000, samples_per_frame=1920, queue_token=queue,
                                advance_stage=advance_stage, end_input=end_input)
        detector = TurnDetector(lambda *_: None, fixture_timing(),
                                RuntimeSettings(len(generated), .5, 3, 3, 42, 896, 3), since_playing=50)
        chat = SimpleNamespace(backend=SimpleNamespace(executor=ModelExecutor(), length=0),
                               processor=SimpleNamespace(tokenizer=tokenizer), stop_tokens={0}, history=(),
                               waiting_for_reply=True, decode_token=decode,
                               start_reply=lambda: SimpleNamespace(greedy=lambda: next(remaining)),
                               finish_reply=lambda: None, compact_history=lambda **_: 0,
                               current_user_usage=lambda: (0, 0), microphone_reserve=0,
                               reply_closer_tokens=0, media_bytes=0, **LIMITS)
        session = DuplexSession(chat, detector, None, lambda *_a, **_kw: voice)
        self.assertEqual([e["type"] for e in session.begin_response()], ["start"])
        events = []
        for _ in range(2 * len(generated)):
            events.extend(session.tick())
            if session.reply is None:
                break
        self.assertIsNone(session.reply)
        self.assertEqual(events[-1]["type"], "end")
        self.assertEqual([e["text"] for e in events if e["type"] == "text"][-1], "Checking. Done now.")
        self.assertEqual([token for kind, token in actions if kind == "decode"], generated)
        self.assertLess(actions.index(("queue", 8)), actions.index(("decode", 3)))
        self.assertEqual(actions[-3:], [("queue", 11), ("queue", 10), ("end_input", None)])

    def test_ignore_keeps_audio_in_the_next_reply_input(self):
        for during_playback in (False, True):
            with self.subTest(during_playback=during_playback):
                backend = Backend()
                backend.executor = ModelExecutor()
                backend.prepare = lambda inputs, media=None: PreparedInput(inputs["input_ids"])
                processor = SimpleNamespace(
                    reply_end_ids=(7, 6),
                    tokenizer=SimpleNamespace(eos_token_id=7, all_special_ids=(7,), convert_tokens_to_ids=lambda _: 7),
                    audio_pad_id=31,
                    state_prefix_ids=(30,),
                    text_ids=lambda _: (11,),
                    microphone_token_count=lambda *_: 1,
                    microphone_chunk=lambda count, first: {"input_ids": np.array([[30, 31] if first else [31]])},
                    microphone_suffix=lambda _: {"input_ids": np.array([[32, 33]])},
                )
                timing = fixture_timing()
                chat = Conversation(backend, processor, timing=timing, **LIMITS)
                encoded = []

                def encode(wave, rate):
                    encoded.append(wave.copy())
                    return AudioPiece(1, np.array([[wave[0], wave[-1]]]))

                chat.encode_audio = encode
                states = iter((4, 4, 1, 2, 2) if during_playback else (1, 2, 2, 1, 2, 2))

                def read(*_args):
                    state = next(states)
                    return StateReading(tuple(float(state == i) for i in range(6)), 0., 0.)

                detector = TurnDetector(read, timing, RuntimeSettings(8, .5, 3, 3, 42, 896, 3), since_playing=50)
                actions = iter((Action("ignore", (0., 0., 1.)), Action("answer", (1., 0., 0.))))
                policy = SimpleNamespace(layers=(), trigger=.5, playback_trigger=.5,
                                         evaluate=lambda *_args, **_kwargs: next(actions))
                voice = SimpleNamespace(done=True, heard_text="played", emitted=1, played=1)
                recorded = []
                session = DuplexSession(chat, detector, policy, lambda *_args, **_kwargs: voice,
                                        event_sink=recorded.append)
                if during_playback:
                    chat.append_user(backend.tokens([10]))
                    session.begin_response()
                live = chat.history
                existing_reply = session.reply

                def feed(values, playing):
                    events = []
                    for value in values:
                        events.extend(session.feed(np.full(timing.frame_samples, value, dtype=np.float32),
                                                   playing=playing))
                        if session.ready():
                            events.extend(session.tick())
                    return [event for event in events if event["type"] not in ("speech_started", "speech_stopped")]

                first = (1, 2) if during_playback else (1, 2, 3)
                events = feed(first, during_playback)
                self.assertEqual([(event["type"], event.get("action")) for event in events], [("decision", "ignore")])
                self.assertIs(session.reply, existing_reply)
                if during_playback:
                    self.assertEqual([id(block) for block in chat.history], [id(block) for block in live])
                    self.assertEqual(session.interrupt()[0]["type"], "stop")
                else:
                    self.assertEqual([block.token_ids.tolist() for block in chat.history], [[[30, 31]]])

                events = feed((4, 5, 6), False)
                self.assertEqual([event["type"] for event in events], ["decision", "start"])
                reply = [event for event in recorded if event["type"] == "reply_started"][-1]
                self.assertEqual([block.token_ids.tolist() for block in reply["history"][-3:]],
                                 [[[30, 31]], [[31]], [[32, 33]]])
                np.testing.assert_array_equal(np.concatenate(encoded), np.repeat((*first, 4, 5, 6), timing.frame_samples))
                self.assertEqual(len(encoded), 2)

    def idle_session(self, speaking=lambda frame: False, camera=None, piece_tokens=1, **limits):
        """A session with a real microphone path and a decision head that ignores everything it is asked about."""
        import torch

        backend = Backend()
        backend.executor = ModelExecutor()
        backend.embedding_bytes = 4
        backend.prepare = lambda inputs, media=None: PreparedInput(
            inputs["input_ids"], embeddings=None if media is None else media["audio"])
        processor = SimpleNamespace(
            reply_end_ids=(7, 6), audio_pad_id=31, state_prefix_ids=(30,), text_ids=lambda _: (11,),
            tokenizer=SimpleNamespace(eos_token_id=7, all_special_ids=(7,), convert_tokens_to_ids=lambda _: 7),
            microphone_token_count=lambda *_: piece_tokens, camera_reserve=lambda _: (1, 1),
            microphone_chunk=lambda count, first: {"input_ids": np.array([[30] * first + [31] * count])},
            microphone_suffix=lambda _: {"input_ids": np.array([[32, 33]])},
        )
        timing = fixture_timing()
        chat = Conversation(backend, processor, timing=timing, **{**LIMITS, **limits})

        def encode(wave, rate):
            count = max(1, piece_tokens * len(wave) // (timing.piece_frames * timing.frame_samples))
            return AudioPiece(count, torch.full((count, 2), float(wave[-1])), len(wave))

        chat.encode_audio = encode
        frames = iter(range(10**9))

        def read(*_args):
            state = int(speaking(next(frames)))
            return StateReading(tuple(float(state == i) for i in range(6)), 0., 0.)

        policy = SimpleNamespace(layers=(), trigger=.5, playback_trigger=.5,
                                 evaluate=lambda *_args, **_kwargs: Action("ignore", (0., 0., 1.)))
        detector = TurnDetector(read, timing, RuntimeSettings(8, .5, 3, 3, 42, 896, 3), since_playing=50)
        return DuplexSession(chat, detector, policy, lambda *_args, **_kwargs: None, camera=camera), timing

    def listen(self, session, timing, frames, value=0.):
        events, held = [], []
        for _ in range(frames):
            events.extend(session.feed(np.full(timing.frame_samples, value, dtype=np.float32), playing=False))
            while session.ready():
                events.extend(session.tick())
            held.append(sum(piece.count for piece in session._pieces))
        self.assertFalse(session.failed, events[-1:])
        # The cached prefix holds exactly the audio that is still pending.
        if session._prefix is not None:
            self.assertEqual(session._prefix.pieces, len(session._pieces))
        return events, held

    def test_an_open_silent_microphone_never_fills_the_conversation(self):
        session, timing = self.idle_session(piece_tokens=100)
        session.chat.append_user(session.chat.backend.tokens([10]))
        session.chat.start_reply()
        session.chat.finish_reply()
        kept = session.chat.history
        hour = 3600 * 1000 // timing.frame_ms
        events, held = self.listen(session, timing, hour)
        self.assertLessEqual(max(held), 900)
        self.assertEqual(session.chat.history[:len(kept)], kept)
        self.assertFalse([event for event in events if event["type"] in ("error", "history_compacted")])

    def test_a_pause_under_a_minute_keeps_all_of_its_audio(self):
        session, timing = self.idle_session()
        _, held = self.listen(session, timing, 8 * timing.piece_frames)
        self.assertEqual(held[-1], 8)
        self.assertEqual(session._committed_through, 0)

    def test_trimmed_silence_still_covers_the_camera_window(self):
        from edgeinstant.runtime.timing import CameraSettings

        camera = CameraSettings(2, 147456, 33)
        session, timing = self.idle_session(camera=camera)
        self.listen(session, timing, 9 * timing.piece_frames)
        span = sum(piece.samples for piece in session._pieces)
        self.assertGreaterEqual(span, camera.max_frames * timing.sample_rate // camera.fps)
        self.assertEqual(session._committed_through * timing.frame_samples + span,
                         session._encoded_through * timing.frame_samples)

    def test_unanswered_speech_outlasts_silence_and_stays_within_half_the_budget(self):
        # One short remark at the start stays available after several quiet minutes.
        session, timing = self.idle_session(speaking=lambda frame: 4 <= frame < 10, piece_tokens=100)
        _, held = self.listen(session, timing, 30 * timing.piece_frames)
        self.assertGreaterEqual(held[-1], 2900)
        # A television that never stops talking is kept as a sliding window.
        session, timing = self.idle_session(speaking=lambda frame: frame % 20 < 12, piece_tokens=100)
        events, held = self.listen(session, timing, 3600 * 1000 // timing.frame_ms)
        budget = session.chat.token_budget
        self.assertLessEqual(max(held), budget // 2 + 200)
        self.assertGreater(min(held[len(held) // 2:]), budget // 5)
        # After a trim the kept audio is read again in a few large blocks, and no token is lost.
        blocks = [block.length for block in session.chat.history]
        self.assertLess(len(blocks), len(session._pieces) // 2)
        self.assertLessEqual(max(blocks), timing.history_block_tokens)
        self.assertEqual(sum(blocks), 1 + sum(piece.count for piece in session._pieces))
        self.assertFalse([event for event in events if event["type"] in ("error", "history_compacted")])

    def test_text_joins_pending_microphone_without_an_empty_reply(self):
        for staged, explicit, extra in ((False, False, False), (True, False, False),
                                        (False, True, False), (False, False, True),
                                        (True, True, True)):
            with self.subTest(staged=staged, explicit=explicit, extra=extra):
                timing = fixture_timing()
                backend = Backend()
                backend.executor = ModelExecutor()
                backend.prepare = lambda inputs, media=None: PreparedInput(
                    inputs["input_ids"], embeddings=None if media is None else next(iter(media.values())),
                )

                def microphone_suffix(prompt, grid=None):
                    image_ids = [grid.item()] if grid is not None else []
                    return {"input_ids": np.array([[32, *image_ids, len(prompt), 33]])}

                processor = SimpleNamespace(
                    reply_end_ids=(7, 6),
                    tokenizer=SimpleNamespace(eos_token_id=7, all_special_ids=(7,),
                                              convert_tokens_to_ids=lambda _: 7),
                    audio_pad_id=31,
                    state_prefix_ids=(30,),
                    microphone_token_count=lambda *_: 1,
                    microphone_chunk=lambda count, first: {"input_ids": np.array([[30, 31] if first else [31]])},
                    microphone_suffix=microphone_suffix,
                )
                chat = Conversation(backend, processor, timing=timing, **LIMITS)
                chat.encode_audio = lambda wave, rate: AudioPiece(1, np.array([[wave[0], wave[-1]]]))
                chat.encode_image = lambda image: StillImage(image, np.array(image), np.array([[image]]))
                state = StateReading((.9, .02, .02, .02, .02, .02), 0., 0.)
                detector = TurnDetector(lambda *_: state, timing, RuntimeSettings(8, .5, 3, 3, 42, 896, 3),
                                        since_playing=50)
                policy = SimpleNamespace(layers=(), trigger=1., playback_trigger=1.)
                voice = lambda *_args, **_kwargs: SimpleNamespace(heard_text="", played=0, emitted=0)
                session = DuplexSession(chat, detector, policy, voice)
                frame = np.full(timing.frame_samples, .25, dtype=np.float32)
                clip = np.full(timing.frame_samples, .5, dtype=np.float32) if extra else None
                session.feed(frame)
                if staged:
                    self.assertEqual(session.stage_image(40)[0]["type"], "image.accepted")
                self.assertEqual(session.user("Where", audio=clip, image=41 if explicit else None,
                                              sampling_rate=timing.sample_rate, respond=False), [])
                image = [41] if explicit else [40] if staged else []
                expected = [[[30, 31]]] + ([[[31]]] if extra else []) + [[[32, *image, 5, 33]]]
                self.assertEqual([block.token_ids.tolist() for block in chat.history], expected)
                np.testing.assert_array_equal(chat.history[0].embeddings, [[.25, .25]])
                if extra:
                    np.testing.assert_array_equal(chat.history[1].embeddings, [[.5, .5]])
                if image:
                    np.testing.assert_array_equal(chat.history[-1].embeddings, [image])
                self.assertEqual(session.begin_response()[0]["type"], "start")
                self.assertEqual(session.interrupt()[0]["type"], "stop")
                self.assertEqual(chat.history, ())
                self.assertEqual(chat.media_bytes, 0)
                self.assertEqual(session.user("Hi", respond=True)[0]["type"], "start")
                self.assertEqual([block.token_ids.tolist() for block in chat.history],
                                 [[[30, 31]], [[32, *([40] if staged else []), 2, 33]]])
                np.testing.assert_array_equal(chat.history[0].embeddings, [[.25, .25]])

    def test_media_validation_and_model_error_have_different_session_effects(self):
        def reject_image(_image):
            raise ValueError("Unreadable image")

        def fail_prefill(_inputs):
            raise ValueError("Model input tensors are inconsistent")

        backend = Backend()
        backend.executor = ModelExecutor()
        backend.prepare = fail_prefill
        tokenizer = SimpleNamespace(eos_token_id=7, all_special_ids=(7,), convert_tokens_to_ids=lambda _: 7)
        processor = SimpleNamespace(
            reply_end_ids=(7, 6), tokenizer=tokenizer, still_image=reject_image,
            apply_chat_template=lambda _messages: {},
        )
        chat = Conversation(backend, processor, timing=fixture_timing(), **LIMITS)
        detector = SimpleNamespace(
            timing=chat.timing, settings=SimpleNamespace(max_new_tokens=8, seed=42),
            ring=MicrophoneRing(chat.timing.ring_capacity, timing=chat.timing),
        )
        session = DuplexSession(chat, detector, None, None)
        self.assertEqual(session.stage_image(object())[0]["code"], "invalid_input")
        self.assertEqual(session.user(["invalid"])[0]["code"], "invalid_input")
        self.assertFalse(session.failed)

        failure, = session.user("A valid request")
        self.assertEqual(failure["error_type"], "ValueError")
        self.assertNotIn("code", failure)
        self.assertTrue(session.failed)

    def test_unplayed_explicit_turn_withdraws_user_and_reply(self):
        backend = Backend()
        backend.executor = ModelExecutor()
        processor = SimpleNamespace(
            reply_end_ids=(7, 6),
            tokenizer=SimpleNamespace(eos_token_id=7, all_special_ids=(7,), convert_tokens_to_ids=lambda _: 7),
        )
        chat = Conversation(backend, processor, timing=fixture_timing(), **LIMITS)
        chat.append_user(backend.tokens([10]))
        chat.start_reply()
        chat.finish_reply()
        original = chat.history
        chat.append_user(backend.tokens([20]))
        detector = SimpleNamespace(
            timing=chat.timing, settings=SimpleNamespace(max_new_tokens=8, seed=42),
            ring=MicrophoneRing(chat.timing.ring_capacity, timing=chat.timing),
        )
        def voice(*args, **kwargs):
            return SimpleNamespace(heard_text="", played=0, emitted=0)

        session = DuplexSession(chat, detector, None, voice)
        self.assertEqual(session.begin_response(), [{"type": "start", "turn": 1}])
        events = session.interrupt()
        self.assertEqual(events, [{"type": "stop", "turn": 1, "text": "", "played_samples": 0,
                                   "reason": "requested"}])
        self.assertEqual(chat.history, original)
        self.assertEqual(backend.length, 3)

        chat.append_user(backend.tokens([30]))
        self.assertEqual(session.begin_response(), [{"type": "start", "turn": 2}])
        self.assertEqual(session.acknowledge(1, 1920), [])
        self.assertEqual(session.confirm_stop(1, 1920), [])
        self.assertEqual(session.reply.number, 2)
