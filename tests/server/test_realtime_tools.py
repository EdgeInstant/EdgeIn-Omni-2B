"""Exercise tool calls through a real session with scripted decoder tokens."""

import asyncio
import base64
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase

from aiohttp import WSMessage, WSMsgType
from aiohttp.test_utils import TestClient, TestServer

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from edgeinstant.hf.processing_edgeinstant import EdgeInstantProcessor
from edgeinstant.server.app import create_app
from edgeinstant.server.inputs import RequestError
from edgeinstant.server.protocol import chat_options
from edgeinstant.server.realtime import Channel, Protocol
from tests.runtime.support import PROFILE
from tests.runtime.test_camera_session import SessionFixture

TOOLS = [{"type": "function", "function": {
    "name": "lookup", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}},
}}]
# The fixtures have a 128-token context, so tools keep 64 tokens free for results instead of the 1,024 default.
UPDATE = {"type": "session.update", "session": {"tools": TOOLS, "max_tool_result_tokens": 64}}
CALL = "response.function_call_arguments.done"
DISCARDED = "response.function_call_output.discarded"
WORDS = ["<tool_call>", "<function=lookup>\n<parameter=code>001</parameter>\n</function>",
         "</tool_call>", "Checking.", "Done."]
LOOKUP = (0, 1, 2)


def result(call_id, output):
    return {"type": "conversation.item.create",
            "item": {"type": "function_call_output", "call_id": call_id, "output": output}}


def protocol():
    return Protocol("sess_test", frame_samples=4, input_rate=16000, output_rate=24000, details={})


def decode(data, proto=None):
    """The runtime commands and immediate notices for one client message."""
    return (proto or protocol()).decode(WSMessage(WSMsgType.TEXT, json.dumps(data), ""), False)


def parse(data):
    (command,), _ = decode(data)
    return command


def ask(text):
    """A typed user turn: one message item, then response.create."""
    return [{"type": "conversation.item.create",
             "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}},
            {"type": "response.create"}]


class Voice:
    sample_rate = 24000
    samples_per_frame = 10
    emitted = played = 0
    done = ended = False
    text = heard_text = ""

    def queue_token(self, token, output, raw):
        self.text += WORDS[token]
        return self.text

    def end_input(self):
        self.ended = True

    def advance_stage(self):
        self.done = self.ended
        if self.text and not self.emitted:
            self.emitted = 10
            return True, dict(pcm=[0.] * 10, sample_start=0, sample_end=10)
        return self.done, None

    def acknowledge(self, end):
        self.played = end
        self.heard_text = self.text if end else ""
        return bool(end)


def fixture(*responses, actions=()):
    f = SessionFixture(actions, camera=False)
    f.session.make_voice = lambda *args, **kwargs: Voice()
    f.outputs = []
    processor = f.chat.processor
    processor.tokenizer.convert_tokens_to_ids = lambda tag: WORDS.index(tag) if tag in WORDS else None
    processor.tokenizer.decode = lambda ids, **kw: "".join(WORDS[i] for i in ids)
    processor.text_ids = lambda text: [WORDS.index(text)] if text else []
    processor.system_ids = lambda text, tools=None: (20, len(tools or ()))
    processor.tool_response_ids = lambda outputs: f.outputs.append(list(outputs)) or [21]
    backend = f.chat.backend
    original = backend.prefill
    tokens = iter(word for response in responses for word in (*response, f.chat.eos))

    def predict(block, **kwargs):
        original(block, **kwargs)
        return SimpleNamespace(greedy=lambda: next(tokens))

    backend.prefill = predict
    backend.decode_step = lambda token, **kw: predict(backend.tokens([token]))
    channel = Channel(f.session)
    f.protocol = protocol()

    def send(data):
        commands, _ = decode(data, f.protocol)
        return [event for command in commands for event in channel.execute(*command)]

    f.send = send
    f.ask = lambda text: [event for data in ask(text) for event in send(data)][1:]  # After conversation.item.created
    return f


def drain(session):
    events = []
    while session.ready():
        events.extend(session.tick())
    return events


class Tools(TestCase):
    def start(self, f):
        self.assertEqual(f.send(UPDATE)[0]["type"], "session.updated")
        self.assertEqual(f.chat.history[0].token_ids.tolist(), [[20, 1]])
        self.assertEqual(f.ask("Look it up")[0]["type"], "start")
        return [e for e in drain(f.session) if e["type"] == CALL]

    def test_incremental_tokens_match_full_chat_template(self):
        alphabet = pre_tokenizers.ByteLevel.alphabet()
        tokenizer = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        processor = EdgeInstantProcessor.__new__(EdgeInstantProcessor)
        processor.tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer)
        template = Path(__file__).resolve().parents[2] / "edgeinstant/hf/chat_template.jinja"
        processor.chat_template = template.read_text()
        system = {"role": "system", "content": "Speak briefly."}
        user = {"role": "user", "content": "Check both."}
        calls = [dict(function=dict(name="lookup", arguments=dict(code=code))) for code in ("001", "002")]
        assistant = dict(role="assistant", content="Checking.", tool_calls=calls)
        results = ["First", "第二条"]
        history = [system, user, assistant, *(dict(role="tool", content=s) for s in results)]
        full = processor.apply_chat_template(history, tools=TOOLS, tokenize=False)
        reply = processor.apply_chat_template([user, assistant], tokenize=False, add_generation_prompt=False)
        prefix = processor.system_ids(system["content"], tools=TOOLS)
        self.assertEqual(prefix + processor.text_ids(reply) + processor.tool_response_ids(results),
                         processor.text_ids(full))

    def test_shared_schema_validation(self):
        body = {"messages": [{"role": "user", "content": "Hi"}], "tools": TOOLS}
        self.assertEqual(parse(UPDATE)[1][2], chat_options(body, "model")[2])
        for tools in (None, TOOLS * 2, [{"type": "function", "function": {"name": "bad name"}}]):
            with self.assertRaises(RequestError):
                parse({"type": "session.update", "session": {"tools": tools}})
            with self.assertRaises(RequestError):
                chat_options(dict(body, tools=tools), "model")
        with self.assertRaises(RequestError):
            parse(result("call", {}))

    def test_no_declaration_keeps_tool_markup_silent_and_never_waits(self):
        f = fixture(LOOKUP)
        f.ask("First")
        self.assertEqual([e["type"] for e in drain(f.session)], ["end"])
        self.assertIsNone(f.session.reply)
        self.assertEqual(f.send(UPDATE)[0]["code"], "invalid_input")

    def test_preamble_parallel_calls_and_sequential_continuation(self):
        f = fixture((3, *LOOKUP, *LOOKUP), LOOKUP, (4,))
        first, second = self.start(f)
        self.assertEqual(first["name"], "lookup")
        self.assertEqual(json.loads(first["arguments"]), {"code": "001"})
        self.assertNotEqual(first["call_id"], second["call_id"])
        self.assertEqual(f.session.reply.voice.text, "Checking.")
        self.assertEqual(f.send(UPDATE)[0]["type"], "error")
        self.assertEqual(f.send(result(second["call_id"], "two"))[0]["type"], "conversation.item.created")
        self.assertEqual(f.send(result(second["call_id"], "again"))[0]["type"], DISCARDED)
        f.send(result(first["call_id"], "one"))
        self.assertEqual(f.outputs, [])  # Playback still owns the first reply.
        self.assertEqual([e["type"] for e in f.session.acknowledge(1, 10)], ["end", "start"])
        third, = [e for e in drain(f.session) if e["type"] == CALL]
        f.send(result(third["call_id"], "three"))
        self.assertEqual(f.outputs, [["one", "two"], ["three"]])
        self.assertIn("audio", [e["type"] for e in drain(f.session)])
        self.assertEqual(f.session.acknowledge(3, 10)[0]["text"], "Done.")
        self.assertEqual(len(f.chat._turn_ends), 1)

    def test_speech_during_a_silent_wait_cancels_only_on_yield(self):
        for prefix in ((), (3,)):
            for action in ("yield", "continue"):
                with self.subTest(preamble=bool(prefix), action=action):
                    f = fixture((*prefix, *LOOKUP), (4,), (4,), actions=(action, "answer", "ignore"))
                    call, = self.start(f)
                    if prefix:
                        f.session.acknowledge(1, 10)
                    self.assertEqual(f.mic(1, frames=2), [])  # Speech alone no longer cancels the wait.
                    events = f.mic(2, frames=2)  # The speaker pauses: the playback-mode decision runs.
                    decisions = [(e["action"], e.get("waiting")) for e in events if e["type"] == "decision"]
                    self.assertEqual(decisions[0], (action, True))
                    if action == "yield":
                        self.assertIn("stop", [e["type"] for e in events])
                        # The at-rest path takes the same speech up on the next frame and opens a new turn.
                        self.assertIn("start", [e["type"] for e in f.mic(2)])
                        self.assertEqual(f.send(result(call["call_id"], "late"))[0]["type"], DISCARDED)
                        self.assertFalse(f.outputs)
                    else:
                        self.assertIsNone(f.session.reply.stop_reason)
                        events = f.send(result(call["call_id"], "ok"))
                        self.assertEqual(events[0]["type"], "conversation.item.created")
                        self.assertEqual(f.outputs, [["ok"]])

    def test_cancel_continuation_preserves_results_but_drops_unplayed_text(self):
        f = fixture(LOOKUP, (4,))
        call, = self.start(f)
        f.send(result(call["call_id"], "ok"))
        before_speech = f.chat.history
        self.assertEqual(before_speech[-1].token_ids.tolist(), [[7, 6, 21]])
        drain(f.session)
        self.assertEqual(f.session.interrupt()[0]["type"], "stop_requested")
        f.session.confirm_stop(2, 0)
        self.assertEqual(f.chat.history[:-1], before_speech)
        self.assertEqual(f.chat.history[-1].token_ids.tolist(), [[7, 6]])

    def test_cancel_invalidates_calls_before_player_confirms(self):
        f = fixture((3, *LOOKUP))
        call, = self.start(f)
        self.assertEqual(f.send({"type": "response.cancel"})[0]["type"], "stop_requested")
        self.assertEqual(f.send(result(call["call_id"], "late"))[0]["type"], DISCARDED)
        self.assertEqual(f.session.confirm_stop(1, 0)[0]["text"], "")
        self.assertIsNone(f.session.reply)

    def test_tool_results_fit_after_history_fills_to_the_reserve(self):
        probe = fixture((4,))
        probe.send(UPDATE)
        before = probe.chat.backend.length
        probe.ask("Next")
        question = probe.chat.backend.length - before

        f = fixture(*[(4,)] * 5, LOOKUP, (4,))
        updated, = f.send({"type": "session.update", "session": {**UPDATE["session"], "max_tool_result_tokens": 4}})
        self.assertEqual(updated["session"]["max_tool_result_tokens"], 4)
        for turn in range(1, 6):
            f.ask("Earlier")
            drain(f.session)
            self.assertEqual(f.session.acknowledge(turn, 10)[0]["type"], "end")
            drain(f.session)
        # Leave exactly the next question and one reply free, the room an ordinary turn needs.
        f.chat.token_budget = f.chat.backend.length + question + f.session.max_new_tokens + f.chat.reply_closer_tokens
        self.assertEqual(f.ask("Next")[-1]["type"], "start")
        call, = [e for e in drain(f.session) if e["type"] == CALL]
        # Before tool round trips counted in the reserve, this stopped with tool_result_too_large.
        events = f.send(result(call["call_id"], "one"))
        self.assertEqual([e["type"] for e in events], ["conversation.item.created", "end", "start"])
        self.assertEqual(f.outputs, [["one"]])

    def test_session_update_shape(self):
        f = fixture((4,))
        flat = [{"type": "function", **TOOLS[0]["function"]}]
        commands, (notice,) = decode({"type": "session.update", "session": {"tools": flat, "voice": "alloy"}})
        self.assertEqual(len(commands), 1)
        self.assertEqual((notice["type"], notice["fields"]), ("edgeinstant.session.ignored_fields", ["voice"]))
        with self.assertRaisesRegex(RequestError, "max_tool_result_tokens must be an integer"):
            f.send({"type": "session.update", "session": {"tools": flat, "max_tool_result_tokens": 0}})
        f.chat.token_budget = 2048  # Room for the default tool-result cap.
        updated, = f.send({"type": "session.update", "session": {"tools": flat, "instructions": "Be brief."}})
        briefed = updated
        self.assertEqual(updated["type"], "session.updated")
        self.assertEqual(updated["session"], {"instructions": "Be brief.", "tools": TOOLS, "tool_timeout_seconds": 15.0,
                                              "max_tool_result_tokens": 1024})
        self.assertEqual(f.chat.instructions, "Be brief.")
        self.assertEqual(f.chat.history[0].token_ids.tolist(), [[20, 1]])
        # Until the first input, a later update replaces the configuration; fields it leaves out keep their values.
        updated, = f.send({"type": "session.update", "session": {"tool_choice": "none"}})
        self.assertEqual((updated["session"]["instructions"], updated["session"]["tools"]), ("Be brief.", []))
        self.assertEqual(f.chat.history[0].token_ids.tolist(), [[20, 0]])
        first, encoded = f.protocol.encode([briefed, updated])
        self.assertEqual(first["session"]["tool_choice"], "auto")
        self.assertEqual({key: encoded["session"][key] for key in ("type", "tools", "tool_choice", "instructions")},
                         {"type": "realtime", "tools": flat, "tool_choice": "none", "instructions": "Be brief."})
        f.ask("Hi")
        self.assertEqual(f.send(UPDATE)[0]["type"], "error")

    def test_instructions_alone_replace_the_default_prompt(self):
        f = fixture((4,))
        updated, = f.send({"type": "session.update", "session": {"instructions": "Answer in French."}})
        self.assertEqual(updated["session"]["instructions"], "Answer in French.")
        self.assertEqual(f.chat.instructions, "Answer in French.")
        self.assertEqual(f.chat.history[0].token_ids.tolist(), [[20, 0]])

    def test_items_and_response_done(self):
        f = fixture(LOOKUP, (4,), (4,))
        call, = self.start(f)
        events = f.send(result(call["call_id"], "one"))
        self.assertEqual(events[0]["item"], {"type": "function_call_output", "call_id": call["call_id"], "output": "one"})
        encoded = list(f.protocol.encode([{"type": "start", "turn": call["turn"]}, *events]))
        self.assertTrue(all(event["event_id"].startswith("event_") for event in encoded))
        created, added, item, *_, done = encoded[:-2]
        self.assertEqual((created["type"], added["type"]), ("response.created", "response.output_item.added"))
        self.assertTrue(item["item"]["id"].startswith("item_"))
        self.assertEqual((done["type"], done["response"]["status"], done["response"]["id"]),
                         ("response.done", "completed", created["response"]["id"]))
        drain(f.session)
        turn = f.session.reply.number
        stop = (f.session.interrupt() + f.session.confirm_stop(turn, 0))[-1]
        done = list(f.protocol.encode([stop]))[-1]
        details = done["response"]["status_details"]
        self.assertEqual((done["response"]["status"], details["reason"], details["edgeinstant_reason"]),
                         ("cancelled", "client_cancelled", "requested"))
        failed = dict(type="stop", turn=turn + 1, reason="tool_result_too_large", text="", played_samples=0)
        self.assertEqual(list(f.protocol.encode([failed]))[-1]["response"]["status"], "failed")

    def test_large_result_does_not_strand_the_reply(self):
        f = fixture(LOOKUP, (4,))
        call, = self.start(f)
        f.chat.processor.tool_response_ids = lambda outputs: [1] * f.chat.token_budget
        self.assertEqual([e["type"] for e in f.send(result(call["call_id"], "large"))],
                         ["conversation.item.created", "stop", "error"])
        self.assertEqual(f.ask("Next")[0]["type"], "start")


class IdleTimeout(IsolatedAsyncioTestCase):
    async def test_timeout_answers_with_an_error_result_and_continues(self):
        f = fixture(LOOKUP, (4,))
        runtime = SimpleNamespace(timing=f.session.timing, session=lambda **kw: f.session, backchannels=dict,
                                  components=SimpleNamespace(codec=SimpleNamespace(sample_rate=24000)))
        async with TestClient(TestServer(create_app(runtime))) as client:
            async with client.ws_connect("/v1/realtime") as ws:
                async def receive(kind):
                    while True:
                        event = await ws.receive_json(timeout=5)
                        if event["type"] == kind:
                            return event
                        self.assertNotIn(event["type"], ("error",))

                await receive("session.created")
                await ws.send_json({"type": "session.update", "session": {**UPDATE["session"], "tool_timeout_seconds": 1}})
                self.assertEqual((await receive("session.updated"))["session"]["tool_timeout_seconds"], 1)
                for data in ask("First"):
                    await ws.send_json(data)
                await receive("response.created")
                call = await receive(CALL)
                expired = await receive("edgeinstant.function_call_output.timeout")
                self.assertEqual(call["call_id"], expired["call_id"])
                self.assertEqual((await receive("response.created"))["turn"], call["turn"] + 1)
                self.assertEqual(f.outputs, [['{"error": "No result within 1 s"}']])
                await ws.send_json(result(call["call_id"], "late"))
                await receive("edgeinstant.function_call_output.discarded")

    async def test_a_client_needs_no_playback_reports(self):
        # The server paces playback itself, so replies finish without anything from the client.
        f = fixture(LOOKUP, (4,))
        runtime = SimpleNamespace(timing=f.session.timing, session=lambda **kw: f.session, backchannels=dict,
                                  components=SimpleNamespace(codec=SimpleNamespace(sample_rate=24000)))
        async with TestClient(TestServer(create_app(runtime))) as client:
            async with client.ws_connect("/v1/realtime") as ws:
                seen = []

                async def receive(kind):
                    while True:
                        event = await ws.receive_json(timeout=5)
                        seen.append(event["type"])
                        self.assertNotEqual(event["type"], "error", event)
                        if event["type"] == kind:
                            return event

                self.assertEqual((await receive("session.created"))["session"]["type"], "realtime")
                await ws.send_json({"type": "session.update", "session": {
                    "type": "realtime", "tool_choice": "auto", "voice": "alloy",
                    "tools": [{"type": "function", **TOOLS[0]["function"]}], "max_tool_result_tokens": 64}})
                self.assertEqual((await receive("edgeinstant.session.ignored_fields"))["fields"], ["voice"])
                updated = await receive("session.updated")
                self.assertEqual(updated["session"]["tools"], [{"type": "function", **TOOLS[0]["function"]}])
                for data in ask("Look it up"):
                    await ws.send_json(data)
                call = await receive(CALL)
                self.assertTrue(call["response_id"].startswith("resp_"))
                # As in the Realtime API, the response that calls a function completes before its result is due.
                first = await receive("response.done")
                self.assertEqual(first["response"]["status"], "completed")
                self.assertEqual([o["type"] for o in first["response"]["output"]], ["message", "function_call"])
                await ws.send_json(result(call["call_id"], "one"))
                await ws.send_json({"type": "response.create"})  # Realtime clients ask for the follow-up.
                done = await receive("response.done")
                self.assertEqual(done["response"]["status"], "completed")
                self.assertNotEqual(done["response"]["id"], first["response"]["id"])
                self.assertIn("response.output_audio.delta", seen)
                self.assertNotIn("edgeinstant.playback.stop_requested", seen)


class StandardClientEvents(TestCase):
    def test_speech_started_reports_only_speech_the_server_acts_on(self):
        proto = Protocol("sess_test", frame_samples=160, input_rate=16000, output_rate=24000, details={})
        idle = list(proto.encode([{"type": "speech_started", "frame": 5}]))
        self.assertEqual([e["type"] for e in idle], ["input_audio_buffer.speech_started"])
        self.assertTrue(idle[0]["item_id"].startswith("item_"))
        stopped, = proto.encode([{"type": "speech_stopped", "frame": 9}])
        self.assertEqual((stopped["type"], stopped["item_id"]), ("input_audio_buffer.speech_stopped", idle[0]["item_id"]))
        list(proto.encode([{"type": "start", "turn": 1}]))
        # A backchannel during a response is the server's to judge; it is not reported as an interruption.
        self.assertEqual(list(proto.encode([{"type": "speech_started", "frame": 20},
                                            {"type": "speech_stopped", "frame": 22}])), [])
        list(proto.encode([{"type": "speech_started", "frame": 30}]))
        stop = {"type": "stop_requested", "turn": 1, "reason": "yield", "played_samples": 0, "emitted_samples": 10}
        started, own = proto.encode([stop])
        self.assertEqual((started["type"], started["audio_start_ms"]), ("input_audio_buffer.speech_started", 30 * 10))
        self.assertEqual(own["type"], "edgeinstant.playback.stop_requested")

    def test_a_calling_response_completes_once_generated(self):
        proto = protocol()
        list(proto.encode([{"type": "start", "turn": 1}, {"type": "text", "turn": 1, "text": "Checking."},
                           {"type": CALL, "turn": 1, "call_id": "call_1", "name": "lookup", "arguments": "{}"}]))
        done = list(proto.encode([{"type": "tool_calls_generated", "turn": 1}]))[-1]
        self.assertEqual((done["type"], done["response"]["status"]), ("response.done", "completed"))
        self.assertEqual(list(proto.encode([{"type": "end", "turn": 1, "text": "Checking.", "played_samples": 10}])), [])
        self.assertEqual(proto.decode(WSMessage(WSMsgType.TEXT, json.dumps({"type": "response.create"}), ""), False),
                         ([], []))
        (command,), _ = proto.decode(WSMessage(WSMsgType.TEXT, json.dumps({"type": "response.create"}), ""), False)
        self.assertEqual(command, ("respond", None))

    def test_calls_dropped_after_their_response_finished_are_reported(self):
        proto = protocol()
        list(proto.encode([{"type": "start", "turn": 1},
                           {"type": CALL, "turn": 1, "call_id": "call_1", "name": "lookup", "arguments": "{}"},
                           {"type": "tool_calls_generated", "turn": 1}]))
        events = list(proto.encode([{"type": "stop", "turn": 1, "text": "", "played_samples": 0,
                                     "reason": "speech_before_playback"}]))
        self.assertEqual([e["type"] for e in events],
                         ["input_audio_buffer.speech_started", "edgeinstant.function_calls.cancelled"])
        self.assertEqual((events[-1]["call_ids"], events[-1]["reason"]), (["call_1"], "speech_before_playback"))
        # No follow-up will come, so a later response.create is a real request again.
        (command,), _ = proto.decode(WSMessage(WSMsgType.TEXT, json.dumps({"type": "response.create"}), ""), False)
        self.assertEqual(command, ("respond", None))


class LongAppend(IsolatedAsyncioTestCase):
    async def test_one_long_append_waits_for_room_instead_of_closing(self):
        f = fixture((4,))
        runtime = SimpleNamespace(timing=f.session.timing, session=lambda **kw: f.session, backchannels=dict,
                                  components=SimpleNamespace(codec=SimpleNamespace(sample_rate=24000)))
        frames = 4 * f.session.timing.input_queue  # Far more frames than the session's input queue holds.
        pcm = bytes(2 * f.session.timing.frame_samples * frames * 3 // 2)  # 24 kHz in, 16 kHz frames out
        async with TestClient(TestServer(create_app(runtime))) as client:
            async with client.ws_connect("/v1/realtime") as ws:
                self.assertEqual((await ws.receive_json(timeout=5))["type"], "session.created")
                await ws.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()})
                for data in ask("Still here?"):
                    await ws.send_json(data)
                while True:
                    event = await ws.receive_json(timeout=5)
                    self.assertNotEqual(event["type"], "error", event)
                    if event["type"] == "response.created":
                        break
        self.assertEqual(f.session.ring.end, frames)


class ConnectionRelease(IsolatedAsyncioTestCase):
    """However a connection ends, the server must let go of its session without the cyclic collector.

    The server freezes its startup objects and raises the collector's threshold (optimize_gc), because a full
    collection stalls every live session for about 300 ms. So a reference cycle that holds a session keeps its GPU
    cache until a rare full collection, and memory climbs under sustained load. Channel and Transport are the server
    objects that hold a session; the inbox and playback tracker hold them. The fake session itself is kept alive by
    the test fixture, so the test watches those two.
    """

    async def connection(self, scenario, responses):
        import gc
        import weakref
        from unittest.mock import patch
        import edgeinstant.server.app as app_module
        import edgeinstant.server.realtime as realtime

        held = []

        class TrackedChannel(app_module.Channel):
            def __init__(self, session):
                super().__init__(session)
                held.append(weakref.ref(self))

        class TrackedTransport(realtime.Transport):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                held.append(weakref.ref(self))

        f = fixture(*responses)
        runtime = SimpleNamespace(timing=f.session.timing, session=lambda **kw: f.session, backchannels=dict,
                                  components=SimpleNamespace(codec=SimpleNamespace(sample_rate=24000)))
        enabled = gc.isenabled()
        gc.disable()
        try:
            with patch.object(app_module, "Channel", TrackedChannel), patch.object(realtime, "Transport", TrackedTransport):
                async with TestClient(TestServer(create_app(runtime), handler_cancellation=True)) as client:
                    await scenario(client, f)
                    for _ in range(100):  # The handler finishes closing on its own schedule.
                        if held and all(ref() is None for ref in held):
                            break
                        await asyncio.sleep(.02)
                    self.assertEqual(len(held), 2)
                    self.assertEqual([ref() for ref in held], [None, None])
        finally:
            if enabled:
                gc.enable()

    async def test_every_way_a_connection_ends_frees_its_session(self):
        async def until(ws, kind):
            while True:
                event = await ws.receive_json(timeout=5)
                if event["type"] == kind:
                    return event

        async def answered(client, f):  # A typed turn that finishes before the client closes.
            async with client.ws_connect("/v1/realtime") as ws:
                for data in ask("Hi"):
                    await ws.send_json(data)
                await until(ws, "response.done")

        async def playing(client, f):  # The client leaves while the server paces the reply's audio.
            async with client.ws_connect("/v1/realtime") as ws:
                for data in ask("Hi"):
                    await ws.send_json(data)
                await until(ws, "response.output_audio.delta")

        async def stopping(client, f):  # The client leaves while the server waits for its truncate.
            async with client.ws_connect("/v1/realtime") as ws:
                for data in ask("Hi"):
                    await ws.send_json(data)
                await until(ws, "response.output_audio.delta")
                await ws.send_json({"type": "response.cancel"})
                await until(ws, "edgeinstant.playback.stop_requested")

        async def calling(client, f):  # The client leaves with a function call unanswered.
            async with client.ws_connect("/v1/realtime") as ws:
                await ws.send_json(UPDATE)
                await until(ws, "session.updated")
                for data in ask("Look it up"):
                    await ws.send_json(data)
                await until(ws, CALL)

        async def backlog(client, f):  # A long append is still queued for the session.
            async with client.ws_connect("/v1/realtime") as ws:
                await until(ws, "session.created")
                frame = bytes(2 * f.session.timing.frame_samples * 3 // 2)
                await ws.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(frame * 80).decode()})

        async def legacy(client, f):  # A 2.0.0 client reports playback itself and leaves mid-reply.
            async with client.ws_connect("/v1/realtime", protocols=("edgeinstant.duplex.v1",)) as ws:
                await ws.send_json({"type": "edgeinstant.playback.state", "playing": True})
                for data in ask("Hi"):
                    await ws.send_json(data)
                delta = await until(ws, "response.output_audio.delta")
                await ws.send_json({"type": "edgeinstant.playback.ack", "turn": delta["turn"],
                                    "sample_end": delta["sample_end"]})

        async def dropped(client, f):  # The client vanishes without a closing handshake.
            ws = await client.ws_connect("/v1/realtime")
            for data in ask("Hi"):
                await ws.send_json(data)
            await until(ws, "response.output_audio.delta")
            ws._response.connection.transport.abort()

        for scenario, responses in ((answered, ((4,),)), (playing, ((4,),)), (stopping, ((4,),)),
                                    (calling, (LOOKUP, (4,))), (backlog, ()), (legacy, ((4,),)), (dropped, ((4,),))):
            with self.subTest(scenario.__name__):
                await self.connection(scenario, responses)


class InputBacklog(TestCase):
    def test_a_backlog_keeps_one_retry_timer_and_feeds_commands_in_order(self):
        from queue import Full
        from edgeinstant.server.realtime import _Inbox

        class Handle:
            def __init__(self, callback):
                self.callback, self.cancelled = callback, False

            def cancel(self):
                self.cancelled = True

        class Loop:
            def __init__(self):
                self.handles = []

            def call_later(self, delay, callback):
                self.handles.append(Handle(callback))
                return self.handles[-1]

            def live(self):
                return [h for h in self.handles if not h.cancelled]

        class Transport:
            done = SimpleNamespace(is_set=lambda: False)
            full = True
            fed = []

            def submit(self, call, channel, action, data, captured):
                if self.full:
                    raise Full
                self.fed.append(data)

        loop, transport = Loop(), Transport()
        inbox = _Inbox(transport, None, loop)
        for n in range(5):
            inbox.submit("audio", n)
        inbox.drain()  # The session signalling room while still full must not add a timer either.
        self.assertEqual(len(loop.live()), 1)
        self.assertEqual(transport.fed, [])
        transport.full = False
        live = loop.live()[0]
        live.cancelled = True  # The loop runs it once.
        live.callback()
        self.assertEqual(transport.fed, [0, 1, 2, 3, 4])
        self.assertEqual(loop.live(), [])
        self.assertIsNone(inbox.retry)


class OpeningInterrupted(IsolatedAsyncioTestCase):
    async def test_a_client_that_leaves_while_its_session_opens_gets_it_closed_and_freed(self):
        # The server cancels a handler when its client disconnects (handler_cancellation). A session that finishes
        # opening after that must still be closed and released, or quick reconnects pile up GPU caches.
        import gc
        import threading
        import weakref
        from edgeinstant.server.realtime import Channel, DuplexEndpoint

        started, release = threading.Event(), threading.Event()
        closed, refs = [], []

        class Session:
            def close(self):
                closed.append(threading.current_thread().name)
                return []

        def open_channel(_):
            started.set()
            release.wait(5)
            channel = Channel(Session())
            refs.extend((weakref.ref(channel), weakref.ref(channel.session)))
            return channel

        endpoint = DuplexEndpoint(open_channel, fixture((4,)).session.timing, 24000, channels=1)
        enabled = gc.isenabled()
        gc.disable()
        try:
            handler = asyncio.create_task(endpoint.handle(SimpleNamespace(headers={}, host="localhost")))
            self.assertTrue(await asyncio.to_thread(started.wait, 5))
            handler.cancel()
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await handler
            del handler
            self.assertEqual(len(closed), 1)
            self.assertTrue(closed[0].startswith("duplex"), closed)  # Closed on a session worker, as usual.
            self.assertEqual(len(refs), 2)
            self.assertEqual([ref() for ref in refs], [None, None])
            self.assertEqual(endpoint.active, 0)
        finally:
            release.set()
            await asyncio.to_thread(endpoint.workers.shutdown)
            if enabled:
                gc.enable()


class PlaybackStops(IsolatedAsyncioTestCase):
    async def test_a_stop_takes_the_clients_truncate_or_else_the_servers_estimate(self):
        from edgeinstant.server import realtime

        submitted = []
        playback = realtime._Playback(24000, lambda action, data: submitted.append((action, data)))
        playback.audio(1, 0, 24000)
        self.assertFalse(playback.playing())  # The client starts a chunk a little after it arrives.
        await asyncio.sleep(realtime.PLAYBACK_LEAD + .05)
        self.assertTrue(playback.playing())
        playback.stop(1)  # The server stops the reply and waits for the client's truncate.
        self.assertFalse(playback.playing())
        await asyncio.sleep(realtime.TRUNCATE_WAIT * 2 / 3)
        self.assertEqual(submitted, [])  # Nothing is confirmed while it waits, not even a scheduled chunk.
        playback.truncate(1, 1200)  # Late in the window, and earlier than the server's estimate.
        self.assertEqual(submitted, [("truncate", (1, 1200))])

        submitted.clear()
        playback.audio(2, 0, 24000)
        await asyncio.sleep(realtime.PLAYBACK_LEAD + .1)
        playback.stop(2)
        await asyncio.sleep(realtime.TRUNCATE_WAIT + .1)
        [(action, (turn, played))] = submitted  # No truncate came: the server's estimate, about 0.1 s.
        self.assertEqual((action, turn), ("truncate", 2))
        self.assertTrue(1200 <= played <= 4800, played)

        submitted.clear()
        playback.stop(3)  # No audio reached the client, so there is nothing to wait for.
        self.assertEqual(submitted, [("truncate", (3, 0))])
        playback.close()
