"""CPU check of shared Thinker, Talker and Codec with spoken normalization."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import time

import numpy as np
import soundfile as sf
import torch

from tests.runtime.duplex_smoke import RELEASE, VOICE_FIXTURES, log, session_from_components
from tests.runtime.test_text_normalization import score

from edgeinstant.hf.modeling_edgeinstant import embed_input_ids
from edgeinstant.runtime import Conversation, load_components
from tests.runtime.support import BackendWrapper, LIMITS, ScriptedDecision, timing
from edgeinstant.runtime.hf import HFBackend, load_release
from edgeinstant.runtime.text_normalization import SpeechSpan, StreamingNormalizer
from edgeinstant.runtime.text_normalization import normalize_speech


PRONUNCIATION_FIXTURES = os.environ.get("EDGEINSTANT_PRONUNCIATION_FIXTURES")
PRONUNCIATION_HOLDOUT = os.environ.get("EDGEINSTANT_PRONUNCIATION_HOLDOUT")


class ScriptedStep:
    def __init__(self, step, select):
        self.step = step
        self.logits = step.logits
        self.hidden = step.hidden
        self.select_token = select

    def greedy(self):
        return next(self.select_token())

    def read_hidden(self, layer, position=-1):
        return self.step.read_hidden(layer, position)


class AuditBackend(BackendWrapper):
    """Retain real logits and provide a known reply for the speech comparison."""

    def __init__(self, model, executor):
        super().__init__(HFBackend(model, executor))
        self.branches = []
        self.steps = []
        self.script = iter(())

    def set_reply(self, chat, text):
        self.script = iter([*chat.encode(text), chat.eos])

    def decode_step(self, token_id, *, layers):
        step = self.backend.decode_step(token_id, layers=layers)
        self.steps.append((token_id, time.perf_counter(), step.logits))
        return ScriptedStep(step, lambda: self.script)

    def prefill(self, inputs, **options):
        layers = options.get("layers", ())
        is_branch = layers == self.feature_layers and options.get("skip_logits")
        start = time.perf_counter()
        length = self.length
        step = self.backend.prefill(inputs, **options)
        end = time.perf_counter()
        if is_branch:
            with torch.inference_mode():
                assert torch.equal(step.hidden[0], embed_input_ids(self.model, inputs.token_ids))
            assert all(bool(torch.isfinite(step.hidden[layer]).all()) for layer in self.feature_layers)
            self.branches.append({
                "ids": inputs.token_ids[0].tolist(), "prefix_tokens": length,
                "start": start, "end": end, "prefill_ms": (end - start) * 1000,
            })
        return ScriptedStep(step, lambda: self.script) if step.logits is not None else step




class Unchanged:
    """Pass display text through unchanged, the baseline the normalizer is timed against."""

    def __init__(self):
        self.offset = 0

    def push(self, text, *, token_boundary=False):
        start, self.offset = self.offset, self.offset + len(text)
        return [SpeechSpan(text, start, self.offset)] if text else []

    def finish(self):
        return []

def make_chat(model, processor, executor):
    return Conversation(
        AuditBackend(model, executor), processor, timing=timing(), **LIMITS,
        system_prompt=model.config.duplex_config["reply_prompt"],
        audio_prompt=model.config.qa_prompt,
    )


def check_history(chat, start, text):
    blocks = chat.history[start:-1]
    ids = [token for block in blocks for token in block.token_ids[0].tolist()]
    assert ids == chat.processor.tokenizer.encode(text, add_special_tokens=False), (ids, text)
    return len(ids)


def play_to_end(session):
    first_pcm = None
    pcm, events = [], []
    log(events, session.begin_response())
    while session.reply is not None:
        assert session.ready()
        batch = session.tick()
        arrived = time.perf_counter()
        for event in batch:
            log(events, [event])
            if event["type"] == "audio":
                if first_pcm is None:
                    first_pcm = arrived
                pcm.append(event["pcm"])
                log(events, session.acknowledge(event["turn"], event["sample_end"]))
    assert events[-1]["type"] == "end" and first_pcm is not None
    wave = np.concatenate(pcm)
    assert np.max(np.abs(wave)) > 0.0001
    return first_pcm, wave, events


def timed_dialogue(chat, components, text, name, output_dir, repeats):
    chat.user("请用简短的一句话汇报费用。")
    pending, start_block = chat.snapshot(), len(chat.history)
    backend = chat.backend
    tokenizer = chat.processor.tokenizer
    encoded = tokenizer.encode(text, add_special_tokens=False)
    starts = [
        len(tokenizer.decode(encoded[:i], clean_up_tokenization_spaces=False).rstrip("\ufffd"))
        for i in range(1, len(encoded) + 1)
    ]
    number_at = text.index("2680")
    digit_index = next(i for i, end in enumerate(starts) if end > number_at)
    trials = []
    warmup = None
    for repeat in range(-1, repeats):
        modes = (False, True) if repeat % 2 == 0 else (True, False)
        result, logits = {}, {}
        for mode in modes:
            chat.restore(pending)
            backend.branches.clear()
            backend.steps.clear()
            session = session_from_components(chat, components, normalizer=StreamingNormalizer if mode else Unchanged)
            backend.set_reply(chat, text)
            start = time.perf_counter()
            first, wave, events = play_to_end(session)
            check_history(chat, start_block, text)
            assert events[-1]["text"] == text
            assert events[-1]["played_samples"] == len(wave)
            label = "normalized" if mode else "original"
            logits[label] = [values for _, _, values in backend.steps]
            assert [token for token, _, _ in backend.steps] == encoded
            first_digit = backend.steps[digit_index][1]
            branches = backend.branches
            if label == "normalized":
                assert len(branches) == 1
                assert tokenizer.decode(branches[0]["ids"]) == "两千六百八十"
                first_branch = branches[0]
                number_ready = first_branch["end"]
                if repeat == 0:
                    sf.write(output_dir / f"{name}.wav", wave, components.codec.sample_rate)
                    result["events"] = events
            else:
                assert not branches
                first_branch = None
                number_ready = first_digit
            result[label] = {
                "first_pcm_ms": (first - start) * 1000,
                "digit_wait_ms": (number_ready - first_digit) * 1000,
                "branch_start_after_digit_ms": (first_branch["start"] - first_digit) * 1000 if first_branch else 0,
                "branch_prefill_ms": first_branch["prefill_ms"] if first_branch else 0,
                "branch_tokens": len(first_branch["ids"]) if first_branch else 0,
                "branch_prefix_tokens": first_branch["prefix_tokens"] if first_branch else 0,
                "pcm_samples": len(wave),
            }
        assert all(torch.equal(a, b) for a, b in zip(logits["original"], logits["normalized"], strict=True))
        result["first_pcm_delta_ms"] = result["normalized"]["first_pcm_ms"] - result["original"]["first_pcm_ms"]
        if repeat == -1:
            warmup = result
            continue
        trials.append(result)
        print(name, "trial", repeat + 1, "first PCM delta ms", round(result["first_pcm_delta_ms"], 2), flush=True)
    return {
        "text": text, "raw_token_pieces": [tokenizer.decode([token]) for token in encoded],
        "spoken": normalize_speech(text)[0], "warmup": warmup, "trials": trials,
        "paired_first_pcm_delta_median_ms": median(t["first_pcm_delta_ms"] for t in trials),
        "normalized_digit_wait_median_ms": median(t["normalized"]["digit_wait_ms"] for t in trials),
        "normalized_branch_prefill_median_ms": median(t["normalized"]["branch_prefill_ms"] for t in trials),
        "history_and_all_decode_logits_equal": True,
    }


def interrupted_dialogue(chat, components, output_dir, voice_fixtures):
    session = session_from_components(chat, components, normalizer=lambda: StreamingNormalizer("english"),
                                      decision=ScriptedDecision(components.decision, listening=("answer",), playback=("continue", "yield")))
    text = "Call 202-555-0112 now."
    chat.backend.set_reply(chat, text)
    fixture = json.loads(voice_fixtures.read_text().splitlines()[0])
    audio, rate = sf.read(fixture["audio"], dtype="float32")
    assert rate == 16000 and audio.ndim == 1
    input_audio = audio[:64000]
    frames = np.pad(input_audio, (0, -len(input_audio) % 2560 + 2560 * 14)).reshape(-1, 2560)
    events = []
    for frame in frames:
        log(events, session.feed(frame, playing=False))
        while session.ready() and not session._voice_ready():
            log(events, session.tick())
        if session.reply:
            break
    assert session.reply is not None, "Release opening threshold did not trigger"
    reply = session.reply
    voice = reply.voice
    chat = session.chat
    before_text = len(chat.history)
    assert reply.source and all(piece.count and piece.media_bytes for piece in reply.source)
    assert sum(piece.count for piece in reply.source) == sum(
        int((block.token_ids == chat.processor.audio_pad_id).sum()) for block in chat.history
    )
    available = []
    ack_at = None
    for _ in range(180):
        batch = session.tick()
        log(events, batch)
        for event in batch:
            if event["type"] != "audio":
                continue
            available.append(event["pcm"])
            n = event["completed_tokens"]
            # At least one spoken phone token acknowledged, with its
            # display span still incomplete and some PCM still queued.
            if n > 1 and voice._speech.heard_text(n, voice.text) == "Call ":
                if ack_at is None:
                    ack_at = event["sample_end"]
                    log(events, session.acknowledge(reply.number, ack_at))
                elif n > voice.heard_tokens and event["sample_end"] > ack_at:
                    final_ack = event["sample_end"]
                    break
            if ack_at is None:
                log(events, session.acknowledge(reply.number, event["sample_end"]))
        else:
            continue
        break
    else:
        raise AssertionError("Failed to collect two playback positions inside the normalized phone number")
    assert ack_at < final_ack <= voice.emitted and voice.heard_tokens > 1
    backend = chat.backend
    assert len(backend.branches) >= 1
    phone_ids = backend.branches[0]["ids"]
    assert chat.processor.tokenizer.decode(phone_ids).strip() == "two zero two five five five zero one one two"
    while session._voice_ready():
        batch = session.tick()
        log(events, batch)
        available.extend(event["pcm"] for event in batch if event["type"] == "audio")
    length_before_probe = backend.length
    log(events, session.feed(frames[1], playing=True))
    log(events, session.tick())
    assert any(e["type"] == "decision" and e["action"] == "continue" for e in events)
    assert backend.length == length_before_probe and session.reply is reply
    for frame in frames[2:5]:
        log(events, session.feed(frame, playing=True))
        if session.ready():
            log(events, session.tick())
    assert any(e["type"] == "stop_requested" for e in events) and not session._voice_ready()
    stopped = session.confirm_stop(reply.number, final_ack)
    log(events, stopped)
    assert stopped[0]["type"] == "stop" and stopped[0]["text"] == "Call "
    assert stopped[0]["played_samples"] == final_ack
    assert session.acknowledge(reply.number, voice.emitted) == []
    check_history(chat, before_text, "Call ")
    sf.write(output_dir / "interrupted.wav", np.concatenate(available)[:final_ack], components.codec.sample_rate)

    # Follow-up uses the same audio/history and the normalized entry point.
    log(events, session.user("What was the code?"))
    tail = "The code is ERR-502."
    chat.backend.set_reply(chat, tail)
    start = len(chat.history)
    _, wave, followup = play_to_end(session)
    assert followup[-1]["text"] == tail
    check_history(chat, start, tail)
    assert any(chat.processor.tokenizer.decode(b["ids"]).strip() == "error five zero two" for b in backend.branches)
    sf.write(output_dir / "followup.wav", wave, components.codec.sample_rate)
    return {
        "input_audio": fixture["audio"], "planned_display": text, "earlier_ack": ack_at,
        "final_ack": final_ack, "completed_rows_at_stop": voice.heard_tokens,
        "committed": stopped[0]["text"], "next_turn_original": tail, "events": events + followup,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=RELEASE, required=RELEASE is None)
    parser.add_argument("--voice-fixtures", type=Path, default=VOICE_FIXTURES, required=VOICE_FIXTURES is None,
                        help="JSONL with an audio pathname for each speech fixture")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--pronunciation-fixtures", type=Path, default=PRONUNCIATION_FIXTURES,
                        required=PRONUNCIATION_FIXTURES is None)
    parser.add_argument("--pronunciation-holdout", type=Path, default=PRONUNCIATION_HOLDOUT,
                        required=PRONUNCIATION_HOLDOUT is None)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.threads <= 16 or args.repeats < 1 or torch.cuda.is_available():
        parser.error("Hide CUDA and use 1–16 CPU threads and a positive repeat count")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"device": "cpu", "threads": args.threads, "dtype": "bfloat16", "model": str(args.model)}
    scores = {
        "pronunciation": score(args.pronunciation_fixtures, "expected", every_split=True),
        "holdout": score(args.pronunciation_holdout, "spoken"),
    }
    (args.output / "tn_scores.json").write_text(json.dumps(scores, ensure_ascii=False, indent=2) + "\n")
    start = time.perf_counter()
    try:
        model, processor, executor = load_release(args.model)
        components = load_components(args.model, model, processor, executor)
        report["load_seconds"] = time.perf_counter() - start
        for name, text in [
            ("leading_number", "2680元。"), ("mid_sentence_number", "本次费用合计2680元。"),
        ]:
            chat = make_chat(model, processor, executor)
            report[name] = timed_dialogue(chat, components, text, name, args.output, args.repeats)
        chat = make_chat(model, processor, executor)
        report["interrupted_dialogue"] = interrupted_dialogue(chat, components, args.output, args.voice_fixtures)
        report["status"] = "PASS"
    finally:
        report["seconds"] = time.perf_counter() - start
        (args.output / "speech_cpu.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
