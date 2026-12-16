"""Exercise the complete transport boundary with real release weights."""

import argparse
from functools import partial
import json
import os
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch

from edgeinstant.runtime import Conversation, DuplexSession, Transport, load_components
from edgeinstant.runtime.hf import HFBackend, load_release
from edgeinstant.runtime.text_normalization import StreamingNormalizer
from edgeinstant.runtime.timing import RuntimeSettings
from tests.runtime.support import BackendWrapper, LIMITS, ScriptedDecision, timing


RELEASE = os.environ.get("EDGEINSTANT_BUNDLE")
VOICE_FIXTURES = os.environ.get("EDGEINSTANT_VOICE_FIXTURES")


def log(events, batch):
    for event in batch:
        events.append({key: value for key, value in event.items() if key != "pcm"})
        if event["type"] == "error":
            raise AssertionError(event)
        if event["type"] == "audio":
            assert np.isfinite(event["pcm"]).all()
            assert event["sample_end"] - event["sample_start"] == len(event["pcm"])


def session_from_components(chat, components, *, normalizer=StreamingNormalizer, decision=None, **options):
    settings = RuntimeSettings(**components.heads.cfg["runtime"])
    return DuplexSession(
        chat, components.detector(chat.timing, settings), components.decision if decision is None else decision,
        partial(components.voice, normalizer=normalizer), **options,
    )


@torch.inference_mode()
def cycle(args, model, processor, executor, components, report):
    class CountingBackend(BackendWrapper):
        def __init__(self):
            super().__init__(HFBackend(model, executor))
            self.audio_encodes = 0

        def encode_media(self, inputs):
            if inputs.get("input_features") is not None:
                self.audio_encodes += 1
            return self.backend.encode_media(inputs)

    def make(*, decision=None):
        backend = CountingBackend()
        chat = Conversation(backend, processor, timing=timing(), **LIMITS)
        return session_from_components(chat, components, max_new_tokens=12, decision=decision)

    def probe(session, frame, *, playing):
        yield from session.feed(frame, playing=playing)
        while session.ready() and not session._voice_ready():
            yield from session.tick()

    timeline = report["events"]
    session = make(decision=ScriptedDecision(components.decision, listening=("answer",), playback=("continue", "yield")))
    fixture = json.loads(args.voice_fixtures.read_text().splitlines()[0])
    waveform, rate = sf.read(fixture["audio"], dtype="float32")
    assert rate == 16000 and waveform.ndim == 1
    waveform = waveform[:64000]
    frames = np.pad(waveform, (0, -len(waveform) % 2560 + 2560 * 14)).reshape(-1, 2560)
    report["mic_fixture"] = {"audio": fixture["audio"], "samples": len(waveform)}
    t0 = time.monotonic()
    for index, frame in enumerate(frames):
        log(timeline, probe(session, frame, playing=False))
        if session.reply:
            break
    report["state_window_seconds_total"] = time.monotonic() - t0
    assert session.reply is not None, "Release thresholds did not open a reply on this speech fixture"
    reply = session.reply
    voice = reply.voice
    assert session.ring.end == index + 1
    assert reply.source and all(piece.count and piece.media_bytes for piece in reply.source)
    assert sum(piece.count for piece in reply.source) == sum(
        int((block.token_ids == processor.audio_pad_id).sum()) for block in session.chat.history
    )
    assert any(e["type"] == "decision" and e["action"] == "answer" for e in timeline)

    # Playback consumes whole frames until it acknowledges at least one complete token.
    # Leave two frames unplayed to simulate the player's progress during the stop handshake.
    audio = []
    t0 = time.monotonic()
    for _ in range(140):
        batch = session.tick()
        log(timeline, batch)
        for event in batch:
            if event["type"] == "audio":
                audio.append(event["pcm"])
                if not voice.heard_tokens:
                    log(timeline, session.acknowledge(event["turn"], event["sample_end"]))
        if voice.heard_tokens > 0 and voice.emitted - voice.played >= 2 * components.codec.samples_per_frame:
            break
    assert audio and np.concatenate(audio).max() - np.concatenate(audio).min() > 0.0001
    emitted, previous_ack = voice.emitted, voice.played
    assert voice.heard_tokens > 0 and emitted - previous_ack >= 2 * components.codec.samples_per_frame

    # Fill the existing lead so the scheduler can service a speculative yield.
    while session._voice_ready():
        batch = session.tick()
        log(timeline, batch)
        audio.extend(event["pcm"] for event in batch if event["type"] == "audio")
    emitted = voice.emitted
    live_length = session.chat.backend.length
    batch = list(probe(session, frames[1], playing=True))
    log(timeline, batch)
    assert any(event["type"] == "decision" and event["action"] in {"listen", "continue"} for event in batch)
    assert session.chat.backend.length == live_length and session.reply is reply
    request = []
    for frame in frames[2:5]:
        request = list(probe(session, frame, playing=True))
        log(timeline, request)
    assert any(event["type"] == "stop_requested" for event in request) and not session._voice_ready()
    played = previous_ack + components.codec.samples_per_frame
    assert played < emitted
    stop = session.confirm_stop(reply.number, played)
    log(timeline, stop)
    assert session.reply is None and stop[0]["played_samples"] == played
    heard = stop[0]["text"]
    assert heard and heard == voice.heard_text
    assert session.chat.history[-2].token_ids[0].tolist() == processor.tokenizer.encode(heard, add_special_tokens=False)
    assert session.acknowledge(reply.number, emitted) == []
    report["duplex"] = {
        "state_calls": index + 1, "encoded_segments": session.chat.backend.audio_encodes,
        "playing_ack": played, "previous_ack": previous_ack,
        "unplayed_samples_discarded": emitted - played,
        "committed_text": heard, "test_actions": ["continue", "yield"], "synthesis_seconds": time.monotonic() - t0,
    }
    if args.wav:
        sf.write(args.wav, np.concatenate(audio)[:played], components.codec.sample_rate)

    # Reuse the same backend state via the half-duplex transport entry.
    previous_length = session.chat.backend.length
    log(timeline, session.user("What is two plus two? Answer in one short sentence."))
    output = session.respond(stream=False)
    log(timeline, output)
    assert any(event["type"] == "audio" for event in output)
    assert output[-1]["type"] == "end" and session.reply is None
    assert session.chat.backend.length > previous_length
    report["half_duplex"] = {
        "backend_tokens": session.chat.backend.length,
        "samples": sum(len(event["pcm"]) for event in output if event["type"] == "audio"),
        "text": output[-1]["text"],
    }

    # Re-encode only the latest incomplete block. A rejected candidate leaves
    # the previous sealed prefix available, and a pre-audio cancel keeps the PCM.
    repeated = make(decision=ScriptedDecision(components.decision, listening=("listen", "answer"),
                                               trigger=components.decision.trigger,
                                               playback_trigger=components.decision.playback_trigger))
    prefix = repeated.chat.backend.length
    for frame in frames:
        batch = list(probe(repeated, frame, playing=False))
        log(timeline, batch)
        if any(event["type"] == "decision" and event["action"] in {"listen", "continue"} for event in batch):
            break
    assert repeated.reply is None and repeated.chat.backend.length > prefix
    evaluations_after_rejection = repeated.chat.backend.audio_encodes
    assert evaluations_after_rejection >= 1
    for _ in range(repeated.settings.decision_interval + 3):
        log(timeline, probe(repeated, np.zeros(2560, dtype=np.float32), playing=False))
        if repeated.reply is not None:
            break
    assert repeated.reply is not None and len(repeated.reply.source) == 1
    assert repeated.chat.backend.audio_encodes == evaluations_after_rejection + 1
    log(timeline, repeated.interrupt())
    assert repeated.reply is None and repeated.chat.backend.length == prefix
    log(timeline, repeated.close())
    assert repeated.chat.backend.audio_encodes == evaluations_after_rejection + 1
    retained_pads = sum(int((block.token_ids == processor.audio_pad_id).sum()) for block in repeated.chat.history)
    assert retained_pads > 0 and repeated.chat.media_bytes > 0
    report["rejected_probe_reuse"] = {"tower_evaluations": repeated.chat.backend.audio_encodes,
                                      "retained_audio_pads": retained_pads}

    closed = make()
    worker = Transport(closed)
    worker.feed(np.zeros(1, dtype=np.float32))
    deadline = time.monotonic() + 10
    errors = worker.poll()
    while not errors and time.monotonic() < deadline:
        time.sleep(.01)
        errors = worker.poll()
    assert len(errors) == 1 and errors[0]["operation"] == "feed" and errors[0]["code"] == "invalid_input"
    assert not worker.done.is_set() and not closed.failed
    worker.close()
    assert worker.join(timeout=10)
    report["worker_rejected_input"] = errors[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=RELEASE, required=RELEASE is None)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda:0"))
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    parser.add_argument("--voice-fixtures", type=Path, default=VOICE_FIXTURES, required=VOICE_FIXTURES is None,
                        help="JSONL with an audio pathname for each speech fixture")
    parser.add_argument("--threads", default=4, type=int)
    parser.add_argument("--cuda-memory-fraction", type=float)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--wav", type=Path)
    args = parser.parse_args()
    if not 1 <= args.threads <= 16:
        parser.error("Use 1–16 CPU threads")
    if args.device == "cpu" and torch.cuda.is_available():
        parser.error("Hide CUDA devices for the CPU smoke")
    if args.device != "cpu" and torch.cuda.device_count() != 1:
        parser.error("Expose exactly one authorized GPU")
    if args.cuda_memory_fraction is not None:
        if args.device == "cpu" or not 0 < args.cuda_memory_fraction <= 1:
            parser.error("A CUDA memory fraction requires the GPU and a value in (0, 1]")
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    report = dict(device=args.device, dtype=args.dtype, model=str(args.model), events=[])
    t0 = time.monotonic()
    try:
        model, processor, executor = load_release(args.model, device=args.device, dtype=getattr(torch, args.dtype))
        components = load_components(args.model, model, processor, executor)
        report["load_seconds"] = time.monotonic() - t0
        cycle(args, model, processor, executor, components, report)
        report["status"] = "PASS"
    finally:
        report["seconds"] = time.monotonic() - t0
        if args.device != "cpu":
            report["cuda_peak_allocated"] = torch.cuda.max_memory_allocated()
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
