"""Compare incremental Duplex execution with the bundle’s stock HF model on CPU."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch
import transformers
from transformers import GenerationConfig
from PIL import Image
from safetensors.torch import load_file, save_file

from edgeinstant.hf.media_tokens import AUDIO_END
from edgeinstant.hf.modeling_edgeinstant import embed_input_ids, embed_media
from edgeinstant.runtime import Conversation, MicrophoneRing, PreparedInput
from edgeinstant.runtime.backend import Step
from tests.runtime.support import BackendWrapper, LIMITS, timing
from edgeinstant.runtime.timing import CameraSettings
from edgeinstant.runtime.speech_text import main_talker_features
from edgeinstant.runtime.hf import HFBackend, load_release


RELEASE = os.environ.get("EDGEINSTANT_BUNDLE")
VOICE_FIXTURES = os.environ.get("EDGEINSTANT_VOICE_FIXTURES")


def difference(actual, expected):
    if actual.shape != expected.shape:
        raise AssertionError((actual.shape, expected.shape))
    error = (actual.float() - expected.float()).abs()
    return {
        "equal": torch.equal(actual, expected),
        "shape": list(actual.shape),
        "max_abs": error.max().item(),
        "mean_abs": error.mean().item(),
        "different": int(torch.count_nonzero(error)),
    }


def against_fp32(incremental, whole, truth):
    def metrics(actual):
        stats = difference(actual, truth)
        stats["argmax_equal"] = int(torch.count_nonzero(actual.argmax(-1) == truth.argmax(-1)))
        stats["argmax_total"] = truth.numel() // truth.shape[-1]
        return stats

    inc, full = metrics(incremental), metrics(whole)
    return {
        "incremental": inc,
        "whole": full,
        "max_ratio": inc["max_abs"] / full["max_abs"] if full["max_abs"] else None,
        "mean_ratio": inc["mean_abs"] / full["mean_abs"] if full["mean_abs"] else None,
        "max_nonincrease": inc["max_abs"] <= full["max_abs"],
        "same_order": inc["max_abs"] <= 10 * full["max_abs"],
    }


def block_embeddings(model, block):
    return embed_input_ids(model, block.token_ids) if block.embeddings is None else block.embeddings


def full_embeddings(model, history):
    return torch.cat([block_embeddings(model, block) for block in history], dim=1)


def cpu_samples(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()[:2]]
    clips = []
    for row in rows:
        wave, rate = sf.read(row["audio"], dtype="float32")
        assert rate == 16000 and wave.ndim == 1
        clips.append(wave[:10240])
    return rows, clips


class RecordingBackend(BackendWrapper):
    """Retain reference logits for every appended position, including delimiters."""

    def __init__(self, model, executor):
        super().__init__(HFBackend(model, executor))
        self.logit_blocks = []
        self.decode_rows = {}

    def prefill(self, inputs, **kwargs):
        start = self.length
        result = self.backend.prefill(inputs, **{**kwargs, "all_logits": True})
        self.logit_blocks.append((start, self.length, result.logits))
        return result

    def decode_step(self, token_id, *, layers=()):
        start = self.length
        result = self.backend.decode_step(token_id, layers=layers)
        self.logit_blocks.append((start, self.length, result.logits))
        self.decode_rows[start] = result
        return result


def check_microphone_embeddings(conversation, model, clip):
    """Compare the actual layer-0 taps to one whole-sequence HF media placement."""
    chat = conversation(system_prompt="")
    pieces = [chat.encode_audio(chunk, 16000) for chunk in np.array_split(clip, 2)]
    image = chat.encode_image(Image.new("RGB", (56, 56), color=(47, 96, 143)))
    audio = torch.cat([piece.vectors for piece in pieces])
    audio_blocks = [chat.prepare_audio_piece(piece, first=index == 0)[0]
                    for index, piece in enumerate(pieces)]
    audio_end = chat.processor.tokenizer.convert_tokens_to_ids(AUDIO_END)
    rows = {}
    for name, picture in (("text_suffix", None), ("image_suffix", image)):
        chat = conversation(system_prompt="")
        suffix = chat.prepare_suffix(picture)
        assert suffix.token_ids[0, 0].item() == audio_end
        blocks = (*audio_blocks, suffix)
        ids = torch.cat([block.token_ids for block in blocks], dim=1)
        inputs, media = {"input_ids": ids}, {"audio": audio}
        if picture is not None:
            inputs["image_grid_thw"] = picture.grid
            media["image"] = picture.vectors
        expected, _, _ = embed_media(model, inputs, media=media)
        actual = torch.cat([
            chat.backend.prefill(block, layers=(0,), skip_logits=True).hidden[0]
            for block in blocks
        ], dim=1)
        stats = difference(actual, expected)
        different = actual.ne(expected).any(dim=-1)[0].nonzero().flatten().tolist()
        rows[name] = dict(stats, audio_slots=[piece.count for piece in pieces],
                          suffix_start=sum(block.length for block in audio_blocks),
                          different_positions=different,
                          different_token_ids=ids[0, different].tolist())
    return rows


def run(args, report):
    dtype = getattr(torch, args.dtype)
    t0 = time.monotonic()
    model, processor, executor = load_release(args.model, dtype=dtype)
    report["load_seconds"] = time.monotonic() - t0

    def conversation(backend=HFBackend, **kwargs):
        return Conversation(backend(model, executor), processor, timing=timing(), audio_prompt=model.config.qa_prompt, **(LIMITS | kwargs))

    sources, clips = cpu_samples(args.voice_fixtures)
    report["fixture"] = {
        "audio": [{"id": row["id"], "path": row["audio"], "samples": len(clip)}
                  for row, clip in zip(sources, clips, strict=True)],
        "order": ["audio", "text", "audio", "audio"],
    }
    report["microphone_embeddings"] = check_microphone_embeddings(conversation, model, clips[0])
    if args.microphone_only:
        report["seconds"] = time.monotonic() - t0
        return

    reference = load_file(args.fp32_reference) if args.fp32_reference else None
    saved = {}
    talker_layers = tuple(model.config.talker_config["feature_layers"])
    decision_layers = tuple(model.config.duplex_config["decision"]["architecture"]["layers"])
    lm = model.thinker.model.language_model

    def full(history, layers=False):
        embeds = full_embeddings(model, history)
        out = lm(inputs_embeds=embeds, use_cache=False, output_hidden_states=layers)
        return embeds, out, model.get_output_embeddings()(out.last_hidden_state)

    chat = conversation(RecordingBackend)
    turns = [(None, clips[0]), ("OK?", None), (None, clips[1]), (None, clips[0][2560:])]
    prepared = [chat.prepare_user(text, audio=audio) for text, audio in turns]
    replies = ("Two.", "Yes.", "Poland.")
    candidate_rows = []
    talker_rows = []

    for index, (block, (text, audio)) in enumerate(zip(prepared, turns, strict=True)):
        result = chat.append_user(block, layers=decision_layers if audio is not None else (), all_logits=True)
        end = chat.backend.length
        if audio is not None:
            candidate_rows.append((index, chat.history, result))
        if index == 3:
            output = chat.start_reply()
            for position in range(end, end + 4):
                token = output.greedy()
                if token in chat.stop_tokens:
                    break
                output = chat.decode_token(token)
                features = executor.run("talker_features", main_talker_features, output, talker_layers)
                talker_rows.append((position, token, features))
            assert talker_rows, "The short fixture must exercise actual reply decoding"
            chat.finish_reply()
        else:
            chat.start_reply()
            for token in processor.tokenizer.encode(replies[index], add_special_tokens=False):
                chat.decode_token(token)
            chat.finish_reply()

    # Independently run stock HF text forward on the complete sequence, using the very
    # same media embeddings as the append path. This isolates differences in LM execution.
    _, teacher, logits = executor.run("full_teacher", full, chat.history, True)
    report["a"] = {
        "total_tokens": chat.backend.length,
        "new_blocks": [
            dict(start=left, end=right, **difference(got, logits[:, left:right]),
                 same_argmax=int(torch.count_nonzero(got.argmax(-1) == logits[:, left:right].argmax(-1))))
            for left, right, got in chat.backend.logit_blocks
        ],
    }
    report["a"]["tested_positions"] = sum(row["end"] - row["start"] for row in report["a"]["new_blocks"])
    assert report["a"]["tested_positions"] == chat.backend.length
    report["a"]["equal"] = all(row["equal"] for row in report["a"]["new_blocks"])

    def compare_features():
        rows = []
        for position, token, features in talker_rows:
            hs = {layer: teacher.hidden_states[layer][:, position:position + 1] for layer in (0, 16)}
            hs[24] = teacher.last_hidden_state[:, position:position + 1]
            expected = Step(logits[:, position:position + 1], hs)
            actual = chat.backend.decode_rows[position]
            rows.append(dict(
                position=position, token=token,
                **difference(features, main_talker_features(expected, talker_layers)),
                layers={layer: difference(actual.read_hidden(layer), expected.read_hidden(layer))
                        for layer in talker_layers},
            ))
        return rows

    report["d"] = {
        "reply_tokens": [token for _, token, _ in talker_rows],
        "rows": executor.run("teacher_features", compare_features),
    }
    report["d"]["equal"] = all(row["equal"] for row in report["d"]["rows"])

    def same_schedule_reference():
        cache = None
        rows = []
        reply_positions = {position for position, _, _ in talker_rows}
        for block, (start, stop, expected) in zip(chat.history, chat.backend.logit_blocks, strict=True):
            captures_reply = start in reply_positions
            out = lm(inputs_embeds=block_embeddings(model, block), past_key_values=cache,
                     use_cache=True, output_hidden_states=captures_reply)
            cache = out.past_key_values
            actual = model.get_output_embeddings()(out.last_hidden_state)
            row = dict(start=start, end=stop, **difference(actual, expected))
            if captures_reply:
                step = chat.backend.decode_rows[start]
                row["layers"] = {
                    layer: difference(
                        step.read_hidden(layer),
                        (out.last_hidden_state if layer == 24 else out.hidden_states[layer])[:, -1],
                    )
                    for layer in talker_layers
                }
            rows.append(row)
        return rows

    split_rows = executor.run("same_schedule_teacher", same_schedule_reference)
    report["same_schedule_control"] = {
        "logits_equal": all(row["equal"] for row in split_rows),
        "talker_layers_equal": all(
            layer["equal"] for row in split_rows for layer in row.get("layers", {}).values()
        ),
        "rows": split_rows,
    }

    if args.save_fp32:
        saved["logits"] = logits.contiguous()
        saved["tokens"] = torch.cat([block.token_ids for block in chat.history], dim=1)
    if reference is not None:
        all_ids = torch.cat([block.token_ids for block in chat.history], dim=1)
        assert torch.equal(all_ids, reference["tokens"]), "Precision arms must use identical positions and IDs"
        incremental = torch.cat([values for _, _, values in chat.backend.logit_blocks], dim=1)
        report["a"]["bf16_against_fp32"] = against_fp32(incremental, logits, reference["logits"])

    for position, token, features in talker_rows:
        hs = {layer: teacher.hidden_states[layer][:, position:position + 1] for layer in (0, 16)}
        hs[24] = teacher.last_hidden_state[:, position:position + 1]
        key = f"talker:{position}"
        full_features = main_talker_features(Step(logits[:, position:position + 1], hs), talker_layers)
        if args.save_fp32:
            saved[key] = full_features.clone().contiguous()
        if reference is not None:
            row = next(row for row in report["d"]["rows"] if row["position"] == position)
            row["bf16_against_fp32"] = against_fp32(features, full_features, reference[key])

    # Two independent sessions, only one sees the abandoned user block. Restore
    # the same snapshot twice to detect aliases between saved and working GDN state.
    control, branch = conversation(), conversation()
    for target in (control, branch):
        target.append_user(prepared[0])
        target.start_reply()
        target.decode_token(processor.tokenizer.encode("Two", add_special_tokens=False)[0])
        target.finish_reply()
    mark = branch.snapshot()
    control_out = control.append_user(prepared[2], layers=decision_layers, all_logits=True)
    answer = processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
    control.start_reply()
    control_next = control.decode_token(answer)
    checks = []
    for rejected in (prepared[1], prepared[3]):
        branch.append_user(rejected, layers=decision_layers)
        branch.start_reply()
        branch.decode_token(answer)
        branch.restore(mark)
        suffix = branch.append_user(prepared[2], layers=decision_layers, all_logits=True)
        branch.start_reply()
        step = branch.decode_token(answer)
        checks.append({
            "suffix": difference(suffix.logits, control_out.logits),
            "decode": difference(step.logits, control_next.logits),
            "decision_layers": {layer: difference(suffix.read_hidden(layer), control_out.read_hidden(layer))
                             for layer in decision_layers},
        })
        branch.restore(mark)
    report["b"] = {
        "reused_snapshot": checks,
        "equal": all(row["suffix"]["equal"] and row["decode"]["equal"]
                     and all(item["equal"] for item in row["decision_layers"].values()) for row in checks),
    }
    report["interrupt"] = check_interrupted_reply(conversation, prepared, answer)
    report["image"] = check_image(conversation, model)
    report["compaction"] = check_compaction(conversation, prepared, answer, decision_layers)
    report["ring"] = check_ring()
    args.output.write_text(json.dumps(report, indent=2) + "\n")

    candidate_results = []
    for index, history, step in candidate_rows:
        _, stock, _ = executor.run("candidate_teacher", full, history, True)
        expected = {layer: (stock.last_hidden_state if layer == model.config.thinker_config.text_config.num_hidden_layers
                            else stock.hidden_states[layer])[:, -1] for layer in decision_layers}
        comparisons = {}
        for layer in decision_layers:
            key = f"candidate:{index}:{layer}"
            if args.save_fp32:
                saved[key] = expected[layer].clone().contiguous()
            if reference is not None:
                comparisons[layer] = against_fp32(step.read_hidden(layer), expected[layer], reference[key])
        candidate_results.append(dict(
            turn=index + 1, tokens=sum(block.length for block in history),
            layers={layer: difference(step.read_hidden(layer), expected[layer]) for layer in decision_layers},
            bf16_against_fp32=comparisons,
        ))
    report["c"] = {
        "rounds": candidate_results,
        "equal": all(all(row["equal"] for row in turn["layers"].values()) for turn in candidate_results),
    }
    if args.save_fp32:
        save_file(saved, args.save_fp32)
    if reference is not None:
        comparisons = {
            "a": [report["a"]["bf16_against_fp32"]],
            "c": [pair for row in candidate_results for pair in row["bf16_against_fp32"].values()],
            "d": [row["bf16_against_fp32"] for row in report["d"]["rows"]],
        }
        report["bf16_gate"] = {
            key: {
                "same_order": all(pair["same_order"] for pair in pairs),
                "strict_nonincrease": all(pair["max_nonincrease"] for pair in pairs),
            }
            for key, pairs in comparisons.items()
        }
    if args.camera:
        report["camera"] = check_camera(conversation, model, processor, clips[0])
    report["seconds"] = time.monotonic() - t0


def check_camera(conversation, model, processor, wave):
    """Stock HF multimodal forward and greedy decode against live camera prefill."""
    chat = conversation()
    settings = CameraSettings(**model.config.duplex_config["camera"])
    wave = np.tile(wave, 4)
    pts = [0.0, 0.48, 0.96, 1.44, 2.0, 2.48]
    frames = np.random.default_rng(3).integers(0, 256, (len(pts), 56, 84, 3), dtype=np.uint8)
    from edgeinstant.hf.media_inputs import extract_audio
    from edgeinstant.hf.video_media import CameraAudio, video_blocks
    from edgeinstant.runtime.conversation import CameraFrame

    samples = [CameraFrame(round(t * 16000), frame) for frame, t in zip(frames, pts, strict=True)]
    cached = [chat.encode_camera_pair(first, last, settings)
              for first, last in zip(samples[::2], samples[1::2], strict=True)]
    waves = np.array_split(wave, 2)
    pieces = [chat.encode_audio(piece, 16000) for piece in waves]
    clips = tuple(extract_audio(processor.feature_extractor, [part])[0] for part in waves)
    clip = CameraAudio(tuple(map(len, waves)), tuple(piece.count for piece in pieces), clips[0].hop_length, clips)
    vision, blocks, times = video_blocks(
        processor.video_processor, frames, {"fps": settings.fps, "duration": len(wave) / 16000}, pts,
        settings.max_pixels, 1024, pad_frames=True,
    )
    inputs = dict(processor.camera_turn(clip, blocks, times, vision))
    prefix = torch.cat([block.token_ids for block in chat.history], dim=-1)
    for name, values in (("input_ids", prefix), ("attention_mask", torch.ones_like(prefix)),
                         ("mm_token_type_ids", torch.zeros_like(prefix))):
        inputs[name] = torch.cat((values, inputs[name]), dim=-1)

    block = chat.prepare_cached_camera(cached, origin=0, audio=pieces)
    if not torch.equal(inputs["input_ids"][:, prefix.shape[1]:], block.token_ids):
        raise AssertionError("Camera prompt differs between HF and the runtime")
    actual = chat.append_user(block, all_logits=True)
    positions = []

    def observe(_module, _args, kwargs):
        positions.append(kwargs["position_ids"][-3:])

    hook = model.thinker.model.language_model.register_forward_pre_hook(observe, with_kwargs=True)
    try:
        expected = model(**inputs).logits[:, prefix.shape[1]:]
    finally:
        hook.remove()
    matching_positions = torch.equal(
        positions[0][:, :, prefix.shape[1]:], block.rotary_positions + prefix.shape[1],
    )
    report = difference(actual.logits, expected)
    report["argmax_equal"] = int(actual.logits.argmax(-1).eq(expected.argmax(-1)).sum())
    single = conversation(system_prompt="")
    whole = single.append_user(single.backend.prepare(inputs), all_logits=True).logits[:, prefix.shape[1]:]
    same_schedule = difference(whole, expected)
    config = GenerationConfig(
        max_new_tokens=64, do_sample=False, num_beams=1, use_cache=True,
        eos_token_id=[], pad_token_id=processor.tokenizer.pad_token_id,
    )
    target = model.generate(**inputs, generation_config=config)
    target = target[0, inputs["input_ids"].shape[1]:].tolist()
    output = chat.start_reply()
    tokens = []
    for _ in range(64):
        token = output.greedy()
        tokens.append(token)
        output = chat.decode_token(token, layers=())
    return dict(prefill=report, same_schedule=same_schedule, mrope_equal=matching_positions,
                greedy_equal=tokens == target, greedy_tokens=64,
                hf_tokens=target, runtime_tokens=tokens, camera_tokens=block.length,
                video_tokens=int(inputs["mm_token_type_ids"].eq(2).sum()), pts=pts)


def check_interrupted_reply(conversation, prepared, extra_token):
    branch, control = conversation(), conversation()
    for chat in (branch, control):
        chat.append_user(prepared[0])
        chat.start_reply()
    spoken = "Yes."
    # Match the interrupted arm's replay call shape for exact arithmetic.
    control.backend.prefill(PreparedInput(torch.tensor([control.processor.tokenizer.encode(
        spoken, add_special_tokens=False
    )])))
    control.finish_reply()
    branch.decode_token(extra_token)
    branch.decode_token(extra_token)
    branch.interrupt(played_text=spoken)
    expected = control.append_user(prepared[1], all_logits=True)
    actual = branch.append_user(prepared[1], all_logits=True)
    return difference(actual.logits, expected.logits)


def check_image(conversation, model):
    chat = conversation()
    image = Image.new("RGB", (56, 56), color=(47, 96, 143))
    old_rope = model.thinker.model.rope_deltas
    chat.user("Color?", image=image)
    mark = chat.snapshot()
    chat.start_reply()
    result = chat.decode_token(chat.processor.tokenizer.encode("Blue", add_special_tokens=False)[0])
    chat.finish_reply()
    chat.restore(mark)
    chat.start_reply()
    repeat = chat.decode_token(chat.processor.tokenizer.encode("Blue", add_special_tokens=False)[0])
    assert model.thinker.model.rope_deltas is old_rope
    return {"snapshot_logits": difference(result.logits, repeat.logits),
            "model_rope_unchanged": True, "tokens": chat.backend.length}


def check_compaction(conversation, prepared, token, layers):
    def commit(chat, block):
        chat.append_user(block)
        chat.start_reply()
        chat.decode_token(token)
        chat.finish_reply()

    control = conversation()
    commit(control, prepared[2])
    chat = conversation(token_budget=control.backend.length)
    commit(chat, prepared[0])
    commit(chat, prepared[2])
    old = chat.snapshot()
    assert chat.compact_history() == 1
    assert chat.backend.length == control.backend.length
    assert chat.history[1] is prepared[2]
    try:
        chat.restore(old)
    except ValueError:
        pass
    else:
        raise AssertionError("Pre-compaction snapshot still works")
    reference = conversation(system_prompt="").backend
    for _ in reference.replay_history(control.history, block_tokens=chat.timing.history_block_tokens):
        pass
    fast = chat.snapshot().backend
    stock = reference.snapshot()
    assert fast.rotary_cursor == stock.rotary_cursor
    cache = {name: [difference(getattr(left, name), getattr(right, name))
                    for left, right in zip(fast.cache.layers, stock.cache.layers, strict=True)
                    if getattr(left, name, None) is not None]
             for name in ("keys", "values", "conv_states", "recurrent_states")}
    actual = chat.append_user(prepared[3], layers=layers, all_logits=True)
    expected = reference.prefill(prepared[3], layers=layers, positions=(-1,), all_logits=True)
    taps = {layer: difference(actual.hidden[layer], expected.hidden[layer]) for layer in layers}
    result = difference(actual.logits, expected.logits)
    return dict(result, cache=cache, decision_taps=taps, equal=result["equal"]
                and all(row["equal"] for values in cache.values() for row in values)
                and all(row["equal"] for row in taps.values()))


def check_ring():
    ring = MicrophoneRing(25, timing=timing())
    for index in range(25):
        assert ring.append(np.full(2560, index, dtype=np.float32)) == index
    try:
        ring.append(np.zeros(2560))
    except BufferError:
        pass
    else:
        raise AssertionError("Overflow silently overwrote audio")
    assert ring.read(0, 1)[0] == 0
    ring.release_before(1)
    assert ring.append(np.full(2560, 25, dtype=np.float32)) == 25
    assert np.array_equal(ring.state_window()[::2560], np.arange(2, 26))
    return "PASS"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=RELEASE, type=Path, required=RELEASE is None)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), required=True)
    parser.add_argument("--voice-fixtures", type=Path, default=VOICE_FIXTURES, required=VOICE_FIXTURES is None,
                        help="JSONL with an audio pathname for each speech fixture")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--microphone-only", action="store_true", help="Check only microphone input embeddings")
    parser.add_argument("--camera", action="store_true", help="Compare timestamped camera prefill and 64 greedy tokens")
    parser.add_argument("--save-fp32", type=Path)
    parser.add_argument("--fp32-reference", type=Path)
    args = parser.parse_args()
    if (args.save_fp32 and args.dtype != "float32") or (args.fp32_reference and args.dtype != "bfloat16"):
        parser.error("Save the reference in FP32 and consume it in BF16")
    if not 1 <= args.threads <= 16 or torch.cuda.is_available():
        parser.error("Use a CPU-only process with 1–16 threads")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    report = {
        "model": str(args.model),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "dtype": args.dtype,
        "threads": torch.get_num_threads(),
    }
    with torch.inference_mode():
        run(args, report)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    microphone = {key: stats["equal"] for key, stats in report["microphone_embeddings"].items()}
    print(json.dumps(microphone), flush=True)
    if args.microphone_only:
        raise SystemExit(0 if all(microphone.values()) else 1)
    summary = {key: report[key]["equal"] for key in ("a", "b", "c", "d")}
    print(json.dumps(summary), flush=True)
    fp32_maxima = {
        "a": max(row["max_abs"] for row in report["a"]["new_blocks"]),
        "c": max(row["max_abs"] for turn in report["c"]["rounds"] for row in turn["layers"].values()),
        "d": max(row["max_abs"] for row in report["d"]["rows"]),
    }
    if args.dtype == "float32":
        report["fp32_gate_1e-4"] = {key: maximum <= 1e-4 for key, maximum in fp32_maxima.items()}
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    # BF16 reports the ratio to whole-BF16 error and the strict non-increase check.
    controls = report["same_schedule_control"]
    exact_controls = (
        report["b"]["equal"], report["interrupt"]["equal"], report["compaction"]["equal"],
        report["image"]["snapshot_logits"]["equal"], controls["logits_equal"], controls["talker_layers_equal"],
    )
    fp32_pass = all(report.get("fp32_gate_1e-4", {}).values())
    bf16_pass = all(row["same_order"] for row in report.get("bf16_gate", {}).values())
    camera = report.get("camera")
    camera_pass = camera is None or (
        camera["mrope_equal"] and camera["greedy_equal"]
        and (args.dtype != "float32" or camera["prefill"]["max_abs"] <= 0.001)
    )
    if not all(microphone.values()) or not all(exact_controls) or not fp32_pass or not bf16_pass or not camera_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
