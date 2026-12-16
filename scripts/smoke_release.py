#!/usr/bin/env python3
"""Load finished BF16 or CUDA INT8 packages offline and exercise their public entry points."""

import argparse
import asyncio
import json
import os
import re
from pathlib import Path
import sys
import time
import traceback


def check_packed_loading(package):
    """Both Transformers auto classes must refuse packed integer weights."""
    from transformers import AutoModel, AutoModelForCausalLM

    for auto in (AutoModel, AutoModelForCausalLM):
        try:
            auto.from_pretrained(package, trust_remote_code=True, local_files_only=True)
        except ValueError as error:
            if "edgeinstant.runtime.load" not in str(error):
                raise
        else:
            raise AssertionError(f"{auto.__name__} silently loaded INT8 weights")


def check_model(model, processor, device):
    import torch

    assert {param.device.type for param in model.parameters()} == {device}
    assert model.get_input_embeddings().weight.dtype == torch.bfloat16
    dtypes = {name: sorted({str(param.dtype) for param in getattr(model, name).parameters()})
              for name in ("audio_tower", "align", "audio_special")}
    assert all(values == ["torch.float32"] for values in dtypes.values())
    return {"processor": type(processor).__name__, "model": type(model).__name__,
            "audio_dtypes": dtypes}


def thinker_smoke(processor, model, report):
    from PIL import Image
    import torch

    image = Image.new("RGB", (112, 112), "red")
    for label, text, media in (
        ("text", "What is the capital of France?", {}),
        ("image", "What color is this image? Answer with one word.", {"images": image}),
    ):
        inputs = processor(text=text, return_tensors="pt", **media)
        assert ("pixel_values" in inputs) == bool(media)
        if media:
            assert inputs["image_grid_thw"].shape == (1, 3)
            assert (inputs["mm_token_type_ids"] == 1).any()
        with torch.inference_mode():
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits
            assert logits.device.type == "cpu" and torch.isfinite(logits).all()
            output = model.generate(**inputs, max_new_tokens=12, do_sample=False)
        generated = output[0, inputs.input_ids.shape[-1]:]
        answer = processor.decode(generated, skip_special_tokens=True).strip()
        assert generated.numel() > 0 and answer
        report[label] = {"status": "PASS", "input_tokens": inputs.input_ids.shape[-1],
                         "generated_tokens": generated.numel(), "answer": answer}
        if media:
            report[label]["image_grid_thw"] = inputs["image_grid_thw"].tolist()


def readme_example(package, section):
    readme = package / "README.md"
    body = re.search(rf"^#{{2,3}} {section}\n(.*?)(?=^#{{2,3}} |\Z)", readme.read_text(), re.M | re.S)
    code, = re.findall(r"^```python\n(.*?)^```$", body[1], re.M | re.S)
    namespace = {}
    previous = Path.cwd()
    try:
        if section == "Python":
            assert f'load("./{package.name}")' in code
        os.chdir(package.parent if section == "Python" else package)
        exec(compile(code, str(readme), "exec"), namespace)
    finally:
        os.chdir(previous)
    return namespace


def duplex_smoke(package, report):
    import numpy as np

    namespace = readme_example(package, "Python")
    runtime, session, events = (namespace[key] for key in ("runtime", "session", "events"))
    microphone = runtime.session().feed(np.zeros(runtime.timing.frame_samples, dtype=np.float32))
    assert all(event["type"] != "error" for event in microphone)
    assert not session.failed and all(event["type"] != "error" for event in events)
    pcm = [event["pcm"] for event in events if event["type"] == "audio"]
    assert pcm and all(np.isfinite(frame).all() for frame in pcm)
    end = events[-1]
    assert end["type"] == "end"
    assert end["played_samples"] == sum(len(frame) for frame in pcm) and end["text"]
    report["duplex"] = {"status": "PASS", "pcm_samples": end["played_samples"], "text": end["text"]}
    return runtime


async def run_client(source, *args):
    process = await asyncio.create_subprocess_exec(
        sys.executable, *args, cwd=source, stdout=asyncio.subprocess.PIPE,
    )
    try:
        stdout, _ = await process.communicate()
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    transcript = stdout.decode().strip()
    assert process.returncode == 0 and transcript, transcript
    return transcript


async def server_smoke(package, question, output):
    """Exercise the installed CLI, the browser page and the documented WebSocket client."""
    import aiohttp

    source = Path(__file__).resolve().parents[1]
    readme = (package / "README.md").read_text(encoding="utf-8")
    command, = re.findall(r"^(edgeinstant-server --bundle \S+)$", readme, re.M)
    cli, flag, directory = command.split()
    assert directory == f"./{package.name}"
    client, = re.findall(r"^python (examples/tool_call_client.py)$", readme, re.M)
    origin = "http://127.0.0.1:18611"
    assert origin in readme
    async with aiohttp.ClientSession(origin) as http:
        try:
            async with http.get("/healthz"):
                raise RuntimeError(f"Close the service on {origin} before running --server")
        except aiohttp.ClientConnectorError:
            pass
        server = await asyncio.create_subprocess_exec(
            Path(sys.executable).with_name(cli), flag, directory, cwd=package.parent,
        )
        print(f"Server pid={server.pid}", flush=True)
        try:
            while server.returncode is None:
                try:
                    async with http.get("/readyz") as ready:
                        if ready.status == 200:
                            break
                        assert ready.status == 503
                except aiohttp.ClientConnectorError:
                    pass
                await asyncio.sleep(0.5)
            else:
                raise RuntimeError(f"Server exited with status {server.returncode}")
            for path in ("/healthz", "/"):
                async with http.get(path) as response:
                    assert response.status == 200 and await response.read()
            transcript = await run_client(source, client)
            assert "get_local_time →" in transcript, transcript
            result = {"command": command, "origin": origin, "transcript": transcript}
            if question:
                import wave

                stream, = re.findall(r"^python (examples/stream_wav.py) question.wav --output streamed.wav$", readme, re.M)
                path = output.parent / "streamed.wav"
                result["spoken_answer"] = await run_client(source, stream, question, "--output", path)
                with wave.open(str(path), "rb") as recording:
                    result["reply_frames"] = recording.getnframes()
                    assert recording.getnframes() > 0
            return result
        finally:
            if server.returncode is None:
                server.terminate()
            await server.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--receipt", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--server", action="store_true", help="Start the installed CLI and check the browser and WebSocket examples")
    mode.add_argument("--transformers-only", action="store_true", help="Check BF16 text and image inputs without the voice runtime")
    parser.add_argument("--question", type=Path, help="With --server, stream one WAV and save the reply beside the receipt")
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 17))
    args = parser.parse_args()
    package = args.package.resolve(strict=True)
    output = args.receipt.resolve()
    if args.question and not args.server:
        parser.error("--question requires --server")
    question = args.question.resolve(strict=True) if args.question else None
    packed = (package / "quantization.json").is_file()
    if packed and args.transformers_only:
        parser.error("--transformers-only requires the BF16 model")
    device = "cuda" if packed else "cpu"
    if not packed and not args.server:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.update(
        OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
        OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
    )
    sys.dont_write_bytecode = True

    import torch
    if args.server and torch.cuda.is_available():
        device = "cuda"
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    report = {"package": package.name, "status": "FAIL", "device": device, "threads": args.threads}
    start = time.monotonic()
    try:
        if packed:
            check_packed_loading(package)
            report["reject_packed_auto_models"] = "PASS"
        if packed and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the INT8 package")
        assert "duplex_config" in json.loads((package / "config.json").read_text())
        if args.server:
            report["websocket"] = asyncio.run(asyncio.wait_for(server_smoke(package, question, output), timeout=600))
            report["status"] = "PASS"
            return
        assert not (package / "edgeinstant").exists()
        if not packed:
            example = readme_example(package, "Local inference")
            model, processor = example["model"], example["processor"]
            generated = example["sequence"][example["inputs"].input_ids.numel():]
            answer = processor.decode(generated, skip_special_tokens=True).strip()
            assert answer
            report["text_example"] = {"answer": answer, "seconds": time.monotonic() - start}
            report["transformers"] = check_model(model, processor, device)
            thinker_smoke(processor, model, report)
            if args.transformers_only:
                report["status"] = "PASS"
                return
            del model, processor, example
        from edgeinstant import runtime as installed

        report["runtime_path"] = installed.__file__
        runtime = duplex_smoke(package, report)
        report["hf"] = check_model(runtime.model, runtime.processor, device)
        report["status"] = "PASS"
    except Exception:
        report["error"] = traceback.format_exc()
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - start
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
