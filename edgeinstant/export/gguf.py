#!/usr/bin/env python3
# Conversion uses llama.cpp's convert_hf_to_gguf.py (MIT).
"""Convert a local EdgeInstant HF Thinker into llama.cpp text and vision artifacts."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys

from safetensors import safe_open
from safetensors.torch import save_file

FORMATS = ("Q8_0", "Q4_K_M")


def stage_qwen35(package, stage):
    stage.mkdir(parents=True)
    config = json.loads((package / "config.json").read_text())
    if config.get("model_type") != "edgeinstant":
        raise ValueError("Expected an EdgeInstant HF release")
    thinker = copy.deepcopy(config["thinker_config"])
    thinker.update(model_type="qwen3_5", architectures=["Qwen3_5ForConditionalGeneration"])
    thinker["text_config"]["mtp_num_hidden_layers"] = 0
    for key in ("eos_token_id", "pad_token_id", "bos_token_id"):
        if config.get(key) is not None:
            thinker[key] = thinker["text_config"][key] = config[key]
    (stage / "config.json").write_text(json.dumps(thinker, indent=2) + "\n")
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        shutil.copyfile(package / name, stage / name)
    shutil.copyfile(package / "image_processor/preprocessor_config.json", stage / "preprocessor_config.json")

    index = json.loads((package / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "thinker."
    kept = {key: name for key, name in index.items() if key.startswith(
        ("thinker.model.language_model.", "thinker.model.visual.")
    ) or key == "thinker.lm_head.weight"}
    required = ("thinker.model.language_model.embed_tokens.weight", "thinker.model.visual.patch_embed.proj.weight")
    if not all(key in kept for key in required):
        raise ValueError("Missing Thinker text or vision weights")
    tensors = {}
    for shard in sorted(set(kept.values())):
        with safe_open(package / shard, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if kept.get(key) == shard:
                    tensors[key.removeprefix(prefix)] = handle.get_tensor(key)
    save_file(tensors, stage / "model.safetensors", metadata={"format": "pt"})


def convert(package, llama_cpp, quantize, output, *, threads, quantize_only=False):
    text = output / "edgeinstant-thinker-f16.gguf"
    visual = output / "mmproj-edgeinstant-vision-f16.gguf"
    targets = {quant: output / f"edgeinstant-thinker-{quant.lower()}.gguf" for quant in FORMATS}
    for target in targets.values():
        if target.exists():
            raise FileExistsError(target)
    if not quantize.is_file():
        raise FileNotFoundError(quantize)
    if quantize_only:
        for source in (text, visual):
            if not source.is_file():
                raise FileNotFoundError(source)
    else:
        converter = llama_cpp / "convert_hf_to_gguf.py"
        if not converter.is_file():
            raise FileNotFoundError(converter)
        output.mkdir(parents=True)
        stage = output.parent / f"{output.name}-hf-intermediate"
        stage_qwen35(package, stage)
        base = [sys.executable, str(converter), str(stage), "--outtype", "f16"]
        subprocess.run([*base, "--no-mtp", "--outfile", str(text)], check=True)
        subprocess.run([*base, "--mmproj", "--outfile", str(visual)], check=True)

    for quant, target in targets.items():
        subprocess.run([str(quantize), str(text), str(target), quant, str(threads)], check=True)
    for name in ("LICENSE", "LICENSE-CODE", "NOTICE", "chat_template.jinja"):
        shutil.copyfile(package / name, output / name)
    ggufs = {path.name: path.stat().st_size for path in (text, visual, *targets.values())}
    if min(ggufs.values()) <= 0:
        raise ValueError("Incomplete GGUF output")
    (output / "manifest.json").write_text(json.dumps({
        "source": package.name, "vision_projector": visual.name, "bytes": ggufs,
    }, indent=2) + "\n")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--llama-cpp", type=Path, help="Checkout with the HF converter")
    parser.add_argument("--quantize-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--quantize-only", action="store_true", help="Reuse the existing F16 model and mmproj in --out")
    args = parser.parse_args()
    if not args.quantize_only and args.llama_cpp is None:
        parser.error("--llama-cpp is required for HF conversion")
    if args.threads < 1:
        parser.error("--threads must be positive")
    llama_cpp = args.llama_cpp.resolve() if args.llama_cpp else None
    convert(args.model.resolve(), llama_cpp, args.quantize_bin.resolve(), args.out.resolve(),
            threads=args.threads, quantize_only=args.quantize_only)


if __name__ == "__main__":
    main()
