"""Create a vLLM view of an EdgeInstant HF checkpoint without copying weights."""

import argparse
import copy
import json
from pathlib import Path

from . import ARCHITECTURE

_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
_PROCESSOR_FILES = ("preprocessor_config.json", "processor_config.json", "image_processor")
from edgeinstant.hf.configuration_edgeinstant import validate_audio_layout

_AUDIO_FIELDS = ("audio_config", "projector_config", "audio_pad_id", "audio_special_ids")


def prepare(checkpoint: Path, output: Path):
    checkpoint = checkpoint.resolve()
    with (checkpoint / "config.json").open(encoding="utf-8") as stream:
        config = json.load(stream)
    if config["model_type"] != "edgeinstant":
        raise ValueError("Expected an EdgeInstant HF checkpoint")
    thinker = copy.deepcopy(config["thinker_config"])
    if thinker["vision_config"].get("deepstack_visual_indexes"):
        raise ValueError("EdgeInstant requires a vision tower without deepstack")
    validate_audio_layout(config)
    thinker["architectures"] = [ARCHITECTURE]
    for key in ("eos_token_id", "pad_token_id", "bos_token_id"):
        if config.get(key) is not None:
            thinker[key] = thinker["text_config"][key] = config[key]
    for key in _AUDIO_FIELDS:
        thinker[key] = config[key]
    index_file = checkpoint / "model.safetensors.index.json"
    if index_file.is_file():
        with index_file.open(encoding="utf-8") as stream:
            shards = sorted(set(json.load(stream)["weight_map"].values()))
        weights = [index_file.name, *shards]
    else:
        weights = ["model.safetensors"]
    hf_files = ("config.json", *_TOKENIZER_FILES, *_PROCESSOR_FILES)
    for name in (*weights, *hf_files, "generation_config.json"):
        if not (checkpoint / name).exists():
            raise FileNotFoundError(checkpoint / name)

    output.mkdir(parents=True)
    assets = output / "hf"
    assets.mkdir()
    for name in hf_files:
        source = checkpoint / name
        (assets / name).symlink_to(source, target_is_directory=source.is_dir())
    for name in (*weights, *_TOKENIZER_FILES, "generation_config.json"):
        (output / name).symlink_to(checkpoint / name)
    (output / "config.json").write_text(json.dumps(thinker, indent=2) + "\n", encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(prepare(args.checkpoint, args.output))


if __name__ == "__main__":
    main()
