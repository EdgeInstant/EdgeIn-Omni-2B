"""Serve an EdgeInstant checkpoint with vLLM's OpenAI-compatible API.

Usage: edgeinstant-vllm-serve CHECKPOINT [vLLM serve options]

CHECKPOINT is an EdgeInstant HF checkpoint or a view made by edgeinstant-vllm-prepare.
ENGINE_OPTIONS provide the default server settings. Options given
on the command line follow them and take precedence.
"""

import atexit
import json
from pathlib import Path
import shutil
import sys
import tempfile

# vLLM 0.24 loads TileLang's CUDA runtime stub, which lacks functions FlashInfer needs.
# Importing FlashInfer's CUDA IPC module first binds the full runtime.
from flashinfer.comm.cuda_ipc import cudart  # noqa: F401

from . import ARCHITECTURE, register
from .prepare import prepare

# vLLM may start its engine in a fresh interpreter, which imports this module again.
register()

ENGINE_OPTIONS = (
    "--served-model-name", "edgeinstant",
    "--tokenizer-mode", "edgeinstant",
    "--generation-config", "vllm",
    "--dtype", "bfloat16",
    "--max-model-len", "32768",
    "--max-num-seqs", "8",
    "--max-num-batched-tokens", "4096",
    "--gdn-prefill-backend", "triton",
    "--mamba-ssm-cache-dtype", "float32",
    "--compilation-config", '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}',
    "--skip-mm-profiling",
    "--mm-processor-cache-gb", "0",
    "--no-enable-prefix-caching",
    "--enable-auto-tool-choice",
    "--tool-call-parser", "qwen3_coder",
)


def model_view(checkpoint):
    """Return a directory vLLM can load, preparing a temporary symlink view if needed."""
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    if ARCHITECTURE in config.get("architectures", ()):
        return checkpoint
    work = Path(tempfile.mkdtemp(prefix="edgeinstant-vllm-"))
    atexit.register(shutil.rmtree, work, ignore_errors=True)
    return prepare(checkpoint, work / "model")


def serve_args(argv):
    """Parse CHECKPOINT and overrides into vLLM serve arguments."""
    from vllm.entrypoints.openai.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    if not argv or argv[0].startswith("-"):
        raise SystemExit(__doc__)
    model = model_view(Path(argv[0]).resolve())
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["--model", str(model), *ENGINE_OPTIONS, *argv[1:]])
    validate_parsed_serve_args(args)
    return args


def main():
    import uvloop
    from vllm.entrypoints.openai.api_server import run_server

    uvloop.run(run_server(serve_args(sys.argv[1:])))


if __name__ == "__main__":
    main()
