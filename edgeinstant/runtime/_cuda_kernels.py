"""CUDA primitives adapted from the EdgeInstant INT8 engine (Apache-2.0)."""

import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import torch

CUDA_SRC = (Path(__file__).with_name("cuda") / "kernels.cu").read_text(encoding="utf-8")


def load_kernels(device, build_root=None):
    """Compile for the selected device in a child so build settings stay local."""
    major, minor = torch.cuda.get_device_capability(device)
    root = Path(build_root or os.environ.get("EDGEINSTANT_KERNEL_DIR", Path.home() / ".cache/edgeinstant_kernels"))
    build_id = hashlib.sha256(CUDA_SRC.encode()).hexdigest()[:12]
    name = f"ei_cuda_{major}{minor}_{build_id}"
    build = root / f"torch-{torch.__version__}-py{sys.version_info.major}{sys.version_info.minor}" / name
    build.mkdir(parents=True, exist_ok=True)
    library = build / f"{name}.so"
    # The child imports the library after Ninja returns. Publish its marker after
    # that succeeds so a concurrent load never opens an incomplete link output.
    if not (build / "ready").is_file():
        env = {
            **os.environ,
            "TORCH_CUDA_ARCH_LIST": f"{major}.{minor}",
            "MAX_JOBS": os.environ.get("EDGEINSTANT_BUILD_JOBS", "2"),
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""),
        }
        compiled = subprocess.run(
            [sys.executable, __file__, name, str(build)], env=env,
            capture_output=True, text=True,
        )
        if compiled.returncode:
            raise RuntimeError(f"CUDA kernel build failed:\n{compiled.stdout}{compiled.stderr}")
    spec = importlib.util.spec_from_file_location(name, library)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load CUDA kernels from {library}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compile(name, build):
    from torch.utils.cpp_extension import load_inline

    load_inline(name=name, cpp_sources="", cuda_sources=CUDA_SRC, build_directory=build,
                extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"])
    (Path(build) / "ready").touch()


if __name__ == "__main__":
    _compile(*sys.argv[1:])
