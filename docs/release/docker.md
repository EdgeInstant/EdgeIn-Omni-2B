# EdgeInstant containers

## Duplex voice server

With Docker and NVIDIA Container Toolkit installed, put the local model in
`./EdgeIn-Omni-2B`. From the source root, build and start the server in one command.

```sh
docker build -f docker/Dockerfile.duplex -t edgeinstant-duplex . && \
  docker run --rm --gpus device=0 -p 127.0.0.1:18611:18611 \
    -v "$PWD/EdgeIn-Omni-2B:/model:ro" edgeinstant-duplex
```

When [the readiness check](http://127.0.0.1:18611/readyz) returns 200, open
[the voice demo](http://127.0.0.1:18611). The image includes the Python runtime. Model weights stay on the host.

For a smaller download and less GPU memory, use `EdgeIn-Omni-2B-INT8`.

For INT8, run the same image with the INT8 model directory. The first run
compiles the kernels with `nvcc`, which takes about two minutes. The cache volume
below keeps them for the next run. In this image, set
`CPLUS_INCLUDE_PATH=/usr/local/lib/python3.12/dist-packages/nvidia/cu13/include`
so the C++ compiler can find `cusparse.h` and the other CUDA headers installed by pip.

```sh
docker run --rm --gpus device=0 -p 127.0.0.1:18611:18611 \
  -e CPLUS_INCLUDE_PATH=/usr/local/lib/python3.12/dist-packages/nvidia/cu13/include \
  -e EDGEINSTANT_KERNEL_DIR=/kernels -v edgeinstant-kernels:/kernels \
  -v "$PWD/EdgeIn-Omni-2B-INT8:/model:ro" edgeinstant-duplex
```

## Local Transformers checks

From the source root, run the text and image checks against a local `EdgeIn-Omni-2B` directory. The report stays in `./reports/smoke.json` after the container exits.

```sh
docker build -f docker/Dockerfile.hf -t edgeinstant-hf .
mkdir -p reports
docker run --rm --network none -v "$PWD/EdgeIn-Omni-2B:/model:ro" \
  -v "$PWD/reports:/reports" edgeinstant-hf /model --receipt /reports/smoke.json
```

## vLLM

The image runs `edgeinstant.vllm_plugin.serve`, the same entry point as `edgeinstant-vllm-serve`. Pass vLLM overrides after the mounted model path.

```sh
docker build -f docker/Dockerfile.vllm -t edgeinstant-vllm .
docker run --rm --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
  -v "$PWD/EdgeIn-Omni-2B:/model:ro" edgeinstant-vllm
python examples/vllm_tool_client.py --url http://127.0.0.1:8000/v1
```

The client requests a structured inventory lookup, runs the tool locally, returns its result to the service, and checks the model's final reply.
