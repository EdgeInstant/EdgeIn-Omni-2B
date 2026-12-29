<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.png">
  <img src="docs/assets/logo-light.png" alt="EdgeInstant" width="520">
</picture>

# EdgeIn-Omni-2B

**An on-device, full-duplex omni model that runs in real time on a $100 board**

🤗 [Hugging Face](https://huggingface.co/EdgeInstant/EdgeIn-Omni-2B) · 🤖 [ModelScope](https://modelscope.cn/models/EdgeInstant/EdgeIn-Omni-2B) · 📊 [Evaluation](docs/release/evaluation.md) · 🚀 [Quick start](#quick-start) · [中文](README.zh-CN.md)

<a href="docs/assets/demo.mp4"><img src="docs/assets/demo-cover.jpg" alt="Watch the demo" width="760"></a>

</div>

EdgeIn-Omni-2B is an open on-device foundation model from EdgeInstant. It takes text, speech, images and video as input, produces text and speech, and supports full-duplex conversation. Real-time dialogue needs less than 1 TOPS of compute and less than 20 GB/s of memory bandwidth, and it already runs on ten edge platforms.

## Highlights

- 📱 **Real time on low-cost hardware.** Average response delay is 0.8 to 1.4 s on the Rockchip RK3576 board (CNY 726, about $100) and 0.5 to 0.7 s on the RK3588 (CNY 1,109). Perception, reasoning and speech generation all run locally, so user data stays on the device.
- 🎙️ **Full duplex driven by meaning.** The model keeps processing the user's speech while it talks, and tells backchannels, interruptions and new questions apart. It handles 86% of interruptions correctly on Full-Duplex-Bench v1.5, compared with 72% for Sophon-Realtime-4B and 56% for MiniCPM-o 4.5.
- 🏆 **The strongest omni model at 2B.** It outperforms LFM3-Omni-2B on 63 of 72 public benchmarks, and Qwen2.5-Omni-7B, which has 10.7B parameters, on 41 of 70.
- 👂 **Speech recognition ahead of a 9B model.** It reaches 0.79% character error rate on AISHELL-1 and outperforms MiniCPM-o 4.5 on 12 of 16 recognition results. On AMI, Earnings22 and TED-LIUM it has the lowest error of all compared models.
- 🛠️ **Tool calling during live conversation.** It scores 82.5 on BFCL v4 single-turn function calling, 11 points above LFM3-Omni-2B. The model calls tools directly in a voice session and speaks the result.

## On-device performance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/boards-en-dark.svg">
  <img src="docs/assets/boards-en-light.svg" alt="Price and response delay on ten edge platforms" width="860">
</picture>

Delays are averages measured on each platform, and prices are reference prices for the board or device. The open release contains the model weights and a reference runtime for NVIDIA GPUs. The platforms above run inference programs optimized for each chip. For chip adaptation and partnership, contact contact@edgeinstant.com.

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-en-dark.svg">
  <img src="docs/assets/architecture-en-light.svg" alt="Architecture of EdgeIn-Omni-2B" width="860">
</picture>

Conventional voice assistants cascade speech recognition, a language model and speech synthesis. Delay adds up across the stages, acoustic information is lost in transcription, and turn-taking relies on whether there is sound. EdgeIn-Omni-2B uses an end-to-end Encoder-Thinker-Talker architecture. Text, speech, images and video are aligned in one representation space, and the Talker generates speech directly. The full-duplex engine monitors the input while the model speaks and decides whether to continue, stop or answer a new question.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/duplex-en-dark.svg">
  <img src="docs/assets/duplex-en-light.svg" alt="Excerpt from a real conversation" width="860">
</picture>

## Evaluation

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wins-en-dark.svg">
  <img src="docs/assets/wins-en-light.svg" alt="Benchmarks on which EdgeIn-Omni-2B outperforms each model" width="860">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/best-en-dark.svg">
  <img src="docs/assets/best-en-light.svg" alt="Selected benchmarks" width="860">
</picture>

All 72 results are in the [evaluation document](docs/release/evaluation.md).

## Models

| Model | Use | Size | Memory | Download |
|:--|:--|--:|--:|:--|
| **EdgeIn-Omni-2B** | All features, including Transformers and vLLM | 6.9 GB | 7.1 GB | [Hugging Face](https://huggingface.co/EdgeInstant/EdgeIn-Omni-2B) · [ModelScope](https://modelscope.cn/models/EdgeInstant/EdgeIn-Omni-2B) |
| **EdgeIn-Omni-2B-INT8** | Voice conversation with less memory, using the bundled runtime | 3.5 GB | 5.1 GB | [Hugging Face](https://huggingface.co/EdgeInstant/EdgeIn-Omni-2B-INT8) · [ModelScope](https://modelscope.cn/models/EdgeInstant/EdgeIn-Omni-2B-INT8) |

Both have 3.0B parameters in total, including 0.4B for speech generation. GPU memory is measured during one voice conversation. Long conversations with the camera on peak at 7.6 GB and 5.8 GB. If an 8 GB card also drives a display, use the INT8 version. The INT8 version runs only in the bundled runtime and does not support Transformers or vLLM.

## Quick start

### Voice conversation

Requirements: Python 3.10 to 3.14, an NVIDIA GPU, a C++ compiler and the CUDA Toolkit.

```sh
git clone https://github.com/EdgeInstant/EdgeIn-Omni-2B.git && cd EdgeIn-Omni-2B
pip install ".[server]"
hf download EdgeInstant/EdgeIn-Omni-2B --local-dir EdgeIn-Omni-2B
edgeinstant-server --bundle ./EdgeIn-Omni-2B
```

Open <http://127.0.0.1:18611>, connect and pick a microphone button. With headphones you can interrupt the model at any time. Through speakers, the page stops listening while the model talks, and **Interrupt** cuts it off. The first start compiles CUDA kernels and takes about two minutes.

### Transformers

```python
from PIL import Image
from transformers import AutoModel, AutoProcessor

name = "./EdgeIn-Omni-2B"  # or the model ID "EdgeInstant/EdgeIn-Omni-2B"
processor = AutoProcessor.from_pretrained(name, trust_remote_code=True)
model = AutoModel.from_pretrained(name, trust_remote_code=True, dtype="auto").eval().to("cuda")

image = Image.open("photo.jpg").convert("RGB")
inputs = processor(images=image, text="What is in this picture?", return_tensors="pt").to("cuda")
output = model.generate(**inputs, max_new_tokens=128)
print(processor.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

### vLLM

```sh
pip install ".[vllm]"
edgeinstant-vllm-serve ./EdgeIn-Omni-2B --port 8000
```

### More

| Task | Reference |
|:--|:--|
| Add tools to a live conversation | [`examples/tool_call_client.py`](examples/tool_call_client.py) |
| Stream audio from a file or device | [`examples/stream_wav.py`](examples/stream_wav.py) |
| Run a voice session in Python | [`examples/voice_session.py`](examples/voice_session.py) |
| Use the OpenAI Realtime protocol | [`docs/release/duplex.md`](docs/release/duplex.md) |
| Ask about a video over HTTP | [`docs/release/http.md`](docs/release/http.md) |
| Use chat, audio, video and tools with Transformers | [`edgeinstant/hf`](edgeinstant/hf/README.md) |
| Send images, audio and video to vLLM | [`edgeinstant/vllm_plugin`](edgeinstant/vllm_plugin/README.md) |
| Run it with llama.cpp or Docker | [GGUF](docs/release/gguf.md) · [Docker](docs/release/docker.md) |

## Contact

Technical questions, chip adaptation and partnership: contact@edgeinstant.com. Careers: hire@edgeinstant.com.

## License and citation

Code: [Apache 2.0](LICENSE). Weights: [CC BY-NC-SA 4.0](LICENSE-WEIGHTS), for non-commercial use. EdgeIn-Omni-2B is based on Qwen3.5-2B.

```bibtex
@misc{edgein-omni-2b,
  title  = {EdgeIn-Omni-2B},
  author = {{EdgeInstant Team}},
  year   = {2026},
  url    = {https://github.com/EdgeInstant/EdgeIn-Omni-2B}
}
```
