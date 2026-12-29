<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.png">
  <img src="docs/assets/logo-light.png" alt="EdgeInstant" width="520">
</picture>

# EdgeIn-Omni-2B

**可在百元级开发板上实时运行的端侧全模态、全双工基座模型**

🤗 [Hugging Face](https://huggingface.co/EdgeInstant/EdgeIn-Omni-2B) · 🤖 [ModelScope](https://modelscope.cn/models/EdgeInstant/EdgeIn-Omni-2B) · 📊 [评测](docs/release/evaluation.zh-CN.md) · 🚀 [快速开始](#快速开始) · [English](README.md)

<a href="docs/assets/demo.mp4"><img src="docs/assets/demo-cover.jpg" alt="观看演示" width="760"></a>

</div>

EdgeIn-Omni-2B 是边缘瞬智开源的端侧全模态、全双工基座模型，支持文字、语音、图像和视频输入，输出文字和语音。实时对话所需算力不到 1 TOPS，内存带宽不到 20 GB/s，目前已适配 10 款端侧平台。

## 亮点

- 📱 **低成本硬件上的实时对话**：在 726 元的瑞芯微 RK3576 开发板上，平均响应延迟为 0.8–1.4 秒；在 1,109 元的 RK3588 上为 0.5–0.7 秒。感知、推理和语音生成均在本地完成，用户数据留在设备上。
- 🎙️ **语义驱动的全双工**：模型在说话的同时持续理解用户语音，能够区分附和、打断和新问题。在 Full-Duplex-Bench v1.5 上，对打断的正确应答率为 86%，高于 Sophon-Realtime-4B（72%）和 MiniCPM-o 4.5（56%）。
- 🏆 **2B 级最强全模态模型**：在 72 项公开评测中，63 项超过 LFM3-Omni-2B；与总参数 10.7B 的 Qwen2.5-Omni-7B 相比，70 项中有 41 项更优。
- 👂 **语音识别超越 9B 模型**：AISHELL-1 字错误率为 0.79%，16 项识别成绩中有 12 项优于 MiniCPM-o 4.5。在 AMI、Earnings22 和 TED-LIUM 上，错误率为所有对比模型中最低。
- 🛠️ **对话中的工具调用**：BFCL v4 单轮函数调用得分 82.5，比 LFM3-Omni-2B 高 11 分。模型可在实时语音对话中直接调用工具，并用语音播报结果。

## 端侧性能

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/boards-zh-dark.svg">
  <img src="docs/assets/boards-zh-light.svg" alt="10 款端侧平台的价格和响应延迟" width="860">
</picture>

延迟为各平台实测的平均响应延迟，价格为开发板或整机的参考价。目前开源的内容包括模型权重和 NVIDIA GPU 上的参考运行时；上述端侧平台使用针对各芯片优化的推理程序，芯片适配与商务合作请联系 contact@edgeinstant.com。

## 模型架构

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-zh-dark.svg">
  <img src="docs/assets/architecture-zh-light.svg" alt="EdgeIn-Omni-2B 架构" width="860">
</picture>

传统语音助手多采用“语音识别—大模型—语音合成”的级联方案：各环节延迟累加，声学信息在转写中丢失，轮次判断也只能依赖有没有声音。EdgeIn-Omni-2B 采用端到端的 Encoder-Thinker-Talker 架构，将文字、语音、图像和视频对齐到同一表征空间，由 Talker 直接生成语音。自研全双工引擎在模型说话时持续监听，判断应当继续、停止还是回答新问题。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/duplex-zh-dark.svg">
  <img src="docs/assets/duplex-zh-light.svg" alt="真实对话片段" width="860">
</picture>

## 评测

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wins-zh-dark.svg">
  <img src="docs/assets/wins-zh-light.svg" alt="优于各模型的评测项数" width="860">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/best-zh-dark.svg">
  <img src="docs/assets/best-zh-light.svg" alt="代表性评测对比" width="860">
</picture>

全部 72 项成绩见[评测文档](docs/release/evaluation.zh-CN.md)。

## 模型下载

| 模型 | 用途 | 大小 | 显存 | 下载 |
|:--|:--|--:|--:|:--|
| **EdgeIn-Omni-2B** | 全部功能，支持 Transformers 和 vLLM | 6.9 GB | 7.1 GB | [Hugging Face](https://huggingface.co/EdgeInstant/EdgeIn-Omni-2B) · [ModelScope](https://modelscope.cn/models/EdgeInstant/EdgeIn-Omni-2B) |
| **EdgeIn-Omni-2B-INT8** | 语音对话，显存占用更低，使用自带运行时加载 | 3.5 GB | 5.1 GB | [Hugging Face](https://huggingface.co/EdgeInstant/EdgeIn-Omni-2B-INT8) · [ModelScope](https://modelscope.cn/models/EdgeInstant/EdgeIn-Omni-2B-INT8) |

总参数 3.0B，其中语音生成部分 0.4B。显存为单路语音对话时的占用。开启摄像头长时间对话时，两个版本的峰值分别为 7.6 GB 和 5.8 GB。8 GB 显卡如果同时接显示器，建议使用 INT8 版。INT8 版仅支持自带运行时，不支持 Transformers 和 vLLM。

## 快速开始

### 语音对话

环境要求：Python 3.10–3.14、NVIDIA GPU、C++ 编译器和 CUDA Toolkit。

```sh
git clone https://github.com/EdgeInstant/EdgeIn-Omni-2B.git && cd EdgeIn-Omni-2B
pip install ".[server]"
pip install modelscope
modelscope download --model EdgeInstant/EdgeIn-Omni-2B --local_dir EdgeIn-Omni-2B
edgeinstant-server --bundle ./EdgeIn-Omni-2B
```

服务启动后，打开 <http://127.0.0.1:18611>，点击连接，再选麦克风：戴耳机可以随时开口打断；用外放时，模型说话期间网页不收音，想打断就点“打断回复”。首次启动需要编译 CUDA 内核，约两分钟。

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

### 更多用法

| 用途 | 参考 |
|:--|:--|
| 在实时对话中接入自定义工具 | [`examples/tool_call_client.py`](examples/tool_call_client.py) |
| 从文件或设备流式输入音频 | [`examples/stream_wav.py`](examples/stream_wav.py) |
| 在 Python 中运行语音会话 | [`examples/voice_session.py`](examples/voice_session.py) |
| 通过 OpenAI Realtime 协议接入 | [`docs/release/duplex.md`](docs/release/duplex.md) |
| 通过 HTTP 提问视频 | [`docs/release/http.md`](docs/release/http.md) |
| 使用 Transformers 处理多轮对话、音频、视频和工具 | [`edgeinstant/hf`](edgeinstant/hf/README.md) |
| 使用 vLLM 处理图像、音频和视频 | [`edgeinstant/vllm_plugin`](edgeinstant/vllm_plugin/README.md) |
| 使用 llama.cpp 或 Docker 部署 | [GGUF](docs/release/gguf.md) · [Docker](docs/release/docker.md) |

## 联系我们

技术交流、芯片适配与商务合作：contact@edgeinstant.com。招聘：hire@edgeinstant.com。

## 许可与引用

代码采用 [Apache 2.0](LICENSE)，权重采用 [CC BY-NC-SA 4.0](LICENSE-WEIGHTS)，仅限非商业用途。EdgeIn-Omni-2B 基于 Qwen3.5-2B 训练。

```bibtex
@misc{edgein-omni-2b,
  title  = {EdgeIn-Omni-2B},
  author = {{EdgeInstant Team}},
  year   = {2026},
  url    = {https://github.com/EdgeInstant/EdgeIn-Omni-2B}
}
```
