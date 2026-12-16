# Evaluation

[README](../../README.md) · [中文](evaluation.zh-CN.md)

We compared EdgeIn-Omni-2B with four omni models of 2.2B to 10.7B total parameters on 72 public benchmarks covering images, video, speech, audio and text. It outperforms LFM3-Omni-2B, a model of the same size, on 63 of them, and Qwen2.5-Omni-7B on 41 of 70.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/wins-en-dark.svg">
  <img src="../assets/wins-en-light.svg" alt="Benchmarks on which EdgeIn-Omni-2B outperforms each model" width="860">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/best-en-dark.svg">
  <img src="../assets/best-en-light.svg" alt="Selected benchmarks" width="860">
</picture>

**Contents:** [Speech recognition](#speech-recognition) · [Video and audio-visual](#video-and-audio-visual) · [Images](#images) · [Image questions asked by voice](#image-questions-asked-by-voice) · [Audio and spoken dialogue](#audio-and-spoken-dialogue) · [Text and tool calling](#text-and-tool-calling) · [Full-duplex conversation](#full-duplex-conversation) · [Compared with Qwen3.5-2B](#compared-with-qwen35-2b) · [On-device performance](#on-device-performance)

**Setup.** All models answer the same questions and are scored by the same code, with greedy decoding and thinking mode off. Benchmarks use their standard prompts by default. Some were also run with a generic multiple-choice instruction or a longer output limit, and the best score is reported. Open-ended answers are graded by Qwen3.5-27B and full-duplex responses by Qwen3.8-27B. **Bold** marks the best of the 2B and 3B models; ★ marks results that also beat both larger models.

## Speech recognition

EdgeIn-Omni-2B outperforms the 9B MiniCPM-o 4.5 on 12 of 16 results. It has the lowest error of all compared models on the WenetSpeech meeting set, AMI, Earnings22 and TED-LIUM.

| Error rate, % ↓ | EdgeIn-Omni-2B | LFM3-Omni-2B | Qwen2.5-Omni-3B | Qwen2.5-Omni-7B | MiniCPM-o 4.5 |
|:--|--:|--:|--:|--:|--:|
| AISHELL-1 | **0.79** ★ | 6.30 | 1.54 | 1.12 | 1.09 |
| AISHELL-2 | 2.89 | 6.59 | **2.71** | 2.55 | 2.76 |
| WenetSpeech (online recordings) | **5.79** | 13.64 | 6.13 | 5.60 | 6.92 |
| WenetSpeech (meeting recordings) | **6.25** ★ | 21.86 | 8.11 | 7.57 | 8.19 |
| LibriSpeech clean | **1.59** | 2.61 | 2.13 | 1.77 | 1.57 |
| LibriSpeech other | **3.61** | 6.20 | 4.53 | 3.45 | 3.75 |
| GigaSpeech | **9.07** ★ | 10.10 | 11.52 | 10.74 | 9.65 |
| VoxPopuli | 6.54 | **6.18** | 6.60 | 5.83 | 8.64 |
| AMI | **11.77** ★ | 15.63 | 14.82 | 14.25 | 15.32 |
| Earnings22 | **10.67** ★ | 13.42 | 14.38 | 13.58 | 13.42 |
| SPGISpeech | **3.05** | 3.70 | 3.19 | 2.70 | 1.99 |
| TED-LIUM | **2.67** ★ | 3.54 | 5.08 | 4.11 | 3.30 |
| English ESB average (eight sets) | **6.12** ★ | 7.67 | 7.78 | 7.05 | 7.20 |
| FLEURS (Chinese) | **6.86** ★ | 11.01 | 7.66 | 7.24 | 7.25 |
| FLEURS (English) | 5.00 | **4.46** | 4.79 | 3.93 | 3.62 |
| FLEURS (nine languages) | 16.42 | **6.88** | 7.57 | 5.70 | 36.64 |

## Video and audio-visual

EdgeIn-Omni-2B outperforms both LFM3-Omni-2B and Qwen2.5-Omni-3B on all 9, and Qwen2.5-Omni-7B on 8.

| Score ↑ | EdgeIn-Omni-2B | LFM3-Omni-2B | Qwen2.5-Omni-3B | Qwen2.5-Omni-7B | MiniCPM-o 4.5 |
|:--|--:|--:|--:|--:|--:|
| Video-MME | **62.0** | 54.5 | 59.7 | 61.9 | 66.8 |
| Video-MME Short | **76.4** | 68.3 | 70.9 | 72.9 | 83.2 |
| Daily-Omni | **71.5** | 69.0 | 52.7 | 54.5 | 77.1 |
| WorldSense | **44.4** | 43.6 | 43.4 | 43.9 | 52.0 |
| AV-SpeakerBench | **48.9** | 36.5 | 37.9 | 41.2 | 55.0 |
| Video-Holmes | **44.4** | 42.5 | 41.9 | 45.8 | 62.3 |
| JointAVBench | **60.9** ★ | 50.0 | 52.1 | 56.6 | 57.0 |
| AVUT-Human | **72.0** | 63.4 | 56.2 | 58.1 | 73.5 |
| OmniBench | **51.3** | 45.5 | 44.0 | 50.8 | 52.3 |

## Images

EdgeIn-Omni-2B outperforms LFM3-Omni-2B on 21 of 25 and Qwen2.5-Omni-7B on 16. On RealWorldQA, EmbSpatial and OCRBench it scores highest of all compared models.

| Score ↑ | EdgeIn-Omni-2B | LFM3-Omni-2B | Qwen2.5-Omni-3B | Qwen2.5-Omni-7B | MiniCPM-o 4.5 |
|:--|--:|--:|--:|--:|--:|
| MMStar | **66.7** | 60.3 | 54.9 | 62.5 | 72.0 |
| MMMU | **49.8** | 46.2 | 46.9 | 53.4 | 66.0 |
| MMMU-Pro | **28.0** | 20.7 | 23.4 | 33.4 | 41.0 |
| MMBench v1.1 (English) | **83.5** | 74.9 | 77.7 | 82.6 | 86.9 |
| MMBench v1.1 (Chinese) | **83.1** | 72.8 | 76.7 | 80.9 | 87.0 |
| SEEDBench | **76.9** | 75.7 | 74.3 | 75.9 | 77.6 |
| RealWorldQA | **74.0** ★ | 67.8 | 63.3 | 71.4 | 68.5 |
| MathVista | **71.9** | 67.3 | 58.6 | 67.0 | 80.6 |
| POPE | 89.2 | **89.5** | 87.1 | 87.0 | 86.5 |
| DocVQA | **93.6** | 91.3 | 92.6 | 94.1 | 94.7 |
| InfoVQA | **76.5** | 67.7 | 73.5 | 78.9 | 73.9 |
| OCRBench (/1000) | **866** ★ | 810 | 864 | 858 | 862 |
| RefCOCO | **80.7** | 70.2 | 65.8 | – | 80.5 |
| HallusionBench | **54.3** | 48.3 | 43.7 | 47.0 | 59.9 |
| AI2D | **84.6** | 75.1 | 78.9 | 83.2 | 86.7 |
| TextVQA | 79.1 | 75.3 | **82.0** | 84.5 | 81.7 |
| MMT-Bench | **64.7** | 60.1 | 61.3 | 62.7 | 70.2 |
| MMVet | 56.1 | 50.0 | **60.4** | 68.0 | 73.2 |
| MM-IFEval | 42.1 | **47.7** | 33.9 | 45.7 | 63.3 |
| Mantis-Eval | **68.2** | 55.8 | 65.4 | 67.7 | 80.2 |
| MUIRBench | **60.0** | 43.4 | 48.7 | 58.2 | 61.4 |
| MMSI-Bench | 25.2 | **28.7** | 25.7 | 30.5 | 31.3 |
| ERQA | **40.2** | **40.2** | 38.2 | 37.2 | 42.0 |
| EmbSpatial | **76.4** ★ | 70.9 | 65.5 | 72.6 | 69.6 |
| RoboSpatial-Home | 47.7 | 44.9 | **48.9** | 42.9 | 39.7 |

## Image questions asked by voice

The question is given as speech instead of text. EdgeIn-Omni-2B outperforms the 9B MiniCPM-o 4.5 on 4 of 5.

| Score ↑ | EdgeIn-Omni-2B | LFM3-Omni-2B | Qwen2.5-Omni-3B | Qwen2.5-Omni-7B | MiniCPM-o 4.5 |
|:--|--:|--:|--:|--:|--:|
| RealWorldQA | **67.7** | 63.1 | 63.5 | 69.0 | 65.1 |
| MMStar | **57.8** ★ | 45.2 | 50.5 | 54.3 | 53.5 |
| POPE | 87.6 | **88.1** | 84.7 | 86.7 | 88.1 |
| EmbSpatial | **70.1** ★ | 65.0 | 57.4 | 64.9 | 64.8 |
| ERQA | **38.8** ★ | 34.0 | 22.0 | 18.0 | 38.0 |

## Audio and spoken dialogue

On CoVoST 2 English-to-Chinese speech translation, EdgeIn-Omni-2B scores highest of all compared models. Its VoiceBench average is higher than that of Qwen2.5-Omni-7B.

| Score ↑ | EdgeIn-Omni-2B | LFM3-Omni-2B | Qwen2.5-Omni-3B | Qwen2.5-Omni-7B | MiniCPM-o 4.5 |
|:--|--:|--:|--:|--:|--:|
| CoVoST 2 (English to Chinese) (BLEU) | **45.8** ★ | 38.5 | 43.9 | 44.0 | 43.8 |
| CoVoST 2 (Chinese to English) (BLEU) | **27.0** | 12.1 | **27.0** | 29.2 | 24.7 |
| MMAU | 75.0 | 69.2 | **75.2** | 76.7 | 76.2 |
| MELD | **56.1** | 46.2 | 44.0 | 40.5 | 56.4 |
| MMAR | **56.3** | 51.6 | **56.3** | 57.7 | 64.3 |
| VoiceBench average (nine parts) | **67.9** | 56.0 | 58.2 | 65.5 | 78.2 |
| TriviaQA, spoken | 26.4 | 24.2 | **33.6** | 41.3 | 50.7 |
| Web Questions, spoken | 30.4 | 28.9 | **35.7** | 38.4 | 50.2 |
| CMMLU, spoken | 57.7 | 33.2 | **66.3** | 74.9 | 68.8 |

**Compared with Sophon-Realtime-4B.** Sophon-Realtime-4B is a 4B speech-only model. EdgeIn-Omni-2B is significantly better on 31 of 38 speech results. The table lists nine of them.

| Score ↑ | EdgeIn-Omni-2B | Sophon-Realtime-4B |
|:--|--:|--:|
| VoiceBench average | **67.9** | 58.3 |
| VoiceBench MMSU | **57.1** | 42.1 |
| VoiceBench OpenBookQA | **84.8** | 57.6 |
| VoiceBench reasoning | **82.9** | 56.0 |
| VoiceBench instruction following | **64.0** | 42.6 |
| MMAU | **75.0** | 56.3 |
| MELD, emotion | **56.1** | 31.6 |
| CoVoST 2, English to Chinese | **45.8** | 31.2 |
| CoVoST 2, Chinese to English | **27.0** | 14.1 |

## Text and tool calling

EdgeIn-Omni-2B scores 82.5 on BFCL v4 single-turn function calling, 11 points above LFM3-Omni-2B.

| Score ↑ | EdgeIn-Omni-2B | LFM3-Omni-2B | Qwen2.5-Omni-3B | Qwen2.5-Omni-7B | MiniCPM-o 4.5 |
|:--|--:|--:|--:|--:|--:|
| IFEval | 73.9 | **75.8** | 43.8 | 53.4 | 82.3 |
| MMLU | 64.2 | 52.5 | **64.9** | 69.2 | 73.9 |
| CMMLU | 61.8 | 42.9 | **67.8** | 79.0 | 78.2 |
| MBPP | 47.0 | 41.2 | **54.2** | 62.8 | 70.6 |
| HumanEval | 64.0 | 54.9 | **72.0** | 76.8 | 81.1 |
| MATH-500 | **72.2** | 60.0 | 62.8 | 72.2 | 80.8 |
| GSM8K | 79.1 | 78.1 | **83.5** | 87.3 | 94.4 |
| BFCL v4 | **82.5** | 71.3 | – | – | – |

## Full-duplex conversation

Full-Duplex-Bench v1.5 tests four situations that occur while the model is speaking. The table shows the share handled correctly.

| Situation | EdgeIn-Omni-2B | Sophon-Realtime-4B | MiniCPM-o 4.5 |
|:--|--:|--:|--:|
| User interrupts: responds correctly | **86%** | 72% | 56% |
| User backchannels: continues speaking | 93% | 83% | **94%** |
| User talks to someone else: continues speaking | **69%** | 8% | 52% |
| Background speech: continues speaking | 53% | 5% | **61%** |

In turn-taking tests, EdgeIn-Omni-2B takes the turn in 99.2% of cases after the user finishes and speaks during 4.2% of natural pauses (FDB v1.0). Its average response delay is 0.58 s (FLEXI).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/duplex-en-dark.svg">
  <img src="../assets/duplex-en-light.svg" alt="Excerpt from a real conversation" width="860">
</picture>

For speech synthesis, EdgeIn-Omni-2B reaches 1.08% CER in Chinese and 1.73% WER in English on Seed-TTS.

## Compared with Qwen3.5-2B

EdgeIn-Omni-2B is built on Qwen3.5-2B and adds speech input, speech output and full-duplex conversation. On 33 image and text benchmarks it matches or outperforms the base model on 26, with significant gains on 13. The ten largest gains are listed below. Both models follow one shared protocol here, so scores differ slightly from the tables above. Gains are computed from unrounded scores.

| Benchmark | Qwen3.5-2B | EdgeIn-Omni-2B | Gain |
|:--|--:|--:|--:|
| MMBench v1.1 (Chinese) | 70.7 | 83.1 | +12.5 |
| BFCL v4 | 70.6 | 82.5 | +11.9 |
| HumanEval | 52.4 | 64.0 | +11.6 |
| RoboSpatial-Home | 38.6 | 47.7 | +9.1 |
| MUIRBench | 51.4 | 60.0 | +8.6 |
| IFEval | 62.1 | 68.6 | +6.5 |
| MMLU | 57.9 | 64.2 | +6.3 |
| CMMLU | 56.4 | 61.8 | +5.5 |
| EmbSpatial | 71.0 | 76.4 | +5.4 |
| MMBench v1.1 (English) | 77.9 | 83.1 | +5.3 |

## On-device performance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/boards-en-dark.svg">
  <img src="../assets/boards-en-light.svg" alt="Price and response delay on ten edge platforms" width="860">
</picture>
