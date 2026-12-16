# Run EdgeIn-Omni-2B text and vision with llama.cpp

The GGUF export covers text and images. For speech, video and full-duplex conversation, use [`edgeinstant-server`](../../README.md#quick-start).

Use the Thinker decoder in Q8_0 or Q4_K_M and pair either file with the same F16 vision projector. The exporter uses the local Transformers model directly and can reuse an existing F16 export with `--quantize-only`.

```sh
python -m edgeinstant.export.gguf \
  --model /path/to/EdgeIn-Omni-2B --llama-cpp /path/to/llama.cpp \
  --quantize-bin /path/to/llama.cpp/build/bin/llama-quantize --out ./gguf
```

Start a text and vision service with the release chat template.

```sh
/path/to/llama.cpp/build/bin/llama-server \
  --model ./gguf/edgeinstant-thinker-q4_k_m.gguf \
  --mmproj ./gguf/mmproj-edgeinstant-vision-f16.gguf \
  --chat-template-file ./gguf/chat_template.jinja \
  --alias edgeinstant --jinja --reasoning-budget 0 --host 127.0.0.1 --port 8080
```

The evaluation client runs short text, arithmetic and Chinese checks and scores the full RealWorldQA test split. It saves the answers, coverage and scores. Use the same test TSV to compare the quantized decoders with the BF16 service.

```sh
python scripts/eval_release_gguf.py --label Q4_K_M --url http://127.0.0.1:8080/v1 \
  --dataset /path/to/RealWorldQA.tsv --out ./q4_k_m.json
```
