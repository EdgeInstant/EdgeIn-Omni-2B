#!/usr/bin/env python3
"""Score the same three ten-question checks and full RealWorldQA on OpenAI-compatible endpoints."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import csv
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import time
import unicodedata
from urllib.request import Request, urlopen

from PIL import Image


SMOKE = {
    "text": (
        ("What is the capital of France?", "Paris"),
        ("What is the largest planet in our solar system?", "Jupiter"),
        ("What element has the chemical symbol Fe?", "iron"),
        ("How many sides does a hexagon have? Use a numeral.", "6"),
        ("Who wrote Hamlet? Give the surname only.", "Shakespeare"),
        ("Which ocean borders California?", "Pacific"),
        ("Give the past tense of go.", "went"),
        ("Which animal purrs: cat or duck?", "cat"),
        ("Name the first month of the year.", "January"),
        ("What is the third letter of the English alphabet?", "C"),
    ),
    "math": (
        ("What is 17 * 23?", "391"), ("What is 384 / 12?", "32"),
        ("What is 1234 - 598?", "636"), ("What is 15% of 240?", "36"),
        ("Solve for x: 3x + 7 = 25.", "6"), ("What is the square root of 169?", "13"),
        ("What is the next number in 3, 6, 12, 24, ...?", "48"),
        ("A rectangle is 8 by 7. What is its area?", "56"),
        ("How many minutes are in 3.5 hours?", "210"),
        ("Convert binary 10110 to decimal.", "22"),
    ),
    "zh": (
        ("中国的首都在哪里？", "北京"),
        ("请写出“热”的一个反义词。", "冷"),
        ("“画蛇添___”的最后一个字是什么？", "足"),
        ("中秋节传统上吃什么糕点？", "月饼"),
        ("春夏秋冬，排在第三个的季节是什么？", "秋"),
        ("杜甫和李白是哪个朝代的诗人？", "唐"),
        ("请把简体字“马”写成繁体字。", "馬"),
        ("猫的幼崽通常叫什么？", "小猫"),
        ("一公斤等于多少克？用阿拉伯数字。", "1000"),
        ("指南针的 N 表示哪个方向？", "北"),
    ),
}


def normalize(text):
    text = unicodedata.normalize("NFKC", text).strip().casefold()
    return text.strip(" \t\r\n.。!！?？\"'“”‘’")


ALIASES = {
    "text": {"pacific": {"pacific ocean", "the pacific ocean", "the pacific"},
             "shakespeare": {"william shakespeare"}},
    "zh": {"北京": {"北京市"}, "秋": {"秋天", "秋季"}, "唐": {"唐朝", "唐代"}, "北": {"北方", "北面"}},
}


def load_rows(dataset, suite):
    if suite != "vision":
        for category, items in SMOKE.items():
            for number, (prompt, answer) in enumerate(items, start=1):
                instruction = {"text": "\nAnswer with just the requested word or number.",
                               "math": "\nAnswer with just the number, without explanation.",
                               "zh": "\n只输出所问的词、字或数字。"}[category]
                yield {"id": f"{category}-{number}", "category": category, "prompt": prompt + instruction,
                       "answer": answer}
    if suite == "smoke":
        return
    csv.field_size_limit(sys.maxsize)
    with dataset.open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream, delimiter="\t"))
    if len(records) != 765 or len({row["index"] for row in records}) != 765:
        raise ValueError("A full RealWorldQA test requires 765 distinct IDs")
    for row in records:
        options = {key: row[key].strip() for key in "ABCD" if row.get(key, "").strip()}
        if options and row["answer"].strip() not in options:
            raise ValueError(f"Invalid answer key for {row['index']}")
        prompt = row["question"].strip()
        if options:
            prompt += "\n" + "\n".join(f"{key}. {value}" for key, value in options.items())
            prompt += "\nReply with only the letter of the correct option."
        else:
            prompt += "\nReply with only the answer."
        yield {"id": row["index"], "category": "RealWorldQA", "prompt": prompt,
               "answer": row["answer"].strip(), "options": options, "image": row["image"]}


def image_url(data):
    with Image.open(BytesIO(base64.b64decode(data))) as source:
        image = source.convert("RGB")
        image.thumbnail((800, 800), Image.Resampling.BICUBIC)
    output = BytesIO()
    image.save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def score(text, row):
    target = normalize(row["answer"])
    actual = normalize(text)
    if row.get("options") and re.fullmatch(r"[a-d][).]?", actual):
        return actual[0] == target
    aliases = ALIASES.get(row["category"], {}).get(target, ())
    return actual == target or actual in aliases


def infer(endpoint, model, row):
    parts = [{"type": "text", "text": row["prompt"]}]
    if "image" in row:
        parts.insert(0, {"type": "image_url", "image_url": {"url": image_url(row["image"])}})
    payload = {"model": model, "messages": [{"role": "user", "content": parts}], "temperature": 0,
               "max_tokens": 48, "chat_template_kwargs": {"enable_thinking": False}}
    message = Request(endpoint.rstrip("/") + "/chat/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    receipt = {key: row[key] for key in ("id", "category", "prompt", "answer")}
    started = time.monotonic()
    try:
        with urlopen(message, timeout=240) as response:
            result = json.load(response)
        result = result["choices"][0]
        text = result["message"].get("content") or ""
        receipt.update(prediction=text, finish_reason=result["finish_reason"],
                       correct=score(text, row) and result["finish_reason"] == "stop")
    except Exception as exc:
        receipt.update(correct=False, error=f"{type(exc).__name__}: {exc}")
    receipt["seconds"] = time.monotonic() - started
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", default="edgeinstant")
    parser.add_argument("--label", required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--suite", default="all", choices=("all", "smoke", "vision"))
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.suite != "smoke" and args.dataset is None:
        parser.error("--dataset is required for RealWorldQA")
    rows = list(load_rows(args.dataset, args.suite))
    scores = defaultdict(lambda: {"n": 0, "correct": 0, "errors": 0, "capped": 0})
    with args.out.with_suffix(".rows.jsonl").open("x", encoding="utf-8") as raw:
        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            for index, row in enumerate(pool.map(lambda row: infer(args.url, args.model, row), rows), 1):
                stats = scores[row["category"]]
                stats["n"] += 1
                stats["correct"] += row["correct"]
                stats["errors"] += bool(row.get("error"))
                stats["capped"] += row.get("finish_reason") == "length"
                raw.write(json.dumps(row, ensure_ascii=False) + "\n")
                raw.flush()
                if index % 50 == 0 or index == len(rows):
                    print(f"{args.label} {index}/{len(rows)} {dict(scores)}", flush=True)
    args.out.write_text(json.dumps({"label": args.label, "scores": scores}, indent=2) + "\n")
    raise SystemExit(any(entry["errors"] for entry in scores.values()))


if __name__ == "__main__":
    main()
