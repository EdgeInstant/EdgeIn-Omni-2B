#!/usr/bin/env python3
"""Call a local inventory function through EdgeInstant's OpenAI-compatible API."""
import argparse
import json
from pathlib import Path
import re
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import os

TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_inventory",
        "description": "Look up the current available quantity of a product by its SKU.",
        "parameters": {
            "type": "object", "properties": {"sku": {"type": "string"}},
            "required": ["sku"], "additionalProperties": False,
        },
    },
}
INVENTORY = {"DESK-LAMP": 37, "USB-CABLE": 61}


def chat(endpoint, api_key, model, messages, *, tool_choice):
    request = Request(endpoint.rstrip("/") + "/chat/completions", data=json.dumps({
        "model": model, "messages": messages, "tools": [TOOL], "tool_choice": tool_choice,
        "temperature": 0, "max_tokens": 96, "chat_template_kwargs": {"enable_thinking": False},
    }).encode(), headers={"Content-Type": "application/json"})
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urlopen(request, timeout=60) as response:
            return json.load(response)["choices"][0]
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Chat request returned HTTP {exc.code}: {detail}") from exc


def run(endpoint, api_key, model, sku):
    messages = [{"role": "user", "content": (
        f"Use the inventory tool to check SKU {sku}. After receiving its result, "
        "tell me the current available quantity from the tool."
    )}]
    initial = chat(endpoint, api_key, model, messages, tool_choice="auto")
    assistant = initial["message"]
    calls = assistant.get("tool_calls") or []
    if initial["finish_reason"] != "tool_calls" or len(calls) != 1:
        raise ValueError(f"Expected one structured inventory tool call, got {initial}")
    call = calls[0]
    function = call["function"]
    args = json.loads(function["arguments"])
    if call["type"] != "function" or function["name"] != TOOL["function"]["name"] or args != {"sku": sku}:
        raise ValueError(f"Unexpected inventory call: {call}")
    result = {"sku": sku, "available": INVENTORY[sku]}
    messages += [
        {"role": "assistant", "content": assistant.get("content"), "tool_calls": calls},
        {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)},
    ]
    final = chat(endpoint, api_key, model, messages, tool_choice="none")
    answer = final["message"].get("content") or ""
    passed = (not final["message"].get("tool_calls")
              and re.search(rf"\b{result['available']}\b", answer) is not None)
    return {"status": "PASS" if passed else "FAIL", "tool_call": call, "tool_result": result,
            "answer": answer, "finish_reason": final["finish_reason"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="edgeinstant")
    parser.add_argument("--sku", choices=INVENTORY, default="DESK-LAMP")
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    result = run(args.url, os.environ.get("OPENAI_API_KEY"), args.model, args.sku)
    report = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.receipt:
        args.receipt.write_text(report, encoding="utf-8")
    print(report, end="")
    raise SystemExit(result["status"] != "PASS")


if __name__ == "__main__":
    main()
