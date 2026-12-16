"""Send a greeting, then ask for the local time in a new tool-enabled conversation."""

import argparse
import asyncio
import base64
from datetime import datetime
import json

import aiohttp


CLOCK = {
    "type": "function",
    "name": "get_local_time",
    "description": "Read the current time on this device.",
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
}


async def talk(client, question, *, tools=()):
    async with client.ws_connect("/v1/realtime") as ws:
        ready = await ws.receive_json()
        if ready["type"] != "session.created" or not ready["event_id"]:
            raise RuntimeError(ready)
        if tools:
            await ws.send_json({"type": "session.update", "session": {"tools": tools}})
            update = await ws.receive_json()
            if update["type"] != "session.updated" or update["session"]["tools"] != tools:
                raise RuntimeError(update)
        await ws.send_json({"type": "conversation.item.create", "item": {
            "type": "message", "role": "user", "content": [{"type": "input_text", "text": question}],
        }})
        await ws.send_json({"type": "response.create"})
        calls = set()
        while True:
            event = await ws.receive_json(timeout=90)
            kind = event["type"]
            if kind == "response.function_call_arguments.done":
                if not tools or event["name"] != "get_local_time" or json.loads(event["arguments"]) != {}:
                    raise ValueError(f"Unexpected function call: {event}")
                calls.add(event["turn"])
                result = datetime.now().astimezone().strftime("%H:%M %Z")
                print("get_local_time →", result)
                await ws.send_json({"type": "conversation.item.create", "item": {
                    "type": "function_call_output", "call_id": event["call_id"], "output": result,
                }})
            elif kind == "response.output_audio.delta":
                # This text client discards the PCM; the server paces playback in real time.
                chunk = base64.b64decode(event["delta"])
                if len(chunk) != 2 * (event["sample_end"] - event["sample_start"]):
                    raise ValueError("Invalid PCM chunk")
            elif kind == "response.done":
                response = event["response"]
                if response["status"] != "completed":
                    raise RuntimeError(response)
                if event["turn"] in calls:
                    continue
                transcript = response["output"][0]["content"][0]["transcript"]
                if not transcript:
                    raise ValueError("Missing spoken reply")
                print(transcript)
                return
            elif kind in ("error", "edgeinstant.function_call_output.timeout", "edgeinstant.function_calls.cancelled"):
                raise RuntimeError(event)


async def run(url):
    async with aiohttp.ClientSession(url) as client:
        await talk(client, "Please say hello.")
        # Tools are declared before the first input on a fresh connection.
        await talk(client, "请调用本地时间工具查询，现在几点了？", tools=[CLOCK])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18611")
    asyncio.run(run(parser.parse_args().url))
