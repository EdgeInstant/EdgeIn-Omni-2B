"""Stream a recorded question at microphone speed and save the first spoken answer."""

import argparse
import asyncio
import base64
from contextlib import suppress
import wave

import aiohttp
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


async def microphone(ws, pcm, frame, rate):
    start = asyncio.get_running_loop().time()
    # Keep the microphone clock running with silence after the last partial frame.
    offset = 0
    while True:
        await asyncio.sleep(start + offset / rate - asyncio.get_running_loop().time())
        chunk = pcm[offset:offset + frame].tobytes().ljust(frame * 2, b"\0")
        await ws.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(chunk).decode()})
        offset += frame


async def record(ws, output):
    while True:
        event = await ws.receive_json(timeout=60)
        kind = event["type"]
        if kind == "response.output_audio.delta":
            output.writeframesraw(base64.b64decode(event["delta"]))
        elif kind == "response.done":
            response = event["response"]
            if response["status"] != "completed":
                raise RuntimeError(response)
            transcript = response["output"][0]["content"][0]["transcript"]
            if not transcript or not output.getnframes():
                raise RuntimeError("No spoken reply")
            print(transcript)
            return
        elif kind in ("error", "edgeinstant.playback.stop_requested"):
            raise RuntimeError(event)


async def run(args):
    samples, rate = sf.read(args.wav, dtype="float32", always_2d=True)
    async with aiohttp.ClientSession(args.url) as client:
        async with client.ws_connect("/v1/realtime") as ws:
            ready = await ws.receive_json()
            if ready["type"] != "session.created":
                raise RuntimeError(ready)
            session = ready["session"]
            input_rate = session["audio"]["input"]["format"]["rate"]
            output_rate = session["audio"]["output"]["format"]["rate"]
            mono = resample_poly(samples.mean(axis=1), input_rate, rate)
            pcm = np.clip(mono * 32768, -32768, 32767).astype("<i2")
            with wave.open(args.output, "wb") as output:
                output.setparams((1, 2, output_rate, 0, "NONE", ""))
                sender = asyncio.create_task(microphone(ws, pcm, input_rate // 50, input_rate))
                try:
                    await asyncio.wait_for(record(ws, output), timeout=len(samples) / rate + 90)
                finally:
                    sender.cancel()
                    with suppress(asyncio.CancelledError):
                        await sender


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", help="A recording of one spoken question")
    parser.add_argument("--url", default="http://127.0.0.1:18611")
    parser.add_argument("--output", default="streamed.wav")
    asyncio.run(run(parser.parse_args()))
