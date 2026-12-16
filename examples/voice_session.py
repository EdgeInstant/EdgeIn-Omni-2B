"""Ask one spoken question and save the assistant's spoken reply."""

import argparse

import numpy as np
import soundfile as sf

from edgeinstant.runtime import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", help="A recording of one question")
    parser.add_argument("--bundle", default="./EdgeIn-Omni-2B")
    parser.add_argument("--output", default="reply.wav")
    args = parser.parse_args()

    session = load(args.bundle).session()
    for event in session.user(audio=args.wav):
        if event["type"] == "error":
            raise RuntimeError(event["message"])
    events = session.respond(stream=False)
    chunks = [event for event in events if event["type"] == "audio"]
    if not chunks or events[-1]["type"] != "end":
        raise RuntimeError(events[-1].get("message", "No complete spoken reply"))
    sf.write(args.output, np.concatenate([chunk["pcm"] for chunk in chunks]), chunks[0]["rate"])
    print(events[-1]["text"])


if __name__ == "__main__":
    main()
