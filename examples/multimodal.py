"""Ask about a local image or transcribe a recording with Transformers."""

import argparse

from PIL import Image
import torch
from transformers import AutoModel, AutoProcessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", default="./EdgeIn-Omni-2B")
    media = parser.add_mutually_exclusive_group(required=True)
    media.add_argument("--image")
    media.add_argument("--audio")
    parser.add_argument("--prompt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.bundle, trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(args.bundle, trust_remote_code=True, local_files_only=True, dtype="auto")
    model = model.eval().to(args.device)
    if args.image:
        with Image.open(args.image) as image:
            inputs = processor(images=image.convert("RGB"), text=args.prompt or "Describe the image in one sentence.",
                               return_tensors="pt")
    else:
        inputs = processor(audio=args.audio, text=args.prompt or "Transcribe the speech.", return_tensors="pt")
    output = model.generate(**inputs.to(model.device), max_new_tokens=128, do_sample=False)
    print(processor.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
