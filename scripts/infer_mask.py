"""Generate a binary referring mask from a local image and expression."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file

from train_refseg import MaskModel, SIZE


def segment(model, image, text, seed, image_id):
    w, h = image.size
    scale = SIZE / max(w, h)
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (SIZE - sw) // 2, (SIZE - sh) // 2
    canvas = Image.new("RGB", (SIZE, SIZE), (128, 128, 128))
    canvas.paste(image.resize((sw, sh), Image.Resampling.BICUBIC), (left, top))
    roi = (left, top, left + sw, top + sh)
    sample = (canvas, None, None, roi, (image_id, None, None, None, text))
    rgb = model.one_step([sample], seed)[0]
    mask = Image.fromarray((rgb >= 128).all(axis=-1).astype("uint8") * 255)
    return mask.crop(roi).resize((w, h), Image.Resampling.NEAREST)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("checkpoints/InternVL-U"))
    parser.add_argument("--adapter", type=Path, default=Path("weights/adapter_model.safetensors"))
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", type=Path, default=Path("mask.png"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-id", type=int, default=0)
    args = parser.parse_args()
    if args.image.resolve() == args.out.resolve() or args.out.suffix.lower() != ".png":
        parser.error("Choose a separate .png output path")
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    torch.manual_seed(args.seed)
    model = MaskModel(args.model, torch.device("cuda:0"), lora=True)
    result = set_peft_model_state_dict(model.decoder, load_file(args.adapter))
    if result.unexpected_keys or any("lora_" in key for key in result.missing_keys):
        raise ValueError("Incompatible decoder LoRA")
    mask = segment(model, image, args.text, args.seed, args.image_id)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mask.save(args.out)


if __name__ == "__main__":
    main()
