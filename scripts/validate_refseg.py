"""Evaluate PaDT validation and test splits and audit saved full-resolution masks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import pickle
import time

import numpy as np
from PIL import Image
import torch

from train_refseg import RefCOCO, MaskModel, digest, write_json

SETS = {
    "refcoco": ("unc", 10834, 1500, "081d63cb03d8562df8a8ffdb93b79994417ec352b82b99c60f9b70dc27dbc8c0", "e0ab5793320ffdaa39ff82c0ec2bf49407c5acd1f63a1a269007539bf98eff0b"),
    "refcoco+": ("unc", 10758, 1500, "8e02fd8bfeb6ae1923ace33c40670570108c0c16c882f25b43e884ad47e71135", "35eef4466c535ce3a0bfba28167c087fa1af1714b324df1e2699c494394dfcd9"),
    "refcocog": ("umd", 4896, 1300, "c9936a0766b71db324f31abceea1f387ac32f6e382932329bf6ec1f08d136890", "8408bae31a23a5ccf63663b6a08c2737594f8cbe36ebcb508653795983609378"),
}
TESTS = [
    ("refcoco", "testA", 5657, 750),
    ("refcoco", "testB", 5095, 750),
    ("refcoco+", "testA", 5726, 750),
    ("refcoco+", "testB", 4889, 750),
    ("refcocog", "test", 9602, 2600),
]
CHUNK = 128


class Validation(RefCOCO):
    def __init__(self, root, name, subset, n, images):
        split, _, _, ref_hash, ann_hash = SETS[name]
        p = root / "ref" / name
        refs, anns = p / f"refs({split}).p", p / "instances.json"
        if digest(refs) != ref_hash or digest(anns) != ann_hash:
            raise ValueError(f"Unexpected {name} annotation version")
        records = pickle.loads(refs.read_bytes())
        self.rows = [(r["image_id"], r["ann_id"], r["ref_id"], None, s["sent"])
                     for r in records if r["split"] == subset for s in r["sentences"]]
        self.paths = {r[0]: root / "train2014" / f"{r[0]:012d}.jpg" for r in self.rows}
        self.annotations = {a["id"]: a for a in json.loads(anns.read_bytes())["annotations"]}
        if len(self.rows) != n or len(self.paths) != images or len({r[2] for r in self.rows}) != n:
            raise ValueError("Incomplete validation split")
        if any(self.annotations[r[1]]["image_id"] != r[0] or not r[-1] for r in self.rows):
            raise ValueError("Invalid expression or image id")


def summarize(records):
    ious = np.array([r["iou"] for r in records])
    inter = sum(r["intersection"] for r in records)
    union = sum(r["union"] for r in records)
    return dict(expressions=len(records), images=len({r["sample"][0] for r in records}),
                mIoU=float(ious.mean()), oIoU=inter / union, intersection=inter, union=union,
                empty_masks=sum(r["empty"] for r in records),
                **{f"precision_at_{t}": float((ious >= t / 100).mean()) for t in (50, 70, 90)})


def save_part(folder, start, samples, predictions):
    offsets = [0]
    masks, records = [], []
    for i, (sample, rgb) in enumerate(zip(samples, predictions, strict=True)):
        _, _, gt, roi, row = sample
        canvas = Image.fromarray((rgb >= 128).all(-1).astype("uint8"))
        pred = np.asarray(canvas.crop(roi).resize(gt.shape[::-1], Image.Resampling.NEAREST)).astype(bool)
        packed = np.packbits(pred).tobytes()
        masks.append(packed)
        offsets.append(offsets[-1] + len(packed))
        inter, union = int((pred & gt).sum()), int((pred | gt).sum())
        records.append(dict(index=start + i, sample=row, intersection=inter, union=union,
                            iou=inter / union, empty=not pred.any(), shape=gt.shape))
    blob = b"".join(masks)
    (folder / f"{start}.bin").write_bytes(blob)
    write_json(folder / f"{start}.json", dict(offsets=offsets, records=records,
                                               sha256=hashlib.sha256(blob).hexdigest()))


def audit(data, folder, train):
    from pycocotools import mask
    records = []
    for start in range(0, len(data.rows), CHUNK):
        part = json.loads((folder / f"{start}.json").read_bytes())
        blob = (folder / f"{start}.bin").read_bytes()
        if hashlib.sha256(blob).hexdigest() != part["sha256"]:
            raise ValueError("Mask archive checksum mismatch")
        for i, r in enumerate(part["records"]):
            row = data.rows[len(records)]
            if tuple(r["sample"]) != row or r["index"] != len(records):
                raise ValueError("Validation order mismatch")
            gt = mask.decode(data.annotations[row[1]]["segmentation"]).astype(bool)
            a, b = part["offsets"][i:i + 2]
            pred = np.unpackbits(np.frombuffer(blob[a:b], dtype=np.uint8), count=gt.size).reshape(gt.shape)
            inter, union = int(np.count_nonzero(gt & pred)), int(np.count_nonzero(gt | pred))
            if (inter, union, inter / union, not pred.any(), list(gt.shape)) != (
                    r["intersection"], r["union"], r["iou"], r["empty"], r["shape"]):
                raise ValueError("Rescoring mismatch")
            r["train_image"] = row[0] in train
            records.append(r)
    if len(records) != len(data.rows):
        raise ValueError("Missing expressions")
    write_json(folder / "per_expression.json", records)
    seen = [r for r in records if r["train_image"]]
    unseen = [r for r in records if not r["train_image"]]
    return dict(full=summarize(records), unseen=summarize(unseen), seen=summarize(seen) if seen else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("datasets/coco"))
    p.add_argument("--model", type=Path, default=Path("checkpoints/InternVL-U"))
    p.add_argument("--checkpoint", type=Path, default=Path("weights/checkpoint-10000.pt"))
    p.add_argument("--out", type=Path, default=Path("outputs/validation10000"))
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--suite", choices=["val", "test", "all"], default="all")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    sha = digest(args.checkpoint)
    if sha != "b019d42c287f0afc1279a7b497b04009ccd3b4f863b2a1731e54773c739bf0bd":
        raise ValueError("Expected published step 10000 checkpoint")
    refs = args.data / "ref/refcoco/refs(unc).p"
    if digest(refs) != SETS["refcoco"][3]:
        raise ValueError("Unexpected training refs")
    train = {r["image_id"] for r in pickle.loads(refs.read_bytes()) if r["split"] == "train"}
    if not 0 <= args.rank < args.world or args.batch < 1:
        p.error("Invalid rank or batch")
    if not args.audit:
        from refseg_acceleration import packed_lengths
        from peft import set_peft_model_state_dict
        free, total = torch.cuda.mem_get_info()
        if free < 42 * 2**30:
            raise RuntimeError("Need 42 GiB free")
        torch.cuda.set_per_process_memory_fraction(24 * 2**30 / total)
        torch.manual_seed(42)
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model = MaskModel(args.model, torch.device("cuda:0"), lora=True)
        loaded = set_peft_model_state_dict(model.decoder, state["adapter"])
        if loaded.unexpected_keys or any("lora_" in k for k in loaded.missing_keys):
            raise ValueError("Incompatible LoRA")
        model.decoder.eval()
        print("ready", flush=True)
    tasks = [] if args.suite == "test" else [(k, "val", v[1], v[2]) for k, v in SETS.items()]
    if args.suite != "val":
        tasks.extend(TESTS)
    tasks.sort(key=lambda item: item[1] == "val")
    for name, subset, n, images in tasks:
        split, _, _, rh, ah = SETS[name]
        data = Validation(args.data, name, subset, n, images)
        folder = args.out / (name if subset == "val" else f"{name}_{subset}")
        folder.mkdir(exist_ok=True, parents=True)
        protocol = dict(dataset=name, partition=split, split=subset, step=10000,
                        checkpoint_sha256=sha, batch=args.batch, seed=42, resolution=512,
                        denoiser_steps=1, rgb_threshold=128, refs_sha256=rh, instances_sha256=ah)
        manifest = folder / "protocol.json"
        if manifest.exists() and json.loads(manifest.read_bytes()) != protocol:
            raise ValueError("Output protocol changed")
        if args.audit:
            results = dict(**protocol, **audit(data, folder, train))
            write_json(folder / "metrics.json", results)
            print(results, flush=True)
            continue
        if not manifest.exists():
            tmp = folder / f"protocol-{args.rank}.json"
            write_json(tmp, protocol)
            tmp.replace(manifest)
        t = time.monotonic()
        with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(1) as writer:
            pending = None
            for start in range(args.rank * CHUNK, n, args.world * CHUNK):
                if (folder / f"{start}.json").exists():
                    continue
                rows = data.rows[start:start + CHUNK]
                futures = [pool.submit(data.load, row) for row in rows]
                predictions = []
                for j in range(0, len(rows), args.batch):
                    batch = [f.result() for f in futures[j:j + args.batch]]
                    if j == 0:
                        print("start", folder.name, start, flush=True)
                    with packed_lengths(model):
                        predictions.extend(model.one_step(batch, 42))
                if pending:
                    pending.result()
                pending = writer.submit(save_part, folder, start, [f.result() for f in futures], predictions)
                print(folder.name, start, len(rows), round(time.monotonic() - t, 2),
                      round(torch.cuda.max_memory_reserved() / 2**30, 2), flush=True)
            if pending:
                pending.result()


if __name__ == "__main__":
    main()
