import argparse
from datetime import datetime
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from PIL import Image
import torch


CHUNK_SIZE = 128
CAP_GIB = 12
RESERVE_GIB = 18


def test_rows(data, data_root, split):
    with (data_root / "ref/refcoco/refs(unc).p").open("rb") as source:
        refs = pickle.load(source, encoding="latin1")
    rows = [
        (int(ref["image_id"]), int(ref["ann_id"]), int(ref["ref_id"]),
         sentence.get("sent_id"), sentence.get("sent") or sentence.get("raw"))
        for ref in refs if ref["split"] == split
        for sentence in ref["sentences"]
    ]
    images = {row[0] for row in rows}
    if not rows or any(not row[-1] for row in rows) or images.intersection(data.paths):
        raise ValueError(f"Invalid RefCOCO {split} coverage")
    for image_id in images:
        name = f"{image_id:012d}.jpg"
        for filename in (name, f"COCO_train2014_{name}"):
            path = data_root / "train2014" / filename
            if path.is_file():
                data.paths[image_id] = path
                break
        else:
            raise FileNotFoundError(f"COCO image {image_id}")
    for image_id, annotation_id, *_ in rows:
        ann = data.annotations[annotation_id]
        if int(ann["image_id"]) != image_id or not ann.get("segmentation"):
            raise ValueError(f"Invalid segmentation annotation {annotation_id}")
    return rows


def audit_chunk(data, selected, folder, index, out):
    result = json.loads((folder / "metrics.json").read_text())
    if [tuple(record["sample"]) for record in result["samples"]] != selected:
        raise ValueError(f"Expression coverage mismatch in {folder}")
    for i, (row, record) in enumerate(zip(selected, result["samples"])):
        _, _, gt, _, _ = data.load(row)
        path = folder / f"{i:03d}_mask.png"
        with Image.open(path) as mask:
            pixels = np.asarray(mask)
        if pixels.shape != gt.shape or not np.all((pixels == 0) | (pixels == 255)):
            raise ValueError(f"Invalid binary mask {path}")
        pred = pixels > 0
        intersection = int((pred & gt).sum())
        union = int((pred | gt).sum())
        iou = intersection / union if union else 1.0
        if (intersection, union, iou, not bool(pred.any())) != (
            record["intersection"], record["union"], record["iou"], record["empty"]
        ):
            raise ValueError(f"Mask score mismatch for {path}")
        yield dict(record, evaluation_index=index + i, mask=str(path.relative_to(out)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("testA", "testB"), required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.project / "scripts"))
    from peft import set_peft_model_state_dict
    from train_refseg import MaskModel, RefCOCO, digest, evaluate, write_json

    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    seed = config["seed"]
    data_root = args.project / "datasets/coco"
    data = RefCOCO(data_root, seed)
    for key in ("refs_sha256", "instances_sha256"):
        if data.provenance[key] != config[key]:
            raise ValueError(f"Checkpoint and test dataset differ for {key}")
    selected = test_rows(data, data_root, args.split)
    images = len({row[0] for row in selected})
    expected = {"testA": 5657, "testB": 5095}
    if len(selected) != expected[args.split] or images != 750:
        raise ValueError(f"Unexpected RefCOCO {args.split} size")
    out = args.out / args.split
    out.mkdir(parents=True, exist_ok=True)
    binding = dict(dataset="RefCOCO", partition="unc", split=args.split, expressions=len(selected),
                   images=images, checkpoint=str(args.checkpoint), checkpoint_sha256=digest(args.checkpoint),
                   step=checkpoint["step"], global_batch=config["global_batch"],
                   training_samples_seen=checkpoint["samples_seen"], resolution=config["resolution"],
                   seed=seed, denoiser_forwards_per_image=1, rgb_threshold=128,
                   refs_sha256=config["refs_sha256"], instances_sha256=config["instances_sha256"],
                   training_source_sha256=digest(args.project / "scripts/train_refseg.py"))
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != binding:
        raise ValueError(f"Output directory contains a different test protocol: {out}")
    write_json(manifest, binding)
    print("TEST_INPUTS", json.dumps(binding), flush=True)

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    free, capacity = torch.cuda.mem_get_info(device)
    if free < (CAP_GIB + RESERVE_GIB) * 2**30:
        raise RuntimeError(f"Insufficient GPU free memory: {free / 2**30:.1f} GiB")
    torch.cuda.set_per_process_memory_fraction(CAP_GIB * 2**30 / capacity, device)
    torch.manual_seed(seed)
    model = MaskModel(args.project / config["checkpoint"], device, lora=True)
    result = set_peft_model_state_dict(model.decoder, checkpoint["adapter"])
    if result.unexpected_keys or any("lora_" in key for key in result.missing_keys):
        raise ValueError("The checkpoint adapter does not match the decoder")
    start = time.monotonic()
    status = out / "status.json"
    write_json(status, dict(status="evaluating", completed=0, total=len(selected)))
    chunks = [(index, selected[index:index + CHUNK_SIZE], out / f"part-{index:04d}")
              for index in range(0, len(selected), CHUNK_SIZE)]
    for index, rows, folder in chunks:
        if not (folder / "metrics.json").exists():
            evaluate(model, data, rows, folder, seed)
        write_json(status, dict(status="evaluating", completed=index + len(rows), total=len(selected),
                                seconds=time.monotonic() - start,
                                peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30))
    del model
    torch.cuda.empty_cache()
    write_json(status, dict(status="auditing", completed=len(selected), total=len(selected),
                            seconds=time.monotonic() - start))
    records = [record for index, rows, folder in chunks for record in audit_chunk(data, rows, folder, index, out)]
    if [r["evaluation_index"] for r in records] != list(range(len(selected))):
        raise ValueError("The audit must cover every test expression exactly once")
    ious = np.asarray([r["iou"] for r in records])
    intersection = sum(r["intersection"] for r in records)
    union = sum(r["union"] for r in records)
    summary = dict(binding, mIoU=float(ious.mean()), oIoU=intersection / max(1, union),
                   precision_at_50=float((ious >= 0.50).mean()), precision_at_70=float((ious >= 0.70).mean()),
                   precision_at_90=float((ious >= 0.90).mean()), empty_masks=sum(r["empty"] for r in records),
                   near_binary_fraction=float(np.mean([r["near_binary_fraction"] for r in records])),
                   intersection=intersection, union=union,
                   audit="Every saved binary mask rescored at original resolution, with complete expression coverage",
                   completed_at=datetime.now().astimezone().isoformat())
    write_json(out / "per_expression.json", records)
    write_json(out / "metrics.json", summary)
    write_json(status, dict(status="complete", completed=len(selected), total=len(selected),
                            seconds=time.monotonic() - start))
    print("TEST_RESULT", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
