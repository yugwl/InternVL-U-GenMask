"""Prepare the exact GenMask RefCOCO UNC files used by the released checkpoint."""

import argparse
import hashlib
import json
import pickle
from collections import Counter
from pathlib import Path


PROMPT_PREFIX = 'Please carefully check the image and detect the object this sentence describes: "'


def convert(source_dir, coco, name="refcoco"):
    splits = {
        "refcoco+": {
            "train": "fc4f50d156321ecced97df347e828e7f70bc034506b661d07f327e12f4e64434",
            "val": "c8c9c17c63d9ba7eaffa5fa25e994609047e1e005ee2c7331b26576d0c3497db",
            "testA": "dfdc0dd111d6bb9e16018bb6b290cb3b7cdd59afb5c99c78c3637b4ff006add9",
            "testB": "0025f655d4e4dcfedd5a8ab5b3d1b8ec1d4d5cfd29e883b2674172a058748829",
        },
        "refcocog": {
            "train": "1c4064a703113ffec8762cccbd9cd15f8fef133d446eb72ff730b049f8ca1ae9",
            "val": "775f41e7f8451ae722a6157e61f83f2b196ff191c3b9b489850a4e5d0c111cc8",
            "test": "0eb890448d9a1a517f7849a92c62ff615e7c9a050bae92d16859f035772eac0c",
        },
        "refcoco": {
            "train": "e852b50550451cc2cba6ccadba6366dd3146888aee29deac1b589f4343006081",
            "val": "3a59267d9481e47c1f3045ef87dfb2cac2638f9c384b3aa524a36a49e342bc2e",
            "testA": "9d5817491285727c7059323c40c3711deae7e3f5981a3d2f9667f791064a3de7",
            "testB": "e9fcd9467ec91f7b328ec25f9f7f76a4c95b882a29b8d7c5c41280d1c7b0ec33",
        }
    }[name]
    partition = "umd" if name == "refcocog" else "unc"
    refs, anns, images = [], [], {}
    ann_ids = {}
    counts = Counter()

    for split in splits:
        source = source_dir / f"{name}_{split}.json"
        if not source.is_file():
            raise FileNotFoundError(source)
        if hashlib.sha256(source.read_bytes()).hexdigest() != splits[split]:
            raise ValueError(f"SHA256 mismatch: {source}")
        with source.open(encoding="utf8") as handle:
            for line_number, line in enumerate(handle, 1):
                row = json.loads(line)
                image_id = int(row["id"])
                image_file = coco / "train2014" / f"{image_id:012d}.jpg"
                if image_id not in images and not image_file.is_file():
                    raise FileNotFoundError(image_file)
                if len(row["objects"]) != 1:
                    raise ValueError(f"{source}:{line_number}: expected one mask")
                obj = row["objects"][0]
                rle = obj["rle"]
                height, width = map(int, rle["size"])
                images[image_id] = {
                    "id": image_id,
                    "file_name": f"{image_id:012d}.jpg",
                    "width": width,
                    "height": height,
                }
                ann_key = (image_id, rle["counts"])
                ann_id = ann_ids.get(ann_key)
                if ann_id is None:
                    ann_id = len(anns) + 1
                    ann_ids[ann_key] = ann_id
                    anns.append({
                        "id": ann_id,
                        "image_id": image_id,
                        "segmentation": rle,
                        "area": obj.get("area"),
                        "iscrowd": obj.get("iscrowd", 0),
                    })
                prompt = row["conversations"][0]["value"]
                if not prompt.startswith(PROMPT_PREFIX) or not prompt.endswith('".'):
                    raise ValueError(f"{source}:{line_number}: unexpected prompt")
                sentence = prompt[len(PROMPT_PREFIX):-2]
                refs.append({
                    "ref_id": len(refs) + 1,
                    "ann_id": ann_id,
                    "image_id": image_id,
                    "split": split,
                    "sentences": [{"sent": sentence}],
                })
                counts[split] += 1

    instances = {"images": list(images.values()), "annotations": anns}
    print(dict(counts), len(images), "images", len(anns), "masks")
    return {
        "instances.json": json.dumps(instances, separators=(",", ":")).encode(),
        f"refs({partition}).p": pickle.dumps(refs, protocol=5),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("datasets/padt"))
    parser.add_argument("--data", type=Path, default=Path("datasets/coco"))
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--dataset", choices=["refcoco", "refcoco+", "refcocog"], default="refcoco")
    args = parser.parse_args()
    files = convert(args.source, args.data, args.dataset)
    expected = {
        "instances.json": "e0ab5793320ffdaa39ff82c0ec2bf49407c5acd1f63a1a269007539bf98eff0b",
        "refs(unc).p": "081d63cb03d8562df8a8ffdb93b79994417ec352b82b99c60f9b70dc27dbc8c0",
    }
    if args.dataset == "refcoco+":
        expected = {
            "instances.json": "35eef4466c535ce3a0bfba28167c087fa1af1714b324df1e2699c494394dfcd9",
            "refs(unc).p": "8e02fd8bfeb6ae1923ace33c40670570108c0c16c882f25b43e884ad47e71135",
        }
    elif args.dataset == "refcocog":
        expected = {
            "instances.json": "8408bae31a23a5ccf63663b6a08c2737594f8cbe36ebcb508653795983609378",
            "refs(umd).p": "c9936a0766b71db324f31abceea1f387ac32f6e382932329bf6ec1f08d136890",
        }
    out = args.data / "ref" / args.dataset
    for name, data in files.items():
        digest = hashlib.sha256(data).hexdigest()
        print(name, digest)
        if digest != expected[name]:
            raise ValueError(f"Unexpected generated SHA256 for {name}")
        path = out / name
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Different annotations already exist at {path}")
    if not args.check_only:
        out.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            path = out / name
            if not path.exists():
                with path.open("xb") as f:
                    f.write(data)
    if args.dataset == "refcoco":
        print("RefCOCO UNC hashes match the step 10000 checkpoint.")
    else:
        print(args.dataset, "hashes match the validation protocol.")


if __name__ == "__main__":
    main()
