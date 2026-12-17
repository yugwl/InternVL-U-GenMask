"""Build resumable BF16 VAE latent shards for the complete RefCOCO train split."""

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset

from train_refseg import RefCOCO, PROMPT, SIZE, digest, keep_list, write_json
from refseg_acceleration import cache_identity


class Records(Dataset):
    def __init__(self, data, rows):
        self.data, self.rows = data, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.data.load(self.rows[index])


def rgb_pixels(processor, rows):
    from internvlu.processing_internvlu import pad_images

    inputs = processor.image_gen_processor(images=[r[0] for r in rows], return_tensors="pt")
    pixels = inputs["pixel_values"]
    if not processor.fix_resolution:
        p = processor.image_gen_processor.patch_size
        pixels = pixels.reshape(-1, 3, p, p)
        pixels = pad_images(pixels, inputs["image_grid_thw"], merge_size=processor.image_gen_processor.merge_size)
    return pixels.to(torch.bfloat16)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cap-gib", type=float, default=8)
    args = p.parse_args()
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world not in (1, 2):
        raise ValueError("Use at most two GPUs")
    torch.set_num_threads(2)
    if world == 2:
        dist.init_process_group("gloo", timeout=timedelta(hours=2))
    data = RefCOCO(args.data, 42)
    identity = cache_identity(args.model, data)
    args.out.mkdir(parents=True, exist_ok=True)
    identity_file = args.out / "build_identity.json"
    if rank == 0:
        if identity_file.exists() and json.loads(identity_file.read_text()) != identity:
            raise ValueError("Existing cache build has different inputs")
        write_json(identity_file, identity)
    if world == 2:
        dist.barrier()
    if json.loads(identity_file.read_text()) != identity:
        raise ValueError("Cache identity mismatch across ranks")
    if (args.out / "manifest.json").exists():
        raise FileExistsError("Completed cache exists; use it for training")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    free, total = torch.cuda.mem_get_info()
    if free / 2**30 < args.cap_gib + 18:
        raise RuntimeError("Insufficient free VRAM for cache builder")
    torch.cuda.set_per_process_memory_fraction(args.cap_gib * 2**30 / total)
    from diffusers import AutoencoderKLQwenImage
    from internvlu.processing_internvlu import InternVLUProcessor
    from internvlu.diffusion.pipeline_internvlu_generation_decoder import InternVLUDiffusionPipeline

    processor = InternVLUProcessor.from_pretrained(str(args.model / "processor"))
    vae = AutoencoderKLQwenImage.from_pretrained(str(args.model / "vae"), torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    vae.requires_grad_(False)
    encoder = SimpleNamespace(dtype=torch.bfloat16, vae=vae, latent_channels=16)
    encode = lambda pixels: InternVLUDiffusionPipeline.pixels_to_latents(encoder, pixels.to(device))
    rows_by_kind = {"rgb": {}, "mask": {}}
    for row in data.train:
        rows_by_kind["rgb"].setdefault(row[0], row)
        rows_by_kind["mask"].setdefault(row[1], row)
    ids = {kind: sorted(rows) for kind, rows in rows_by_kind.items()}
    audit_rows = [data.load(rows_by_kind["rgb"][i]) for i in ids["rgb"][:8]]
    direct = rgb_pixels(processor, audit_rows)
    full = processor(image=[r[0] for r in audit_rows], prompt=[PROMPT.format(target=r[4][-1]) for r in audit_rows],
                     generation_mode="image", full_condition_only=True, height=SIZE, width=SIZE, padding=True, return_tensors="pt")
    torch.testing.assert_close(direct, full["pixel_values_gen"], rtol=0, atol=0)
    with torch.no_grad():
        latent = encode(direct)
    if list(latent.shape) != [8, 16, 64, 64] or not torch.isfinite(latent).all():
        raise ValueError("Unexpected VAE latent format")
    recovered = torch.from_numpy(latent.cpu().view(torch.uint16).numpy().copy()).view(torch.bfloat16)
    torch.testing.assert_close(recovered, latent.cpu(), rtol=0, atol=0)
    write_json(args.out / f"audit-{rank}.json", dict(original_rgb_pixels_exact=True, latent_storage_lossless=True,
                                                   latent_shape=list(latent.shape), cache_builder_sha256=digest(Path(__file__))))
    parts = {}
    started = time.monotonic()
    for kind in ("rgb", "mask"):
        start = len(ids[kind]) * rank // world
        end = len(ids[kind]) * (rank + 1) // world
        count = end - start
        target = args.out / f"{kind}-{rank}.npy"
        temporary = args.out / f"{kind}-{rank}.part.npy"
        progress = args.out / f"{kind}-{rank}.progress.json"
        done = 0
        if target.exists():
            array = np.load(target, mmap_mode="r", allow_pickle=False)
            if array.dtype != np.uint16 or list(array.shape) != [count, 16, 64, 64]:
                raise ValueError("Existing completed cache shard format mismatch")
            done = count
        else:
            if temporary.exists() and progress.exists():
                done = json.loads(progress.read_text())["done"]
                array = np.lib.format.open_memmap(temporary, mode="r+")
                if array.dtype != np.uint16 or list(array.shape) != [count, 16, 64, 64] or not 0 <= done <= count:
                    raise ValueError("Cache build resume format mismatch")
            else:
                array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint16, shape=(count, 16, 64, 64))
            offset = array.offset
            array._mmap.close()
            del array
            selected = [rows_by_kind[kind][i] for i in ids[kind][start + done:end]]
            loader = DataLoader(Records(data, selected), batch_size=args.batch, num_workers=args.workers, collate_fn=keep_list)
            with temporary.open("r+b", buffering=8 * 1024**2) as output:
                output.seek(offset + done * 16 * 64 * 64 * 2)
                timings = dict(data=0.0, pixels=0.0, encode=0.0, write=0.0, sync=0.0)
                previous = time.monotonic()
                for rows in loader:
                    begin = time.monotonic()
                    timings["data"] += begin - previous
                    if kind == "rgb":
                        pixels = rgb_pixels(processor, rows)
                    else:
                        mask = torch.from_numpy(np.stack([r[1] for r in rows]))
                        pixels = (mask[:, None].expand(-1, 3, -1, -1) > 0).float() * 2 - 1
                    prepared = time.monotonic()
                    timings["pixels"] += prepared - begin
                    with torch.no_grad():
                        z = encode(pixels)
                    if not torch.isfinite(z).all().item():
                        raise FloatingPointError("Nonfinite cached latent")
                    encoded = time.monotonic()
                    timings["encode"] += encoded - prepared
                    output.write(z.cpu().view(torch.uint16).numpy().tobytes(order="C"))
                    written = time.monotonic()
                    timings["write"] += written - encoded
                    done += len(rows)
                    if done % 256 == 0 or done == count:
                        output.flush()
                        os.fsync(output.fileno())
                        timings["sync"] += time.monotonic() - written
                        write_json(progress, dict(kind=kind, done=done, count=count, rank=rank, seconds=time.monotonic() - started, timings=timings))
                        print("CACHE", rank, kind, done, count, round(time.monotonic() - started, 2), flush=True)
                    previous = time.monotonic()
            temporary.replace(target)
        parts[kind] = dict(file=target.name, start=start, count=count, bytes=target.stat().st_size, sha256=digest(target))
    write_json(args.out / f"shard-{rank}.json", dict(identity=identity, parts=parts))
    if world == 2:
        dist.barrier()
    if rank == 0:
        manifests = [json.loads((args.out / f"shard-{i}.json").read_text()) for i in range(world)]
        if any(m["identity"] != identity for m in manifests):
            raise ValueError("Completed shard identity mismatch")
        write_json(args.out / "manifest.json", dict(status="complete", identity=identity, ids=ids,
                   parts={kind: [m["parts"][kind] for m in manifests] for kind in ids},
                   seconds=time.monotonic() - started))
        print("CACHE_COMPLETE", flush=True)
    if world == 2:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
