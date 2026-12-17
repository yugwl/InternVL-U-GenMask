"""GenMask-style direct mask generation on the official InternVL-U model."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SIZE = 512
PROMPT = (
    'Generate a binary segmentation mask for the object referred to by "{target}". '
    "Use solid white for that object and solid black for the background. "
    "Preserve its position and shape in the input image. Output only the mask image."
)
LORA_TARGETS = ["to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj"]


def write_json(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RefCOCO:
    def __init__(self, root, seed):
        folder = root / "ref" / "refcoco"
        annotation_file = folder / "instances.json"
        refs_file = folder / "refs(unc).p"
        with refs_file.open("rb") as f:
            refs = pickle.load(f, encoding="latin1")
        doc = json.loads(annotation_file.read_text(encoding="utf-8"))
        self.annotations = {a["id"]: a for a in doc["annotations"]}
        self.paths = {}
        self.train, val = [], []
        for ref in refs:
            if ref["split"] not in ("train", "val"):
                continue
            image_id = int(ref["image_id"])
            annotation_id = int(ref["ann_id"])
            if image_id not in self.paths:
                for name in (
                    f"{image_id:012d}.jpg",
                    f"COCO_train2014_{image_id:012d}.jpg",
                ):
                    path = root / "train2014" / name
                    if path.is_file():
                        self.paths[image_id] = path
                        break
                else:
                    raise FileNotFoundError(f"COCO image {image_id}")
            ann = self.annotations[annotation_id]
            if int(ann["image_id"]) != image_id or not ann.get("segmentation"):
                raise ValueError(f"Invalid segmentation annotation {annotation_id}")
            rows = self.train if ref["split"] == "train" else val
            for sentence in ref["sentences"]:
                target = sentence.get("sent") or sentence.get("raw")
                if not target:
                    raise ValueError("Empty referring expression")
                rows.append(
                    (
                        image_id,
                        annotation_id,
                        int(ref["ref_id"]),
                        sentence.get("sent_id"),
                        target,
                    )
                )
        train_images = {r[0] for r in self.train}
        val_images = {r[0] for r in val}
        if not self.train or not val or train_images & val_images:
            raise ValueError("Invalid train/val split")
        by_image = {}
        for row in val:
            by_image.setdefault(row[0], {}).setdefault(row[1], row)
        images = sorted(by_image)
        random.Random(seed).shuffle(images)
        self.dev = [next(iter(by_image[i].values())) for i in images[:64]]
        self.heldout = [next(iter(by_image[i].values())) for i in images[64:192]]
        self.switch = [
            row
            for i in images[192:]
            if len(by_image[i]) >= 2
            for row in list(by_image[i].values())[:2]
        ][:32]
        self.provenance = {
            "dataset": "refcoco",
            "partition": "unc",
            "train_samples": len(self.train),
            "train_images": len(train_images),
            "val_images": len(val_images),
            "refs_sha256": digest(refs_file),
            "instances_sha256": digest(annotation_file),
            "dev": self.dev,
            "heldout": self.heldout,
            "same_image_switch": self.switch,
        }

    def load(self, row):
        from pycocotools import mask as coco_mask

        image_id, annotation_id, _, _, _ = row
        with Image.open(self.paths[image_id]) as source:
            original = source.convert("RGB")
        w, h = original.size
        seg = self.annotations[annotation_id]["segmentation"]
        if isinstance(seg, list):
            seg = coco_mask.merge(coco_mask.frPyObjects(seg, h, w))
        elif isinstance(seg["counts"], list):
            seg = coco_mask.frPyObjects(seg, h, w)
        gt = coco_mask.decode(seg).astype(bool)
        if gt.ndim == 3:
            gt = gt.any(axis=2)
        if gt.shape != (h, w):
            raise ValueError(f"GT dimensions do not match image {image_id}")
        scale = SIZE / max(w, h)
        sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
        left, top = (SIZE - sw) // 2, (SIZE - sh) // 2
        roi = (left, top, left + sw, top + sh)
        rgb = Image.new("RGB", (SIZE, SIZE), (128, 128, 128))
        rgb.paste(original.resize((sw, sh), Image.Resampling.BICUBIC), (left, top))
        mask = Image.new("L", (SIZE, SIZE))
        mask.paste(
            Image.fromarray(gt.astype("uint8") * 255).resize(
                (sw, sh), Image.Resampling.NEAREST
            ),
            (left, top),
        )
        return rgb, np.asarray(mask), gt, roi, row

    def __getitem__(self, index):
        return self.load(self.train[index])

    def __len__(self):
        return len(self.train)


def keep_list(rows):
    return rows


def batches(count, batch_size, world, rank, first, stop, seed, sample_offset=None):
    epoch, perm = -1, []
    if sample_offset is None:
        sample_offset = first * world * batch_size
    for batch in range(first, stop):
        indices = []
        start = sample_offset + ((batch - first) * world + rank) * batch_size
        for cursor in range(start, start + batch_size):
            e, index = divmod(cursor, count)
            if e != epoch:
                perm = torch.randperm(
                    count, generator=torch.Generator().manual_seed(seed + e)
                ).tolist()
                epoch = e
            indices.append(perm[index])
        yield indices


def sigma_sample(batch, device, rng):
    u = torch.rand(batch, device=device, generator=rng)
    clean = (0.05 * torch.sqrt(u / (1.0 - u))).clamp(0.0, 1.0)
    return 1.0 - clean


class MaskModel:
    def __init__(self, checkpoint, device, lora):
        from internvlu import InternVLUPipeline

        self.device = device
        self.latent_cache = None
        self.pipe = InternVLUPipeline.from_pretrained(
            str(checkpoint), torch_dtype=torch.bfloat16, local_files_only=True
        ).to(device)
        for part in (self.pipe.vlm, self.pipe.vae, self.pipe.generation_decoder):
            part.requires_grad_(False).eval()
        self.decoder = self.pipe.generation_decoder.decoder
        self.forward = self.decoder
        self.train_timesteps = self.pipe.scheduler.config.num_train_timesteps
        if self.pipe.scheduler.config.prediction_type != "flow_prediction":
            raise ValueError("Expected flow_prediction checkpoint")
        if lora:
            from peft import LoraConfig

            self.decoder.add_adapter(
                LoraConfig(
                    r=16,
                    lora_alpha=16,
                    target_modules=LORA_TARGETS,
                    lora_dropout=0.0,
                    bias="none",
                )
            )
            for name, p in self.decoder.named_parameters():
                if p.requires_grad:
                    if ".lora_" not in name:
                        raise ValueError(f"Unexpected trainable parameter {name}")
                    p.data = p.data.float()
            self.decoder.enable_gradient_checkpointing()

    @torch.no_grad()
    def conditions(self, rows):
        inputs = self.pipe.processor(
            image=[r[0] for r in rows],
            prompt=[PROMPT.format(target=r[4][-1]) for r in rows],
            generation_mode="image",
            full_condition_only=True,
            height=SIZE,
            width=SIZE,
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        if inputs["input_ids"].shape[0] != len(rows):
            raise RuntimeError("Expected only full conditions")
        hidden = self.pipe.vlm.generate_hidden_states(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            pixel_values=inputs["pixel_values"],
        ).hidden_states
        cond = self.pipe._prepare_diffusion_inputs(**inputs, vlm_hidden_states=hidden)
        imgs = cond["conditional_image"]
        if imgs is None or any(img.shape[0] != 1 for img in imgs):
            raise RuntimeError("Expected one spatial RGB condition per mask")
        rgb_latents = None
        if self.latent_cache is not None:
            rgb_latents = self.latent_cache.get("rgb", [r[4][0] for r in rows], self.device)
        if rgb_latents is None:
            rgb_latents = self.pipe.image_pipeline.pixels_to_latents(torch.cat(imgs))
        ctx, attn, img_tokens = self.pipe.generation_decoder.prepare_forward_input(
            cond["encoder_hidden_states"],
            encoder_image_token_mask=cond["encoder_image_token_mask"],
        )
        return dict(
            encoder_hidden_states=ctx,
            encoder_attention_mask=attn,
            encoder_image_token_mask=img_tokens,
            conditional_input=list(rgb_latents.split(1)),
            image_fhw_cond=cond["image_fhw_cond"],
            image_grid_thw_gen=cond["image_grid_thw_gen"],
            image_grid_thw_gen_cond=cond["image_grid_thw_gen_cond"],
        )

    @torch.no_grad()
    def mask_latent(self, rows):
        if self.latent_cache is not None:
            cached = self.latent_cache.get("mask", [r[4][1] for r in rows], self.device)
            if cached is not None:
                return cached.float()
        binary = torch.from_numpy(np.stack([r[1] for r in rows])).to(self.device)
        rgb = (binary[:, None].expand(-1, 3, -1, -1) > 0).float() * 2 - 1
        return self.pipe.image_pipeline.pixels_to_latents(rgb).float()

    def velocity(self, noisy, sigma, cond):
        timestep = (
            sigma
            * self.train_timesteps
            * getattr(self.decoder.config, "timestep_scale", 1.0)
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.forward(
                noisy.to(torch.bfloat16), timestep=timestep, **cond, return_dict=False
            )[0].float()

    def loss(self, rows, rng):
        cond, gt = self.conditions(rows), self.mask_latent(rows)
        rgb = cond["conditional_input"][0]
        if gt.shape[1:] != rgb.shape[1:]:
            raise RuntimeError(f"RGB/mask latents disagree: {rgb.shape}, {gt.shape}")
        sigma = sigma_sample(len(rows), self.device, rng)
        eps = torch.randn(gt.shape, device=self.device, generator=rng)
        mix = sigma[:, None, None, None]
        noisy = (1 - mix) * gt + mix * eps
        v_pred = self.velocity(noisy, sigma, cond)
        if v_pred.shape != gt.shape:
            raise RuntimeError(
                f"Unexpected output shape {v_pred.shape}, expected {gt.shape}"
            )
        return torch.nn.functional.mse_loss(v_pred, eps - gt), (sigma >= 0.85).sum()

    @torch.no_grad()
    def decode(self, latent):
        rgb = self.pipe.image_pipeline.latents_to_pixels(latent)
        return (
            (rgb.float() * 127.5 + 128.0)
            .clamp(0, 255)
            .to(torch.uint8)
            .cpu()
            .permute(0, 2, 3, 1)
            .numpy()
        )

    @torch.no_grad()
    def one_step(self, rows, seed):
        cond = self.conditions(rows)
        # Same source image gets the same initial noise for expression-switch tests.
        eps = torch.cat(
            [
                torch.randn(
                    z.shape,
                    device=self.device,
                    generator=torch.Generator(device=self.device).manual_seed(
                        seed + r[4][0]
                    ),
                )
                for r, z in zip(rows, cond["conditional_input"])
            ]
        )
        sigma = torch.ones(len(rows), device=self.device)
        return self.decode(eps - self.velocity(eps, sigma, cond))


def evaluate(model, data, selected, out, seed, codec=False):
    out.mkdir(parents=True, exist_ok=True)
    model.decoder.eval()
    scores, predictions = [], []
    for i, row in enumerate(selected):
        sample = data.load(row)
        rgb = (
            model.decode(model.mask_latent([sample]))[0]
            if codec
            else model.one_step([sample], seed)[0]
        )
        _, mask_canvas, gt, roi, _ = sample
        pred_canvas = (rgb >= 128).all(axis=-1).astype("uint8") * 255
        pred = (
            np.asarray(
                Image.fromarray(pred_canvas)
                .crop(roi)
                .resize((gt.shape[1], gt.shape[0]), Image.Resampling.NEAREST)
            )
            > 0
        )
        resize_only = (
            np.asarray(
                Image.fromarray(mask_canvas)
                .crop(roi)
                .resize((gt.shape[1], gt.shape[0]), Image.Resampling.NEAREST)
            )
            > 0
        )
        inter, union = int((pred & gt).sum()), int((pred | gt).sum())
        resize_union = int((resize_only | gt).sum())
        near_binary = (rgb.max(axis=-1) <= 26) | (rgb.min(axis=-1) >= 229)
        Image.fromarray(rgb).save(out / f"{i:03d}_rgb.png")
        Image.fromarray(pred.astype("uint8") * 255).save(out / f"{i:03d}_mask.png")
        scores.append(
            {
                "sample": row,
                "intersection": inter,
                "union": union,
                "iou": inter / union if union else 1.0,
                "resize_only_iou": int((resize_only & gt).sum()) / resize_union
                if resize_union
                else 1.0,
                "near_binary_fraction": float(near_binary.mean()),
                "empty": not bool(pred.any()),
                "gt_fraction": float(gt.mean()),
            }
        )
        predictions.append((pred, gt))
    result = {
        "cases": len(scores),
        "mIoU": float(np.mean([x["iou"] for x in scores])),
        "oIoU": sum(x["intersection"] for x in scores)
        / max(1, sum(x["union"] for x in scores)),
        "resize_only_mIoU": float(np.mean([x["resize_only_iou"] for x in scores])),
        "near_binary_fraction": float(
            np.mean([x["near_binary_fraction"] for x in scores])
        ),
        "empty_fraction": float(np.mean([x["empty"] for x in scores])),
        "codec_only": codec,
        "denoiser_forwards_per_image": 0 if codec else 1,
        "samples": scores,
    }
    same_image_results = []
    for i in range(0, len(selected) - 1, 2):
        if (
            selected[i][0] == selected[i + 1][0]
            and selected[i][1] != selected[i + 1][1]
        ):
            a, ga = predictions[i]
            b, gb = predictions[i + 1]

            def iou(x, y):
                return int((x & y).sum()) / max(1, int((x | y).sum()))

            same_image_results.append(
                iou(a, ga) > iou(a, gb) and iou(b, gb) > iou(b, ga)
            )
    if same_image_results:
        result.update(
            switch_pairs=len(same_image_results),
            switch_accuracy=float(np.mean(same_image_results)),
        )
    write_json(out / "metrics.json", result)
    print(
        "EVAL",
        out.name,
        json.dumps({k: v for k, v in result.items() if k != "samples"}),
        flush=True,
    )
    model.decoder.train()
    return result


def run_probe(args, model, data, optimizer, trainable):
    rng = torch.Generator(device=model.device).manual_seed(args.seed)
    reconstruction = (
        sorted(data.dev, key=lambda r: data.annotations[r[1]]["area"])[:8]
        + data.dev[8:16]
    )
    evaluate(
        model, data, reconstruction, args.out / "vae_preflight", args.seed, codec=True
    )
    calls = []
    hook = model.decoder.register_forward_hook(lambda *unused: calls.append(1))
    evaluate(model, data, data.dev[:2], args.out / "single_step_preflight", args.seed)
    hook.remove()
    if len(calls) != 2:
        raise RuntimeError(
            f"Expected exactly one MMDiT call per case, got {len(calls)}"
        )
    write_json(
        args.out / "one_step_audit.json",
        {"images": 2, "mmdit_calls": len(calls), "cfg_branches": 1},
    )
    rows = []
    for batch in args.probe_batches:
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            samples = [data[i] for i in range(batch)]
            times = []
            for attempt in range(2):
                torch.cuda.synchronize()
                start = time.monotonic()
                loss, _ = model.loss(samples, rng)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("Nonfinite probe loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    trainable, 1.0, error_if_nonfinite=True
                )
                if not float(norm) > 0:
                    raise RuntimeError("No LoRA gradient")
                monitored = next(
                    p
                    for p in trainable
                    if p.grad is not None and torch.count_nonzero(p.grad).item()
                )
                before = monitored.detach().clone()
                optimizer.step()
                if torch.equal(before, monitored):
                    raise RuntimeError("LoRA weights did not update")
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                times.append(time.monotonic() - start)
            record = {
                "microbatch": batch,
                "loss": loss.item(),
                "grad_norm": float(norm),
                "seconds": times[-1],
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "samples_per_second": batch / times[-1],
                "ok": True,
            }
        except torch.cuda.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True)
            record = {
                "microbatch": batch,
                "ok": False,
                "reason": "CUDA OOM under allocator cap",
            }
        print("PROBE", json.dumps(record), flush=True)
        rows.append(record)
        write_json(args.out / "probe.json", rows)
        if not record["ok"]:
            break


def training_progress(step, config):
    elapsed = step - config.get("sampling_start_step", 0)
    return dict(
        samples_seen=config.get("sampling_start_samples", 0) + elapsed * config["global_batch"],
        microbatches_seen=config.get("sampling_start_microbatch", 0) + elapsed * config["gradient_accumulation"],
    )


def save_checkpoint(path, model, optimizer, step, config):
    from peft import get_peft_model_state_dict

    payload = {
        "step": step,
        **training_progress(step, config),
        "adapter": {
            k: v.cpu() for k, v in get_peft_model_state_dict(model.decoder).items()
        },
        "optimizer": optimizer.state_dict(),
        "config": config,
    }
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def evaluate_fixed_splits(model, data, out, seed):
    evaluate(model, data, data.dev[:16], out / "dev16", seed)
    evaluate(model, data, data.heldout, out / "heldout128", seed)
    evaluate(model, data, data.switch, out / "switch32", seed)


def audit_latent_cache(model, data, out):
    indices = sorted(random.Random(42).sample(range(len(data)), 8))
    rows = [data[i] for i in indices]
    cache = model.latent_cache
    with torch.no_grad():
        cached_gt = model.mask_latent(rows)
        cached_rgb = cache.get("rgb", [r[4][0] for r in rows], model.device)
        model.latent_cache = None
        try:
            original_gt = model.mask_latent(rows)
            original_rgb = model.conditions(rows)["conditional_input"]
            original_rgb = torch.cat(original_rgb)
        finally:
            model.latent_cache = cache
        results = {}
        for name, actual, expected in (("mask", cached_gt, original_gt), ("rgb", cached_rgb, original_rgb)):
            relative = float((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12))
            maximum = float((actual.float() - expected.float()).abs().max())
            if not torch.isfinite(actual).all() or relative > 0.01:
                raise ValueError(f"Cached {name} latents disagree with online VAE: {relative}")
            results[name] = dict(relative_l2=relative, max_abs=maximum)
        write_json(out / "cache_audit.json", dict(samples=[r[4] for r in rows], results=results))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["audit", "probe", "train", "eval"], required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--microbatch", type=int, default=1)
    p.add_argument("--probe-batches", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    p.add_argument("--cap-gib", type=float, default=24.0)
    p.add_argument("--reserve-gib", type=float, default=18.0)
    p.add_argument("--global-batch", type=int, default=1024)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--save-every", type=int)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=Path)
    p.add_argument("--latent-cache", type=Path)
    p.add_argument("--packed-lengths", action="store_true")
    p.add_argument("--allow-performance-resume", action="store_true")
    p.add_argument("--allow-batch-resume", action="store_true")
    p.add_argument("--allow-world-resume", action="store_true")
    args = p.parse_args()
    if args.cap_gib <= 0 or args.reserve_gib < 0:
        p.error("--cap-gib must be positive and --reserve-gib must be nonnegative")
    if args.save_every is not None and args.save_every <= 0:
        p.error("--save-every must be positive")
    save_every = args.save_every or 10
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world not in (1, 2) or (args.mode != "train" and world != 1):
        raise ValueError("Train on one or two cards, other modes on one card")
    denominator = args.microbatch * world
    if denominator <= 0 or args.global_batch % denominator:
        raise ValueError("microbatch × world size must divide global batch")
    accumulation = args.global_batch // denominator
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "train" and (args.out / "run_config.json").exists():
        raise FileExistsError("Use a fresh run directory, including when resuming a checkpoint")
    torch.set_num_threads(2)
    data = RefCOCO(args.data, args.seed)
    if rank == 0:
        write_json(args.out / "data_manifest.json", data.provenance)
    if args.mode == "audit":
        for row in [data.train[0], data.train[-1], *data.dev[:4], *data.switch[:4]]:
            data.load(row)
        sigmas = sigma_sample(100000, "cpu", torch.Generator().manual_seed(args.seed))
        ratio = (sigmas >= 0.85).float().mean().item()
        assert 0.89 < ratio < 0.91
        gt = torch.randn(3, 4)
        eps = torch.randn_like(gt)
        sigma = sigmas[:3, None]
        torch.testing.assert_close(
            (1 - sigma) * gt + sigma * eps - sigma * (eps - gt), gt
        )
        print(
            "AUDIT",
            json.dumps(
                {
                    "train": len(data),
                    "dev": len(data.dev),
                    "heldout": len(data.heldout),
                    "switch_pairs": len(data.switch) // 2,
                    "high_noise_fraction": ratio,
                }
            ),
            flush=True,
        )
        return
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    free, total = torch.cuda.mem_get_info(device)
    if free / 2**30 < args.cap_gib + args.reserve_gib:
        raise RuntimeError(
            f"GPU free {free / 2**30:.1f} GiB, cap {args.cap_gib} GiB "
            f"plus {args.reserve_gib} GiB reserve required"
        )
    torch.cuda.set_per_process_memory_fraction(
        args.cap_gib * 2**30 / total, device=device
    )
    if world == 2:
        dist.init_process_group("nccl", timeout=timedelta(hours=1))
    torch.manual_seed(args.seed)
    print("MODEL_LOADING", rank, flush=True)
    model = MaskModel(
        args.model, device, lora=args.mode != "eval" or args.resume is not None
    )
    if args.latent_cache:
        from refseg_acceleration import LatentCache, cache_identity

        model.latent_cache = LatentCache(args.latent_cache, cache_identity(args.model, data), data)
        if rank == 0:
            audit_latent_cache(model, data, args.out)
        if world == 2:
            dist.barrier()
        torch.cuda.empty_cache()
    trainable = [p for p in model.decoder.parameters() if p.requires_grad]
    print("MODEL_READY", rank, sum(p.numel() for p in trainable), flush=True)
    if args.mode == "eval":
        if args.resume:
            from peft import set_peft_model_state_dict

            set_peft_model_state_dict(
                model.decoder, torch.load(args.resume, map_location="cpu")["adapter"]
            )
        evaluate_fixed_splits(model, data, args.out, args.seed)
        return
    if not trainable:
        raise RuntimeError("LoRA matched no parameters")
    optimizer = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0.01)
    if args.mode == "probe":
        run_probe(args, model, data, optimizer, trainable)
        return
    config = {
        "resolution": SIZE,
        "updates": args.steps,
        "microbatch": args.microbatch,
        "world_size": world,
        "gradient_accumulation": accumulation,
        "global_batch": args.global_batch,
        "seed": args.seed,
        "train_samples": len(data),
        "refs_sha256": data.provenance["refs_sha256"],
        "instances_sha256": data.provenance["instances_sha256"],
        "checkpoint": str(args.model.resolve()),
        "lora_rank": 16,
        "lora_alpha": 16,
        "lora_targets": LORA_TARGETS,
        "noise_a": 0.05,
        "denoiser_steps": 1,
        "warmup_updates": 25,
        "learning_rate": 1e-4,
        "memory_cap_gib_per_gpu": args.cap_gib,
        "prompt": PROMPT,
        "mask_threshold_rgb_all_channels": 128,
        "source_sha256": digest(Path(__file__)),
    }
    if args.save_every is not None:
        config["save_every"] = save_every
    if args.reserve_gib != 18.0:
        config["memory_reserve_gib"] = args.reserve_gib
    if args.latent_cache or args.packed_lengths:
        config["performance"] = dict(
            latent_cache=str(args.latent_cache.resolve()) if args.latent_cache else None,
            cache_manifest_sha256=digest(args.latent_cache / "manifest.json") if args.latent_cache else None,
            packed_lengths=args.packed_lengths, gradient_checkpointing=True,
            find_unused_parameters=False, gradient_as_bucket_view=True,
            module_sha256=digest(Path(__file__).with_name("refseg_acceleration.py")),
        )
    first_step, starting_samples, starting_microbatch = 0, 0, 0
    if args.resume:
        from peft import set_peft_model_state_dict

        state = torch.load(args.resume, map_location="cpu")
        bookkeeping = {"sampling_start_step", "sampling_start_samples", "sampling_start_microbatch"}
        previous_config = {k: v for k, v in state["config"].items() if k not in bookkeeping}
        previous_config["checkpoint"] = str(Path(previous_config["checkpoint"]).resolve())
        migration = previous_config != config
        if migration:
            from refseg_acceleration import COMPATIBLE_TRAINING_SOURCES

            allowed = {
                "microbatch", "gradient_accumulation", "source_sha256", "performance", "save_every",
                "memory_cap_gib_per_gpu", "memory_reserve_gib",
            }
            if args.allow_batch_resume:
                allowed.update({"global_batch", "updates"})
            if args.allow_world_resume:
                allowed.add("world_size")
            previous = {k: v for k, v in previous_config.items() if k not in allowed}
            current = {k: v for k, v in config.items() if k not in allowed}
            known_source = state["config"]["source_sha256"] in (*COMPATIBLE_TRAINING_SOURCES, config["source_sha256"])
            permitted = args.allow_performance_resume or args.allow_batch_resume or args.allow_world_resume
            if not permitted or previous != current or not known_source:
                raise ValueError("Resume config mismatch outside the explicit performance migration")
        set_peft_model_state_dict(model.decoder, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        first_step = state["step"]
        if args.steps <= first_step:
            raise ValueError("The target update count must exceed the resumed checkpoint step")
        previous_progress = training_progress(first_step, state["config"])
        starting_samples = int(state.get("samples_seen", previous_progress["samples_seen"]))
        starting_microbatch = int(state.get("microbatches_seen", previous_progress["microbatches_seen"]))
        previous_world = state["config"]["world_size"]
        if previous_world != world:
            global_noise_cursor = starting_microbatch * previous_world
            if not args.allow_world_resume or global_noise_cursor % world:
                raise ValueError("World-size migration requires an aligned global noise cursor")
            starting_microbatch = global_noise_cursor // world
        if any(float(s["step"]) != first_step for s in optimizer.state.values()):
            raise ValueError("Optimizer step differs from checkpoint cursor")
    config.update(sampling_start_step=first_step, sampling_start_samples=starting_samples,
                  sampling_start_microbatch=starting_microbatch)
    if args.resume and rank == 0:
        write_json(args.out / "resume_migration.json", dict(
            checkpoint=str(args.resume.resolve()), checkpoint_sha256=digest(args.resume),
            step=first_step, samples_seen=starting_samples, microbatches_seen=starting_microbatch,
            previous_world_size=state["config"]["world_size"], world_size=world,
            global_noise_cursor=starting_microbatch * world,
            previous_config=state["config"], current_config=config, optimizer_restored=True,
            noise_streams="Continue the absolute global microbatch RNG cursor",
        ))
    if rank == 0:
        write_json(args.out / "run_config.json", config)
        write_json(
            args.out / "status.json",
            {
                "status": "baseline" if first_step == 0 else "training",
                "step": first_step,
                **training_progress(first_step, config),
                "updates": args.steps,
            },
        )
        print("TRAIN_CONFIG", json.dumps(config), flush=True)
    if world == 2:
        model.forward = DistributedDataParallel(
            model.decoder,
            device_ids=[local_rank],
            broadcast_buffers=False,
            find_unused_parameters="performance" not in config,
            gradient_as_bucket_view="performance" in config,
        )
    if first_step == 0:
        if rank == 0:
            ddp = model.forward
            model.forward = model.decoder
            evaluate_fixed_splits(model, data, args.out / "eval-0000", args.seed)
            model.forward = ddp
            write_json(
                args.out / "status.json",
                {"status": "training", "step": 0, "updates": args.steps},
            )
        if world == 2:
            dist.barrier()
    model.decoder.train()
    first_micro = first_step * accumulation
    batch_plan = batches(
        len(data),
        args.microbatch,
        world,
        rank,
        first_micro,
        args.steps * accumulation,
        args.seed,
        sample_offset=starting_samples,
    )
    loader = DataLoader(
        data, batch_sampler=batch_plan, collate_fn=keep_list, num_workers=args.workers
    )
    rng = torch.Generator(device=device)
    report = torch.zeros(2, device=device)
    start = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    for micro, rows in enumerate(loader, first_micro):
        complete = (micro + 1) % accumulation == 0
        # The first real microbatch also synchronizes to verify NCCL before a long accumulation.
        # Its averaged gradient is identical on both ranks and survives the final averaging.
        sync = complete or micro == first_micro
        attention_context = nullcontext()
        if args.packed_lengths:
            from refseg_acceleration import packed_lengths

            attention_context = packed_lengths(model)
        with attention_context, model.forward.no_sync() if world == 2 and not sync else nullcontext():
            absolute_microbatch = starting_microbatch + micro - first_micro
            rng.manual_seed(args.seed + 1000000 + absolute_microbatch * world + rank)
            loss, high = model.loss(rows, rng)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite loss at microbatch {micro}")
            (loss / accumulation).backward()
        if micro == first_micro:
            if any(p.grad is None for p in trainable):
                raise RuntimeError("First backward pass has a missing LoRA gradient")
            check = torch.nn.utils.clip_grad_norm_(trainable, float("inf"), error_if_nonfinite=True)
            if not float(check) > 0:
                raise RuntimeError("First backward pass has no LoRA gradient")
            if rank == 0:
                print("FIRST_BACKWARD_VERIFIED", world, len(rows), float(check), flush=True)
        report += torch.stack((loss.detach() * len(rows), high.float()))
        if rank == 0 and (micro == first_micro or (micro + 1) % 16 == 0):
            print(
                "MICRO",
                micro + 1,
                "pending_update",
                micro // accumulation + 1,
                "loss",
                round(loss.item(), 6),
                "seconds",
                round(time.monotonic() - start, 2),
                flush=True,
            )
        if not complete:
            continue
        step = (micro + 1) // accumulation
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        if step == 1 and not float(norm) > 0:
            raise RuntimeError("First update has no LoRA gradient")
        if step == 1:
            monitored = next(
                p
                for p in trainable
                if p.grad is not None and torch.count_nonzero(p.grad).item()
            )
            before = monitored.detach().clone()
        lr = 1e-4 * min(1.0, step / 25)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.step()
        if step == 1 and torch.equal(before, monitored):
            raise RuntimeError("First optimizer update did not change LoRA weights")
        optimizer.zero_grad(set_to_none=True)
        if world == 2:
            dist.all_reduce(report)
        if rank == 0:
            row = {
                "step": step,
                "loss": report[0].item() / args.global_batch,
                "grad_norm": float(norm),
                "lr": lr,
                "high_noise_fraction": report[1].item() / args.global_batch,
                **training_progress(step, config),
                "seconds": time.monotonic() - start,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            }
            print("STEP", json.dumps(row), flush=True)
            with (args.out / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            write_json(
                args.out / "status.json",
                {"status": "training", **row, "updates": args.steps},
            )
            if (
                (args.save_every is None and step == first_step + 1)
                or step % save_every == 0
                or step == args.steps
            ):
                save_checkpoint(
                    args.out / f"checkpoint-{step:04d}.pt",
                    model,
                    optimizer,
                    step,
                    config,
                )
        stop = torch.tensor(int(rank == 0 and (args.out / "save_and_stop.request").exists()), device=device)
        if world == 2:
            dist.broadcast(stop, src=0)
        if stop.item():
            if rank == 0:
                save_checkpoint(args.out / f"checkpoint-{step:04d}.pt", model, optimizer, step, config)
                write_json(args.out / "status.json", {"status": "stopped_after_checkpoint", **row, "updates": args.steps})
            if world == 2:
                dist.barrier()
                dist.destroy_process_group()
            return
        if step in (100, 250, args.steps):
            if world == 2:
                dist.barrier()
            if rank == 0:
                ddp = model.forward
                model.forward = model.decoder
                if step == args.steps:
                    evaluate_fixed_splits(
                        model, data, args.out / f"eval-{step:04d}", args.seed
                    )
                else:
                    evaluate(
                        model,
                        data,
                        data.dev[:16],
                        args.out / f"eval-{step:04d}" / "dev16",
                        args.seed,
                    )
                model.forward = ddp
            if world == 2:
                dist.barrier()
        report.zero_()
        start = time.monotonic()
    if rank == 0:
        write_json(
            args.out / "status.json",
            {
                "status": "complete",
                "step": args.steps,
                "updates": args.steps,
                **training_progress(args.steps, config),
            },
        )
    if world == 2:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
