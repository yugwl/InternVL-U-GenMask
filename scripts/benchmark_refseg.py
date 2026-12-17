"""Compare RefSeg training speed using the same saved LoRA and fixed inputs."""

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
import gc
import json
import os
from pathlib import Path
import pwd
import random
import statistics
import subprocess
import time
from types import MethodType

import torch

from train_refseg import MaskModel, PROMPT, RefCOCO, SIZE, digest, sigma_sample, write_json


def gpu_state(index):
    fields = subprocess.check_output(
        ["nvidia-smi", f"--id={index}", "--query-gpu=uuid,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")
    processes = []
    for line in subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True,
    ).splitlines():
        uuid, pid, memory = [s.strip() for s in line.split(",")]
        if uuid != fields[0].strip():
            continue
        try:
            owner = pwd.getpwuid(os.stat(f"/proc/{pid}").st_uid).pw_name
        except (FileNotFoundError, KeyError):
            continue
        processes.append(dict(pid=int(pid), owner=owner, memory_mib=int(memory)))
    state = dict(uuid=fields[0].strip(), free_mib=int(fields[1]), utilization=int(fields[2]), processes=processes)
    if any(p["owner"] == "huangliang" for p in processes):
        raise RuntimeError("Selected GPU has a huangliang process")
    return state


@contextmanager
def vocabulary_head(model, skip):
    llm = model.pipe.vlm.language_model
    original = llm.lm_head
    if skip:
        llm.lm_head = torch.nn.Identity()
    try:
        yield
    finally:
        llm.lm_head = original


@contextmanager
def packed_lengths(model, enabled):
    if not enabled:
        yield
        return
    from internvlu.diffusion.internvlu_transformer import flash_attn_varlen_func

    lengths = {}
    originals = []

    def attention(processor, query_states, key_states, value_states, attention_mask,
                  query_length, dropout=0.0, softmax_scale=None, use_sliding_windows=False):
        if use_sliding_windows or processor.is_causal:
            raise ValueError("Length reuse supports this model's noncausal, full attention")
        assert query_states.shape[0] == key_states.shape[0] == value_states.shape[0] == 1
        key = (attention_mask.data_ptr(), tuple(attention_mask.shape), attention_mask._version)
        if key not in lengths:
            cu = attention_mask.squeeze(0).to(torch.int32)
            lengths[key] = (cu, int((cu[1:] - cu[:-1]).max().item()))
        cu, maximum = lengths[key]
        return flash_attn_varlen_func(
            q=query_states.squeeze(0), k=key_states.squeeze(0), v=value_states.squeeze(0),
            cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=maximum, max_seqlen_k=maximum,
            dropout_p=dropout, softmax_scale=softmax_scale, causal=False,
        ).unsqueeze(0)

    for block in model.decoder.transformer_blocks:
        processor = block.attn.processor
        originals.append((processor, processor._flash_attention_forward_pack))
        processor._flash_attention_forward_pack = MethodType(attention, processor)
    try:
        yield
    finally:
        for processor, original in originals:
            processor._flash_attention_forward_pack = original


class BenchModel(MaskModel):
    def __init__(self, checkpoint, device):
        super().__init__(checkpoint, device, lora=True)
        self.options = set()
        self.collect = False
        self.cache = {name: {} for name in ("rgb", "mask", "vision", "condition")}
        self.stages = None

    @contextmanager
    def stage(self, name):
        if self.stages is not None:
            torch.cuda.synchronize()
            start = time.perf_counter()
        with torch.profiler.record_function(name):
            yield
        if self.stages is not None:
            torch.cuda.synchronize()
            self.stages[name] = self.stages.get(name, 0.0) + time.perf_counter() - start

    @torch.no_grad()
    def conditions(self, rows):
        if "condition_cache" in self.options:
            cached = [self.cache["condition"][tuple(r[4])] for r in rows]
            return {
                k: torch.cat([c[k] for c in cached]).to(self.device)
                if isinstance(cached[0][k], torch.Tensor)
                else [v.to(self.device) for c in cached for v in c[k]]
                for k in cached[0]
            }
        with self.stage("processor_and_transfer"):
            inputs = self.pipe.processor(
                image=[r[0] for r in rows], prompt=[PROMPT.format(target=r[4][-1]) for r in rows],
                generation_mode="image", full_condition_only=True, height=SIZE, width=SIZE,
                padding=True, return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.stage("vision_encoder"):
            if "vision_cache" in self.options:
                features = torch.cat([self.cache["vision"][r[4][0]] for r in rows]).to(self.device)
            else:
                features = self.pipe.vlm.extract_feature(inputs["pixel_values"])
            if self.collect:
                for r, feature in zip(rows, features.split(1)):
                    self.cache["vision"][r[4][0]] = feature.cpu()
        with self.stage("language_model"):
            with vocabulary_head(self, "skip_logits" in self.options):
                hidden = self.pipe.vlm.generate_hidden_states(
                    input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                    pixel_values=inputs["pixel_values"], visual_features=features,
                ).hidden_states
        with self.stage("prepare_condition"):
            cond = self.pipe._prepare_diffusion_inputs(**inputs, vlm_hidden_states=hidden)
        with self.stage("rgb_vae"):
            if "vae_cache" in self.options:
                rgb = torch.cat([self.cache["rgb"][r[4][0]] for r in rows]).to(self.device)
            else:
                rgb = self.pipe.image_pipeline.pixels_to_latents(torch.cat(cond["conditional_image"]))
            if self.collect:
                for r, latent in zip(rows, rgb.split(1)):
                    self.cache["rgb"][r[4][0]] = latent.cpu()
        with self.stage("condition_projection"):
            ctx, attn, tokens = self.pipe.generation_decoder.prepare_forward_input(
                cond["encoder_hidden_states"], encoder_image_token_mask=cond["encoder_image_token_mask"],
            )
        result = dict(
            encoder_hidden_states=ctx, encoder_attention_mask=attn, encoder_image_token_mask=tokens,
            conditional_input=list(rgb.split(1)), image_fhw_cond=cond["image_fhw_cond"],
            image_grid_thw_gen=cond["image_grid_thw_gen"], image_grid_thw_gen_cond=cond["image_grid_thw_gen_cond"],
        )
        if self.collect:
            for i, r in enumerate(rows):
                self.cache["condition"][tuple(r[4])] = {
                    k: v[i:i + 1].cpu() if isinstance(v, torch.Tensor) else [v[i].cpu()]
                    for k, v in result.items()
                }
        return result

    @torch.no_grad()
    def mask_latent(self, rows):
        with self.stage("mask_vae"):
            if "vae_cache" in self.options:
                return torch.cat([self.cache["mask"][r[4][1]] for r in rows]).to(self.device).float()
            latent = super().mask_latent(rows)
            if self.collect:
                for r, z in zip(rows, latent.split(1)):
                    self.cache["mask"][r[4][1]] = z.to(torch.bfloat16).cpu()
            return latent


def gradient_vector(trainable):
    if any(p.grad is None for p in trainable):
        raise RuntimeError("Missing LoRA gradient")
    grad = torch.cat([p.grad.detach().flatten() for p in trainable])
    if not torch.isfinite(grad).all() or grad.norm() == 0:
        raise RuntimeError("Invalid LoRA gradient")
    return grad.float().cpu()


def iteration_body(model, rows, optimizer, trainable, capture=False):
    optimizer.zero_grad(set_to_none=True)
    rng = torch.Generator(device=model.device).manual_seed(20501105)
    with model.stage("conditions_total"):
        cond = model.conditions(rows)
    gt = model.mask_latent(rows)
    sigma = sigma_sample(len(rows), model.device, rng)
    eps = torch.randn(gt.shape, device=model.device, generator=rng)
    mix = sigma[:, None, None, None]
    with model.stage("mmdit_forward"):
        prediction = model.velocity((1 - mix) * gt + mix * eps, sigma, cond)
        loss = torch.nn.functional.mse_loss(prediction, eps - gt)
    with model.stage("mmdit_backward"):
        loss.backward()
    if not torch.isfinite(loss).item():
        raise RuntimeError("Nonfinite loss")
    grad = gradient_vector(trainable) if capture else None
    with model.stage("clip_and_optimizer"):
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
    return loss.item(), float(norm), grad


def iteration(model, rows, optimizer, trainable, capture=False):
    with packed_lengths(model, "packed_lengths" in model.options):
        return iteration_body(model, rows, optimizer, trainable, capture)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu-index", type=int, required=True)
    p.add_argument("--cap-gib", type=float, default=24)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--shared-ok", action="store_true")
    p.add_argument("--suite", choices=["initial", "followup"], default="initial")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    initial_gpu = gpu_state(args.gpu_index)
    if initial_gpu["processes"] and not args.shared_ok:
        raise RuntimeError("Exclusive benchmark requires a GPU without compute processes")
    if initial_gpu["free_mib"] < (args.cap_gib + 18) * 1024:
        raise RuntimeError("Insufficient free memory for cap plus reserve")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != initial_gpu["uuid"]:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must contain only the selected GPU UUID")
    write_json(args.out / "admission.json", dict(
        time=datetime.now().astimezone().isoformat(), gpu=initial_gpu, exclusive=not initial_gpu["processes"],
        source_sha256=digest(Path(__file__)), training_source_sha256=digest(Path(__file__).with_name("train_refseg.py")),
        checkpoint=str(args.checkpoint), checkpoint_sha256=digest(args.checkpoint), cap_gib=args.cap_gib,
    ))
    (args.out / "benchmark_refseg.py").write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    _, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(args.cap_gib * 2**30 / total)
    torch.manual_seed(42)
    data = RefCOCO(args.data, 42)
    selected = random.Random(20501105).sample(range(len(data)), 32)
    rows = [data[i] for i in selected]
    write_json(args.out / "samples.json", [r[4] for r in rows])
    print("MODEL_LOADING", flush=True)
    model = BenchModel(args.model, torch.device("cuda", 0))
    from peft import set_peft_model_state_dict

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    from refseg_acceleration import COMPATIBLE_TRAINING_SOURCES

    if state["config"]["source_sha256"] not in (*COMPATIBLE_TRAINING_SOURCES, digest(Path(__file__).with_name("train_refseg.py"))):
        raise RuntimeError("Original training source differs from checkpoint")
    set_peft_model_state_dict(model.decoder, state["adapter"])
    trainable = [v for v in model.decoder.parameters() if v.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0.01)

    def restore():
        optimizer.zero_grad(set_to_none=True)
        set_peft_model_state_dict(model.decoder, state["adapter"])

    print("MODEL_READY", flush=True)
    model.decoder.train()
    expected = MaskModel.conditions(model, rows[:8])
    observed = model.conditions(rows[:8])
    for key, value in expected.items():
        left = [value] if isinstance(value, torch.Tensor) else value
        right = [observed[key]] if isinstance(observed[key], torch.Tensor) else observed[key]
        for a, b in zip(left, right):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    del expected, observed
    print("ORIGINAL_CONDITIONS_MATCH", flush=True)
    model.collect = True
    for i in range(0, len(rows), 8):
        model.conditions(rows[i:i + 8])
        model.mask_latent(rows[i:i + 8])
    model.collect = False
    cache_bytes = {k: sum(
        v.numel() * v.element_size() if isinstance(v, torch.Tensor) else sum(
            z.numel() * z.element_size() for value in v.values()
            for z in ([value] if isinstance(value, torch.Tensor) else value)
        ) for v in values.values()
    ) for k, values in model.cache.items()}
    write_json(args.out / "cache_sample_bytes.json", cache_bytes)
    restore()
    model.stages = {}
    baseline_loss, _, reference = iteration(model, rows[:8], optimizer, trainable, capture=True)
    write_json(args.out / "baseline_stages.json", dict(seconds=model.stages, loss=baseline_loss))
    model.stages = None
    restore()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
        iteration(model, rows[:8], optimizer, trainable)
        torch.cuda.synchronize()
    kernels = Counter(event.name for event in prof.events() if "cuda" in str(event.device_type).lower() and "flash" in event.name.lower())
    operators = [dict(name=e.key, count=e.count, cpu_us=e.cpu_time_total, device_us=e.device_time_total)
                 for e in prof.key_averages() if "flash" in e.key.lower() or e.key in ("aten::item", "cudaStreamSynchronize")]
    write_json(args.out / "attention_profile.json", dict(kernels=dict(kernels), operators=operators))
    if not any("bwd" in name.lower() or "backward" in name.lower() for name in kernels):
        raise RuntimeError("No FlashAttention backward kernel found")
    del prof
    print("FLASH_KERNELS_VERIFIED", len(kernels), flush=True)
    variants = {
        "baseline": (True, set(), 8),
        "no_checkpoint": (False, set(), 8),
        "skip_logits": (True, {"skip_logits"}, 8),
        "vae_cache": (True, {"vae_cache"}, 8),
        "vision_cache": (True, {"vae_cache", "vision_cache", "skip_logits"}, 8),
        "condition_cache": (True, {"condition_cache", "vae_cache"}, 8),
        "fast8": (False, {"vae_cache", "vision_cache", "skip_logits"}, 8),
        "fast16": (False, {"vae_cache", "vision_cache", "skip_logits"}, 16),
        "fast32": (False, {"vae_cache", "vision_cache", "skip_logits"}, 32),
    }
    if args.suite == "followup":
        variants = {
            "baseline": (True, set(), 8),
            "packed_lengths": (True, {"packed_lengths"}, 8),
            "vae_cache": (True, {"vae_cache"}, 8),
            "cached_lengths8": (True, {"vae_cache", "packed_lengths"}, 8),
            "cached_lengths16": (True, {"vae_cache", "packed_lengths"}, 16),
            "cached_lengths32": (True, {"vae_cache", "packed_lengths"}, 32),
            "no_checkpoint1": (False, set(), 1),
            "no_checkpoint2": (False, set(), 2),
            "no_checkpoint4": (False, set(), 4),
            "cached_no_checkpoint4": (False, {"vae_cache", "packed_lengths"}, 4),
            "condition_lengths8": (True, {"condition_cache", "vae_cache", "packed_lengths"}, 8),
        }
    results, checks, failed = [], {}, set()
    for repeat in range(args.repeats + 1):
        names = list(variants)
        random.Random(42 + repeat).shuffle(names)
        for name in names:
            if name in failed:
                continue
            snapshot = gpu_state(args.gpu_index)
            checkpointing, options, batch = variants[name]
            model.options = options
            model.decoder.enable_gradient_checkpointing() if checkpointing else model.decoder.disable_gradient_checkpointing()
            restore()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            record = dict(variant=name, repeat=repeat, warmup=repeat == 0, microbatch=batch, gpu=snapshot)
            try:
                torch.cuda.synchronize()
                start = time.perf_counter()
                loss, norm, _ = iteration(model, rows[:batch], optimizer, trainable)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                record.update(ok=True, seconds=seconds, samples_per_second=batch / seconds,
                              peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                              peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                              loss=loss, grad_norm=norm)
                if repeat == 0 and batch == 8:
                    restore()
                    loss, _, grad = iteration(model, rows[:batch], optimizer, trainable, capture=True)
                    reference64, grad64 = reference.double(), grad.double()
                    relative = float((grad64 - reference64).norm() / reference64.norm())
                    cosine = float(torch.nn.functional.cosine_similarity(grad64, reference64, dim=0))
                    checks[name] = dict(loss=loss, loss_abs_diff=abs(loss-baseline_loss), gradient_relative_l2=relative, gradient_cosine=cosine)
                    if abs(loss-baseline_loss) > 1e-5 or relative > 0.01 or cosine < 0.999:
                        raise RuntimeError(f"Numerical comparison failed: {checks[name]}")
            except torch.cuda.OutOfMemoryError:
                failed.add(name)
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                record.update(ok=False, reason="CUDA OOM under allocator cap")
            results.append(record)
            write_json(args.out / "results.json", results)
            write_json(args.out / "numerical_checks.json", checks)
            print("RESULT", json.dumps({k:v for k,v in record.items() if k!="gpu"}), flush=True)
    summary = []
    for name in variants:
        records = [r for r in results if r["variant"] == name and r["ok"] and not r["warmup"]]
        if records:
            seconds = [r["seconds"] for r in records]
            summary.append(dict(variant=name, microbatch=variants[name][2], repetitions=len(records),
                                median_seconds=statistics.median(seconds), min_seconds=min(seconds), max_seconds=max(seconds),
                                median_samples_per_second=variants[name][2] / statistics.median(seconds),
                                peak_reserved_gib=max(r["peak_reserved_gib"] for r in records)))
    write_json(args.out / "summary.json", dict(status="complete", shared_gpu=bool(initial_gpu["processes"]),
        variants=summary, failed_variants=sorted(failed), numerical_checks=checks,
        scope="Single-GPU fixed-input forward/backward/optimizer timing; caches in CPU RAM; fresh gradients per microbatch"))
    print("COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
