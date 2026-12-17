"""Verified latent caching and attention metadata reuse for RefSeg training."""

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
from types import MethodType

import numpy as np
import torch


LEGACY_SOURCE_SHA256 = "926bc7c313e0a55aa689b826656dce82dff5828e38a3203d14249c6a577f8149"
COMPATIBLE_TRAINING_SOURCES = (
    LEGACY_SOURCE_SHA256,
    "0295229b71d29474da24d3afe3bbbd4db65e4a34131bca434d07afe0c949863b",
    "ad40376c8ae1e612e730fe0065a32d779df928a37d832d671f82a141b05c1fca",
    "a2658da904993d280bba4833ee0309122932a15d7cffc9e32c09ee9e24cfa249",
    "40775190cbb9a97c1c6293b8c1827636a113b8e73e08688af4b51178e1a0fdfe",
)


def cache_identity(model_path, data):
    model_path = model_path.resolve()
    files = [model_path / "vae/config.json", model_path / "processor/processor_config.json"]
    files.extend(sorted((model_path / "vae").glob("*.safetensors")))
    if len(files) < 3 or not all(p.is_file() for p in files):
        raise FileNotFoundError("Expected local VAE weights and processor configuration")
    return dict(
        format="refseg_bf16_vae_mode_v1", resolution=512, latent_shape=[16, 64, 64],
        model=str(model_path), refs_sha256=data.provenance["refs_sha256"],
        instances_sha256=data.provenance["instances_sha256"],
        preprocessing_sha256=hashlib.sha256(inspect.getsource(type(data).load).encode()).hexdigest(),
        encoder_source_sha256=hashlib.sha256((Path(__file__).parents[1] / "internvlu/diffusion/pipeline_internvlu_generation_decoder.py").read_bytes()).hexdigest(),
        processor_sha256=hashlib.sha256((Path(__file__).parents[1] / "internvlu/processing_internvlu.py").read_bytes()).hexdigest(),
        model_files={str(p.relative_to(model_path)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    )


class LatentCache:
    def __init__(self, folder, identity, data):
        folder = Path(folder)
        self.manifest = folder / "manifest.json"
        manifest = json.loads(self.manifest.read_text())
        if manifest["identity"] != identity or manifest["status"] != "complete":
            raise ValueError("Latent cache is incomplete or belongs to different inputs")
        expected = dict(rgb=sorted({r[0] for r in data.train}), mask=sorted({r[1] for r in data.train}))
        self.arrays, self.lookup = {}, {}
        for kind in expected:
            if manifest["ids"][kind] != expected[kind]:
                raise ValueError(f"Incomplete {kind} cache coverage")
            self.arrays[kind], self.lookup[kind] = [], {}
            cursor = 0
            for part in sorted(manifest["parts"][kind], key=lambda p: p["start"]):
                if part["start"] != cursor:
                    raise ValueError("Latent shard gap or overlap")
                path = folder / part["file"]
                if path.stat().st_size != part["bytes"]:
                    raise ValueError("Latent shard size mismatch")
                with path.open("rb") as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != part["sha256"]:
                        raise ValueError("Latent shard checksum mismatch")
                array = np.load(path, mmap_mode="r", allow_pickle=False)
                if array.dtype != np.uint16 or list(array.shape) != [part["count"], 16, 64, 64]:
                    raise ValueError("Latent shard tensor format mismatch")
                part_index = len(self.arrays[kind])
                self.arrays[kind].append(array)
                for i in range(part["count"]):
                    self.lookup[kind][expected[kind][cursor + i]] = (part_index, i)
                cursor += part["count"]
            if cursor != len(expected[kind]):
                raise ValueError("Latent cache is missing records")

    def get(self, kind, ids, device):
        if any(i not in self.lookup[kind] for i in ids):
            return None
        positions = [self.lookup[kind][i] for i in ids]
        bits = np.stack([self.arrays[kind][part][i] for part, i in positions])
        return torch.from_numpy(bits).view(torch.bfloat16).to(device)


@contextmanager
def packed_lengths(model):
    from internvlu.diffusion.internvlu_transformer import flash_attn_varlen_func

    lengths, originals = {}, []

    def attention(processor, query_states, key_states, value_states, attention_mask,
                  query_length, dropout=0.0, softmax_scale=None, use_sliding_windows=False):
        if use_sliding_windows or processor.is_causal:
            raise ValueError("Length reuse requires noncausal, full attention")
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
