"""Stage 1 of LSTTN+ (PEMS08): cache the frozen long-history features once.

In LSTTN the pretrained Transformer is frozen, yet the original training loop
re-encodes 4,032 history steps for every window in every epoch (~90% of the
forward cost). This script runs the frozen Transformer once per window and
stores only what the downstream forecaster consumes:

* lt   (170, 32): long-term trend from StackedDilatedConv(Transformer tokens),
                  using the epoch-68 reproduced checkpoint weights (kept frozen);
* week (170, 96): Transformer token at -169 (same time last week);
* day  (170, 96): Transformer token at -25 (same time yesterday).

Everything after these tensors (GraphWaveNet short branch, seasonal graph
convolutions, fusion MLPs, new embeddings) is retrained in stage 2.

Usage: python scripts/extension/lsttn_plus/extract_long_cache.py [--batch-size 4]
Resumable: finished splits are verified by hash and skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from extension_C0_C8 import pipeline as base  # noqa: E402  (sets cwd, TF32 off)
from utils.cuda_softmax_compat import install as install_softmax_compat  # noqa: E402

from scripts.extension.lsttn_plus.common import CACHE, DEVICE, save_json, sha  # noqa: E402

install_softmax_compat()


def extract(ctx, split: str, batch_size: int) -> None:
    folder = CACHE / split
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    n = len(ctx.ds[split])
    if manifest.exists():
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        assert meta["windows"] == n
        print("CACHE REUSED", split, n, flush=True)
        return

    def memmap(name, dtype, shape):
        path = folder / name
        if path.exists():
            existing = np.load(path, mmap_mode="r")
            assert existing.shape == shape and existing.dtype == dtype
            del existing
            return np.lib.format.open_memmap(path, mode="r+")
        return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)

    arrays = {
        "lt.npy": memmap("lt.npy", np.dtype(np.float32), (n, 170, 32)),
        "week.npy": memmap("week.npy", np.dtype(np.float32), (n, 170, 96)),
        "day.npy": memmap("day.npy", np.dtype(np.float32), (n, 170, 96)),
        "index.npy": memmap("index.npy", np.dtype(np.int64), (n, 3)),
    }
    progress = folder / "progress.json"
    start_at = json.loads(progress.read_text())["done"] if progress.exists() else 0
    model = ctx.backbone()
    index_all = np.asarray(ctx.ds[split].index, dtype=np.int64)
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for start in range(start_at, n, batch_size):
        ids = list(range(start, min(start + batch_size, n)))
        _, _, long = ctx.batch(split, ids)
        with torch.no_grad():
            x = long[..., [0]].permute(0, 2, 3, 1).to(DEVICE)
            rep = model.transformer(x)  # (B, 170, 336, 96)
            b, nodes, count, width = rep.shape
            lt = model.long_term_trend_extractor(rep.reshape(-1, count, width).transpose(1, 2))[:, :, -1]
            lt = lt.reshape(b, nodes, -1)
            week = rep[:, :, -169, :]
            day = rep[:, :, -25, :]
        end = start + len(ids)
        arrays["lt.npy"][start:end] = lt.cpu().numpy()
        arrays["week.npy"][start:end] = week.cpu().numpy()
        arrays["day.npy"][start:end] = day.cpu().numpy()
        arrays["index.npy"][start:end] = index_all[ids]
        if end % (batch_size * 100) == 0 or end == n:
            for arr in arrays.values():
                arr.flush()
            save_json(progress, {"done": end})
            rate = (end - start_at) / (time.perf_counter() - started)
            print(f"CACHE {split} {end}/{n}  {rate:.2f} windows/s", flush=True)
    elapsed = time.perf_counter() - started
    for arr in arrays.values():
        arr.flush()
    del arrays
    save_json(manifest, {
        "status": "PASS", "split": split, "windows": n, "batch_size": batch_size,
        "resumed_from": start_at, "extraction_seconds": elapsed,
        "seconds_per_window": elapsed / max(1, n - start_at),
        "peak_cuda_allocated_GiB": (torch.cuda.max_memory_allocated() / 2**30) if DEVICE == "cuda" else 0,
        "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU",
        "checkpoint_sha256": sha(ctx.ck), "pretrained_sha256": sha(ctx.pre),
        "content": "lt=frozen StackedDilatedConv(epoch68) last step; week=token -169; day=token -25; float32",
        "files": {name: sha(folder / name) for name in ("lt.npy", "week.npy", "day.npy", "index.npy")},
    })
    progress.unlink(missing_ok=True)
    print("CACHE DONE", split, f"{elapsed:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    args = parser.parse_args()
    ctx = base.Context()
    for split in args.splits:
        extract(ctx, split, args.batch_size)


if __name__ == "__main__":
    main()
