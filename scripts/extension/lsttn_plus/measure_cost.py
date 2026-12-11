"""Measure training and inference cost: original LSTTN pipeline vs LSTTN+ (same RTX 3050).

Original pipeline: every training step re-runs the frozen Transformer on 4,032 steps.
LSTTN+: Transformer + frozen long-trend conv run once per window (stage-1 cache);
training steps only touch the cached 224-d node features + the 12-step short window.

Outputs results/extension/lsttn_plus_v1/cost.json
"""
from __future__ import annotations

import json
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

try:
    import psutil  # noqa: F401  (pipeline imports it only for its RSS monitor)
except ImportError:
    import types
    sys.modules["psutil"] = types.ModuleType("psutil")
from extension_C0_C8 import pipeline as base  # noqa: E402
from models.lsttn import LSTTN  # noqa: E402
from utils.cuda_softmax_compat import install  # noqa: E402
from scripts.extension.lsttn_plus.common import CACHE, DEVICE, LOCAL, RUN, save_json  # noqa: E402
from scripts.extension.lsttn_plus.train_lsttn_plus import build_model, load_cfg, to_flow  # noqa: E402

install()
WARMUP, REPS = 3, 10


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def timed(fn, warmup=WARMUP, reps=REPS):
    for _ in range(warmup):
        fn()
    sync()
    out = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        sync()
        out.append((time.perf_counter() - t) * 1000)
    return float(np.mean(out)), float(np.std(out))


def original_train_step(ctx, batch):
    cfg = runpy.run_path(str(ROOT / "configs" / "PEMS08" / "forecasting.py"))["CFG"]
    cfg.MODEL.PARAM.LSTTN["pretrained_path"] = str(ctx.pre)
    model = LSTTN(cfg, **cfg.MODEL.PARAM).to(DEVICE)
    model.train()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.005, weight_decay=1e-5)
    y, short, long = ctx.batch("train", list(range(5000, 5000 + batch)))
    y, short, long = y.to(DEVICE), short.to(DEVICE), long.to(DEVICE)

    def step():
        out = model(short, long).transpose(1, 2)
        loss = torch.abs(to_flow(out) - to_flow(y[..., 0])).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    def infer():
        with torch.no_grad():
            model.eval()
            model(short, long)
            model.train()

    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    step_ms = timed(step)
    peak = torch.cuda.max_memory_allocated() / 2**30 if DEVICE == "cuda" else 0
    infer_ms = timed(infer)
    del model, opt
    torch.cuda.empty_cache()
    return {"batch": batch, "train_step_ms": step_ms[0], "train_step_ms_std": step_ms[1],
            "train_ms_per_window": step_ms[0] / batch, "eval_forward_ms": infer_ms[0],
            "eval_ms_per_window": infer_ms[0] / batch, "peak_train_GiB": peak}


def plus_inference(ctx, variant="plus"):
    """End-to-end LSTTN+ latency at batch 1 (Transformer + frozen conv + new head)."""
    cfg = load_cfg()
    head = build_model(cfg, variant).eval()
    backbone = ctx.backbone()
    _, short, long = ctx.batch("test", [100])
    short, long = short.to(DEVICE), long.to(DEVICE)

    def full():
        with torch.no_grad():
            rep = backbone.transformer(long[..., [0]].permute(0, 2, 3, 1))
            b, n, c, w = rep.shape
            lt = backbone.long_term_trend_extractor(rep.reshape(-1, c, w).transpose(1, 2))[:, :, -1].reshape(b, n, -1)
            head(short, lt, rep[:, :, -169], rep[:, :, -25])

    with torch.no_grad():
        rep = backbone.transformer(long[..., [0]].permute(0, 2, 3, 1))
        b, n, c, w = rep.shape
        lt = backbone.long_term_trend_extractor(rep.reshape(-1, c, w).transpose(1, 2))[:, :, -1].reshape(b, n, -1)
        wk, dy = rep[:, :, -169].clone(), rep[:, :, -25].clone()

    def head_only():
        with torch.no_grad():
            head(short, lt, wk, dy)

    def original():
        with torch.no_grad():
            backbone(short, long)

    return {"lsttn_original_batch1_ms": timed(original)[0], "lsttn_plus_full_batch1_ms": timed(full)[0],
            "lsttn_plus_head_only_batch1_ms": timed(head_only)[0]}


def main():
    ctx = base.Context()
    result = {"device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU",
              "warmup": WARMUP, "reps": REPS, "original_train_step": []}
    for batch in (2, 4):
        try:
            result["original_train_step"].append(original_train_step(ctx, batch))
            print(result["original_train_step"][-1], flush=True)
        except RuntimeError as exc:  # OOM on 6 GB
            result["original_train_step"].append({"batch": batch, "error": str(exc)[:200]})
            torch.cuda.empty_cache()
    result["inference"] = plus_inference(ctx)
    print(result["inference"], flush=True)

    best = min((r for r in result["original_train_step"] if "train_ms_per_window" in r),
               key=lambda r: r["train_ms_per_window"])
    n_train, n_val = 10700, 3567
    orig_epoch = (best["train_ms_per_window"] * n_train + best["eval_ms_per_window"] * n_val) / 1000
    cache_s = sum(json.loads((CACHE / s / "manifest.json").read_text())["extraction_seconds"]
                  for s in ("train", "valid", "test"))
    runs = sorted((LOCAL / "runs").glob("plus_s*/result.json"))
    plus_epoch = float(np.mean([json.loads(p.read_text())["seconds_per_epoch"] for p in runs])) if runs else None
    result["estimate_rtx3050"] = {
        "original_seconds_per_epoch_extrapolated": orig_epoch,
        "original_100_epochs_hours": orig_epoch * 100 / 3600,
        "plus_cache_one_time_seconds": cache_s,
        "plus_seconds_per_epoch_measured": plus_epoch,
        "plus_100_epochs_plus_cache_hours": (cache_s + 100 * plus_epoch) / 3600 if plus_epoch else None,
        "note": "Original per-epoch time extrapolated from timed steps (data loading excluded); "
                "A6000 log of the real run: 468.5 s train + 127.3 s val per epoch.",
    }
    save_json(RUN / "cost.json", result)
    print(json.dumps(result["estimate_rtx3050"], indent=1))


if __name__ == "__main__":
    main()
