"""Train and evaluate a frozen-branch Gated Time-Aware Fusion on PEMS08.

The author LSTTN checkpoint and both branch encoders stay frozen. Only the
proposed gate and forecasting head are trained from cached branch embeddings.
This is an isolated fusion experiment, not end-to-end LSTTN retraining.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import torch
from torch import nn

from extension_C0_C8 import pipeline as base


RUN = ROOT / "results" / "extension" / "gated_fusion_v1"
LOCAL = ROOT / ".local_checks" / "gated_fusion_v1"
DEVICE = base.DEVICE
SEEDS = (0, 1, 2)
MAX_EPOCHS = 50
PATIENCE = 6
BATCH = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
BLOCK_BOOTSTRAP_REPS = 2000
BLOCK_LEN = 12
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def jsonable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


class GatedFusion(nn.Module):
    """Shared per-node gate over frozen short/long branch representations."""

    def __init__(self, dim=128, time_dim=4):
        super().__init__()
        self.gate = nn.Linear(dim * 2 + time_dim, dim)
        self.forecast = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 12))

    def forward(self, short, long, time_features):
        time_features = time_features[:, None, :].expand(-1, short.shape[1], -1)
        gate = torch.sigmoid(self.gate(torch.cat((short, long, time_features), dim=-1)))
        fused = gate * short + (1.0 - gate) * long
        return self.forecast(fused), gate


def time_encoding(origin):
    """Encode relative daily and weekly phase; do not claim verified wall time."""
    origin = np.asarray(origin, dtype=np.int64)
    day = 2 * np.pi * (origin % 288) / 288.0
    week = 2 * np.pi * ((origin // 288) % 7) / 7.0
    return np.stack((np.sin(day), np.cos(day), np.sin(week), np.cos(week)), axis=-1).astype(np.float32)


def cache_path(split):
    return LOCAL / "cache_v2" / split


def extract_split(ctx, split, batch_size=2):
    """Cache branch tensors and the paired author prediction; resumable by split."""
    folder = cache_path(split)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    n = len(ctx.ds[split])
    if manifest.exists():
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        for name, digest in meta["files"].items():
            assert sha(folder / name) == digest, f"Cache hash mismatch: {split}/{name}"
        assert meta["windows"] == n and meta["checkpoint_sha256"] == sha(ctx.ck)
        print("CACHE REUSED", split, n, flush=True)
        return

    def writable_memmap(name, dtype, shape):
        path = folder / name
        mode = "r+" if path.exists() else "w+"
        if mode == "r+":
            existing = np.load(path, mmap_mode="r")
            assert existing.shape == shape and existing.dtype == dtype, f"Partial cache shape/dtype mismatch: {path}"
            del existing
        return np.lib.format.open_memmap(path, mode=mode, dtype=dtype, shape=shape)

    files = {
        "short.npy": writable_memmap("short.npy", np.dtype(np.float16), (n, 170, 128)),
        "long.npy": writable_memmap("long.npy", np.dtype(np.float16), (n, 170, 128)),
        "target.npy": writable_memmap("target.npy", np.dtype(np.float32), (n, 12, 170)),
        "baseline.npy": writable_memmap("baseline.npy", np.dtype(np.float32), (n, 12, 170)),
        "origin.npy": writable_memmap("origin.npy", np.dtype(np.int64), (n,)),
    }
    model = ctx.backbone()
    captured = []

    def hook(_module, inputs):
        captured.append(inputs[0].detach())

    handle = model.mlp[0].register_forward_pre_hook(hook)
    started = time.perf_counter()
    try:
        for start in range(0, n, batch_size):
            ids = list(range(start, min(start + batch_size, n)))
            y, short, long = ctx.batch(split, ids)
            index = np.asarray(ctx.ds[split].index, dtype=np.int64)[ids]
            with torch.no_grad():
                pred = model(short.to(DEVICE), long.to(DEVICE)).transpose(1, 2).cpu()
            assert len(captured) == 1
            joined = captured.pop().cpu().numpy()
            assert joined.shape == (len(ids), 170, 256)
            baseline_raw = base.max_min_scale(pred, **ctx.stats).numpy()
            target_raw = base.max_min_scale(y[..., 0], **ctx.stats).numpy()
            end = start + len(ids)
            files["short.npy"][start:end] = joined[..., :128].astype(np.float16)
            files["long.npy"][start:end] = joined[..., 128:].astype(np.float16)
            files["target.npy"][start:end] = target_raw
            files["baseline.npy"][start:end] = baseline_raw
            files["origin.npy"][start:end] = index[:, 1]
            if end % 640 == 0 or end == n:
                for arr in files.values():
                    arr.flush()
                print("CACHE", split, end, "/", n, flush=True)
    finally:
        handle.remove()
    elapsed = time.perf_counter() - started
    del files
    names = ("short.npy", "long.npy", "target.npy", "baseline.npy", "origin.npy")
    save_json(manifest, {
        "status": "PASS", "split": split, "windows": n, "batch_size": batch_size,
        "checkpoint_sha256": sha(ctx.ck), "pretrained_sha256": sha(ctx.pre),
        "extraction_seconds": elapsed, "files": {name: sha(folder / name) for name in names},
        "branch_layout": "separate float16 short/long arrays, each width=128; cast to float32 for training",
        "target_and_baseline_units": "original Flow",
    })
    print("CACHE DONE", split, f"{elapsed:.1f}s", flush=True)


def load_split(split):
    folder = cache_path(split)
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in meta["files"].items():
        assert sha(folder / name) == digest
    return {
        "short": np.load(folder / "short.npy", mmap_mode="r"),
        "long": np.load(folder / "long.npy", mmap_mode="r"),
        "target": np.load(folder / "target.npy", mmap_mode="r"),
        "baseline": np.load(folder / "baseline.npy", mmap_mode="r"),
        "origin": np.load(folder / "origin.npy", mmap_mode="r"),
        "meta": meta,
    }


def val_mask(ctx, origin):
    target_times = np.asarray(origin)[:, None] + np.arange(12)[None, :]
    lower = int(ctx.ds["train"].index[-1][2]) - 1
    upper = int(ctx.ds["test"].index[0][1])
    return (target_times > lower) & (target_times < upper)


def metric(pred, target, mask=None):
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if mask is None:
        mask = np.ones(target.shape, dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
        if mask.ndim == target.ndim - 1:
            mask = mask[..., None]
        mask = np.broadcast_to(mask, target.shape)
    error = pred - target
    rm = mask & (target != 0)
    mp = mask & (target >= 0.01)
    return {
        "MAE": float(np.abs(error[mask]).mean()),
        "RMSE": float(np.sqrt(np.square(error[rm]).mean())),
        "MAPE_percent": float(100.0 * np.mean(np.abs(error[mp]) / target[mp])),
    }


def horizon_metrics(pred, target):
    return {str(h): metric(pred[:, h - 1], target[:, h - 1]) for h in (3, 6, 12)}


def predict_model(model, data, indices, min_flow, flow_span, batch_size=64, return_gate=False):
    model.eval()
    preds, gates = [], []
    with torch.no_grad():
        for pos in range(0, len(indices), batch_size):
            ids = indices[pos:pos + batch_size]
            short = torch.as_tensor(np.asarray(data["short"][ids]), device=DEVICE, dtype=torch.float32)
            long = torch.as_tensor(np.asarray(data["long"][ids]), device=DEVICE, dtype=torch.float32)
            time_features = torch.as_tensor(time_encoding(data["origin"][ids]), device=DEVICE)
            out, gate = model(short, long, time_features)
            raw = ((out.transpose(1, 2) + 1.0) / 2.0) * flow_span + min_flow
            preds.append(raw.cpu().numpy())
            if return_gate:
                gates.append(gate.float().mean(dim=(1, 2)).cpu().numpy())
    pred = np.concatenate(preds)
    return (pred, np.concatenate(gates)) if return_gate else pred


def train_seed(seed, tr, va, validation_mask, min_flow, flow_span):
    dest = LOCAL / "seeds" / f"seed{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    result_file = dest / "result.json"
    if result_file.exists():
        result = json.loads(result_file.read_text(encoding="utf-8"))
        ck = dest / "best.pt"
        assert sha(ck) == result["checkpoint_sha256"]
        return result

    progress_file = dest / "progress.json"
    best_checkpoint = dest / "best.pt"
    if progress_file.exists() and best_checkpoint.exists():
        progress = json.loads(progress_file.read_text(encoding="utf-8"))
        if progress["stale"] >= PATIENCE or len(progress["history"]) >= MAX_EPOCHS:
            model = GatedFusion().to(DEVICE)
            model.load_state_dict(torch.load(str(best_checkpoint), map_location=DEVICE), strict=True)
            val_pred = predict_model(model, va, np.arange(len(va["target"])), min_flow, flow_span)
            result = {
                "seed": seed, "best_epoch": progress["best_epoch"],
                "best_validation_interior": metric(val_pred, va["target"], validation_mask),
                "validation_full_horizons": horizon_metrics(val_pred, va["target"]),
                "history": progress["history"], "training_seconds": None,
                "parameters": sum(p.numel() for p in model.parameters()),
                "checkpoint_sha256": sha(best_checkpoint),
                "frozen_branch_checkpoint_sha256": tr["meta"]["checkpoint_sha256"],
                "recovered_after_validation_metric_reporting_fix": True,
            }
            save_json(result_file, result)
            return result

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GatedFusion().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    rng = np.random.RandomState(seed)
    best_val, best_state, best_epoch, stale = float("inf"), None, -1, 0
    history = []
    started = time.perf_counter()

    for epoch in range(MAX_EPOCHS):
        model.train()
        order = rng.permutation(len(tr["target"]))
        loss_total = 0.0
        for pos in range(0, len(order), BATCH):
            ids = order[pos:pos + BATCH]
            short = torch.as_tensor(np.asarray(tr["short"][ids]), device=DEVICE, dtype=torch.float32)
            long = torch.as_tensor(np.asarray(tr["long"][ids]), device=DEVICE, dtype=torch.float32)
            time_features = torch.as_tensor(time_encoding(tr["origin"][ids]), device=DEVICE)
            target = torch.as_tensor(np.asarray(tr["target"][ids]), device=DEVICE)
            out, _ = model(short, long, time_features)
            raw = ((out.transpose(1, 2) + 1.0) / 2.0) * flow_span + min_flow
            loss = torch.abs(raw - target).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step()
            loss_total += float(loss.detach()) * len(ids)

        val_pred = predict_model(model, va, np.arange(len(va["target"])), min_flow, flow_span)
        selected = metric(val_pred, va["target"], validation_mask)
        row = {"epoch": epoch, "train_MAE": loss_total / len(order), "validation_interior": selected}
        history.append(row)
        print("TRAIN", seed, epoch + 1, f"val_MAE={selected['MAE']:.6f}", flush=True)
        if selected["MAE"] < best_val:
            best_val, best_epoch, stale = selected["MAE"], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            temp_ck = dest / "best.partial.pt"
            torch.save(best_state, str(temp_ck))
            temp_ck.replace(dest / "best.pt")
        else:
            stale += 1
        save_json(dest / "progress.json", {"seed": seed, "history": history, "best_val_MAE": best_val,
                                           "best_epoch": best_epoch, "stale": stale})
        if stale >= PATIENCE:
            break

    model.load_state_dict(best_state)
    val_pred = predict_model(model, va, np.arange(len(va["target"])), min_flow, flow_span)
    checkpoint = dest / "best.pt"
    result = {
        "seed": seed, "best_epoch": best_epoch, "best_validation_interior": metric(val_pred, va["target"], validation_mask),
        "validation_full_horizons": horizon_metrics(val_pred, va["target"]), "history": history,
        "training_seconds": time.perf_counter() - started, "parameters": sum(p.numel() for p in model.parameters()),
        "checkpoint_sha256": sha(checkpoint), "frozen_branch_checkpoint_sha256": tr["meta"]["checkpoint_sha256"],
    }
    save_json(result_file, result)
    return result


def paired_block_ci(baseline, variant, horizon, reps=BLOCK_BOOTSTRAP_REPS):
    """Block bootstrap of paired per-window MAE differences; positive means better."""
    a = np.abs(baseline[:, horizon - 1] - target_for_ci[:, horizon - 1]).mean(axis=1)
    b = np.abs(variant[:, horizon - 1] - target_for_ci[:, horizon - 1]).mean(axis=1)
    delta = a - b
    n = len(delta)
    starts = np.arange(0, n, BLOCK_LEN)
    blocks = [delta[s:min(s + BLOCK_LEN, n)] for s in starts]
    rng = np.random.RandomState(20261203 + horizon)
    samples = np.empty(reps, dtype=np.float64)
    for i in range(reps):
        chosen = rng.randint(0, len(blocks), size=len(blocks))
        sample = np.concatenate([blocks[j] for j in chosen])[:n]
        samples[i] = sample.mean()
    return {"mean_MAE_reduction": float(delta.mean()), "ci95_low": float(np.quantile(samples, .025)),
            "ci95_high": float(np.quantile(samples, .975)), "block_length_windows": BLOCK_LEN,
            "repetitions": reps}


def write_csv(path, rows):
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=2, help="Frozen LSTTN branch extraction batch size")
    parser.add_argument("--skip-test", action="store_true", help="Train and lock only; do not extract/evaluate test")
    args = parser.parse_args()

    RUN.mkdir(parents=True, exist_ok=True)
    LOCAL.mkdir(parents=True, exist_ok=True)
    ctx = base.Context()
    model = ctx.backbone()
    assert model.training is False
    assert all(not p.requires_grad for p in model.parameters()), "Baseline feature extractor must stay frozen"
    min_flow = float(ctx.stats["min"][0, 0, 0])
    flow_span = float(ctx.stats["max"][0, 0, 0] - ctx.stats["min"][0, 0, 0])
    assert flow_span > 0
    torch.cuda.synchronize() if DEVICE == "cuda" else None

    for split in ("train", "valid"):
        extract_split(ctx, split, args.batch_size)
    tr, va = load_split("train"), load_split("valid")
    validation_mask = val_mask(ctx, va["origin"])
    assert validation_mask.any()

    protocol_path = RUN / "protocol.json"
    protocol = {
        "status": "LOCKED_BEFORE_TEST", "method": "Gated Time-Aware Fusion",
        "scope": "Frozen checkpoint and branch representations; train new gate and forecast head only; not end-to-end retraining",
        "features": "H_short 128 + H_long 128 + relative daily/weekly phase sin/cos (4)",
        "gate": "sigmoid(Linear(260,128)); shared over sensors; channel-wise gate",
        "fusion": "G*H_short + (1-G)*H_long",
        "forecast_head": "Linear(128,128)-ReLU-Linear(128,12)",
        "seeds": list(SEEDS), "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "batch_size": BATCH,
        "optimizer": "Adam", "lr": LR, "weight_decay": WEIGHT_DECAY, "loss": "unmasked MAE in original Flow units",
        "checkpoint_selection": "minimum validation interior MAE over all 12 horizons, per seed",
        "validation_mask": "exclude labels outside train-end and test-origin interior, following extension_C0_C8 valid_mask",
        "test_selection": "none; deployment seed 0 declared before test evaluation",
        "bootstrap": {"unit": "contiguous window blocks", "block_length_windows": BLOCK_LEN, "repetitions": BLOCK_BOOTSTRAP_REPS},
        "caveat": "The frozen author checkpoint was selected by its original validation protocol; this experiment isolates fusion with fixed representations.",
        "checkpoint_sha256": sha(ctx.ck), "pretrained_sha256": sha(ctx.pre),
        "script_sha256": sha(Path(__file__)), "data_fingerprint": ctx.fingerprint,
        "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU",
    }
    if protocol_path.exists():
        old = json.loads(protocol_path.read_text(encoding="utf-8"))
        old_without_script = {k: v for k, v in old.items() if k not in ("script_sha256", "pretest_code_correction")}
        protocol_without_script = {k: v for k, v in protocol.items() if k not in ("script_sha256", "pretest_code_correction")}
        assert old_without_script == protocol_without_script, "Existing experiment protocol differs; use a new version."
        if old.get("script_sha256") != protocol["script_sha256"]:
            protocol["pretest_code_correction"] = {
                "previous_script_sha256": old.get("script_sha256"),
                "current_script_sha256": protocol["script_sha256"],
                "reason": "Fixed metric mask broadcasting during validation result finalization before opening test; training/selection protocol unchanged.",
                "test_was_opened_before_correction": False,
            }
            save_json(protocol_path, protocol)
    else:
        save_json(protocol_path, protocol)

    seeds = [train_seed(seed, tr, va, validation_mask, min_flow, flow_span) for seed in SEEDS]
    locked = RUN / "selection_locked.json"
    lock_record = {"status": "LOCKED_BEFORE_TEST", "deployment_seed": 0,
                   "seed_rule": "predeclared seed 0; no test-based selection", "seed_best_epochs":
                   {str(r["seed"]): r["best_epoch"] for r in seeds}}
    if locked.exists():
        assert json.loads(locked.read_text(encoding="utf-8")) == lock_record
    else:
        save_json(locked, lock_record)
    save_json(RUN / "validation_summary.json", {"status": "PASS", "seeds": seeds,
        "mean_validation_interior_MAE": float(np.mean([r["best_validation_interior"]["MAE"] for r in seeds])),
        "std_validation_interior_MAE": float(np.std([r["best_validation_interior"]["MAE"] for r in seeds], ddof=1)),
        "author_baseline_validation_interior": metric(va["baseline"], va["target"], validation_mask)})

    if args.skip_test:
        print("Training/validation complete; test intentionally not run.", flush=True)
        return

    assert locked.exists() and json.loads(locked.read_text(encoding="utf-8"))["status"] == "LOCKED_BEFORE_TEST"
    extract_split(ctx, "test", args.batch_size)
    te = load_split("test")
    global target_for_ci
    target_for_ci = np.asarray(te["target"])
    baseline = np.asarray(te["baseline"])
    rows, all_preds = [], {}
    for result in seeds:
        seed = result["seed"]
        model = GatedFusion().to(DEVICE)
        model.load_state_dict(torch.load(str(LOCAL / "seeds" / f"seed{seed}" / "best.pt"), map_location=DEVICE), strict=True)
        pred, gate_mean = predict_model(model, te, np.arange(len(te["target"])), min_flow, flow_span, return_gate=True)
        all_preds[seed] = pred
        for h in (3, 6, 12):
            bmet = metric(baseline[:, h - 1], te["target"][:, h - 1])
            gmet = metric(pred[:, h - 1], te["target"][:, h - 1])
            rows.append({"seed": seed, "horizon_minutes": h * 5, "model": "author_frozen_baseline", **bmet,
                         "gate_mean": ""})
            rows.append({"seed": seed, "horizon_minutes": h * 5, "model": "gated_time_aware_fusion", **gmet,
                         "gate_mean": float(gate_mean.mean())})
    write_csv(RUN / "test_metrics_by_seed.csv", rows)

    comparison = []
    primary = all_preds[0]
    for h in (3, 6, 12):
        bmet = metric(baseline[:, h - 1], te["target"][:, h - 1])
        primary_metric = metric(primary[:, h - 1], te["target"][:, h - 1])
        comparison.append({"horizon_minutes": h * 5, "model": "author_frozen_baseline", **bmet})
        comparison.append({"horizon_minutes": h * 5, "model": "gated_time_aware_fusion_seed0", **primary_metric})
    write_csv(RUN / "test_primary_seed0.csv", comparison)

    ci = {str(h * 5): paired_block_ci(baseline, primary, h) for h in (3, 6, 12)}
    seed_metrics = {}
    for seed, pred in all_preds.items():
        seed_metrics[str(seed)] = horizon_metrics(pred, te["target"])
    summary = {
        "status": "PASS", "primary_seed": 0, "test_windows": len(te["target"]),
        "baseline_direct_checkpoint": horizon_metrics(baseline, te["target"]),
        "gated_by_seed": seed_metrics,
        "gated_seed_mean": {str(h): {m: float(np.mean([seed_metrics[str(s)][str(h)][m] for s in SEEDS]))
                                      for m in ("MAE", "RMSE", "MAPE_percent")} for h in (3, 6, 12)},
        "paired_block_bootstrap_seed0_MAE_reduction": ci,
        "mean_gate_by_seed": {str(s): float(np.mean([row["gate_mean"] for row in rows
                                                       if row["seed"] == s and row["model"] == "gated_time_aware_fusion"]))
                              for s in SEEDS},
        "limitations": ["Frozen branch embeddings; not end-to-end architecture retraining",
                        "Single frozen LSTTN checkpoint; seed variability covers gate/head only",
                        "Original checkpoint selection protocol inherited",
                        "Relative daily/weekly phase does not assert verified local calendar time",
                        "Block bootstrap windows do not capture all between-training-run uncertainty"],
    }
    save_json(RUN / "test_summary.json", summary)
    np.savez_compressed(RUN / "test_predictions_seed0.npz", baseline=baseline.astype(np.float32),
                        gated=primary.astype(np.float32), target=target_for_ci.astype(np.float32))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
