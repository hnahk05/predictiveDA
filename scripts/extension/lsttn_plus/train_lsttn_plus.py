"""Stage 2 of LSTTN+ (PEMS08): retrain the forecasting stage on cached long features.

Variants (2x2 factorial, same training recipe as the author config):
  base : author LSTTN head, author graph contraction 'bnh,nm->bnh'           (control)
  fix  : seasonal DynamicGraphConv uses the corrected contraction 'bnh,nm->bmh'
  ste  : author contraction + spatio-temporal identity embeddings (node / time-of-day / day-of-week)
  plus : corrected contraction + embeddings (proposed LSTTN+)

Frozen and cached (stage 1): pretrained Transformer + epoch-68 long-trend dilated conv.
Retrained from scratch: Graph WaveNet short branch, both seasonal graph convs, the
trend/seasonality MLP, the output MLP and (if enabled) the embeddings.

Recipe copied from configs/PEMS08/forecasting.py: Adam lr 0.005, wd 1e-5, eps 1e-8,
MultiStepLR [1,18,36,54,72] x0.5 per epoch, batch 32, 100 epochs, unmasked MAE loss on
original Flow, checkpoint = lowest validation masked-MAE (labels != 0), no grad clipping,
no curriculum (WARMUP_EPOCHS=100 = NUM_EPOCHS). Test is evaluated once, after training,
on the selected epoch only.

Usage:
  python scripts/extension/lsttn_plus/train_lsttn_plus.py --variant plus --seed 0
"""
from __future__ import annotations

import argparse
import json
import pickle
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import nn

from models.graph_wavenet import GraphWaveNet
from models.lsttn import DynamicGraphConv
from scripts.extension.lsttn_plus.common import CACHE, DEVICE, LOCAL, ROOT as _R, horizon_metrics, save_json, sha

assert _R == ROOT
VARIANTS = {
    "base": dict(graph_mode="author", embeddings=False),
    "fix": dict(graph_mode="corrected", embeddings=False),
    "ste": dict(graph_mode="author", embeddings=True),
    "plus": dict(graph_mode="corrected", embeddings=True),
}
FLOW_MIN, FLOW_MAX = 0.0, 1077.0
STEPS_PER_DAY = 288


def load_cfg():
    import os
    previous = Path.cwd()
    os.chdir(ROOT)
    try:
        cfg = runpy.run_path(str(ROOT / "configs" / "PEMS08" / "forecasting.py"))["CFG"]
    finally:
        os.chdir(previous)
    return cfg


class LSTTNPlus(nn.Module):
    """LSTTN forecasting stage operating on cached frozen long-history features."""

    def __init__(self, cfg, graph_mode="author", embeddings=False, emb_dim=32):
        super().__init__()
        largs = cfg.MODEL.PARAM.LSTTN
        gargs = dict(cfg.MODEL.PARAM.STGNN.GWNET)
        self.supports = largs["supports"]
        self.num_nodes = largs["num_nodes"]
        hidden = largs["mlp_hidden_dim"]  # 128
        lt_dim, s_dim = largs["long_trend_hidden_dim"], largs["seasonality_hidden_dim"]  # 32, 32
        width = 96
        self.short_term_trend_extractor = GraphWaveNet(**gargs)
        self.weekly_seasonality_extractor = DynamicGraphConv(self.num_nodes, width, s_dim, largs["dropout"], graph_mode=graph_mode)
        self.daily_seasonality_extractor = DynamicGraphConv(self.num_nodes, width, s_dim, largs["dropout"], graph_mode=graph_mode)
        self.trend_seasonality_mlp = nn.Sequential(nn.Linear(lt_dim + 2 * s_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.embeddings = embeddings
        extra = 0
        if embeddings:
            # STID-style identity embeddings: which sensor, which 5-min slot, which weekday.
            self.node_emb = nn.Parameter(torch.empty(self.num_nodes, emb_dim))
            self.tod_emb = nn.Parameter(torch.empty(STEPS_PER_DAY, emb_dim))
            self.dow_emb = nn.Parameter(torch.empty(7, emb_dim))
            for p in (self.node_emb, self.tod_emb, self.dow_emb):
                nn.init.xavier_uniform_(p)
            extra = 3 * emb_dim
        self.mlp = nn.Sequential(nn.Linear(hidden + gargs["out_dim"] + extra, hidden), nn.ReLU(), nn.Linear(hidden, 12))

    def identity_features(self, short_x):
        b = short_x.shape[0]
        last = short_x[:, -1, 0, :]  # time channels are identical across nodes
        tod = torch.clamp((last[:, 1] * STEPS_PER_DAY).round().long(), 0, STEPS_PER_DAY - 1)
        dow = torch.clamp(last[:, 2].round().long(), 0, 6)
        node = self.node_emb[None].expand(b, -1, -1)
        tod_e = self.tod_emb[tod][:, None].expand(-1, self.num_nodes, -1)
        dow_e = self.dow_emb[dow][:, None].expand(-1, self.num_nodes, -1)
        return torch.cat((node, tod_e, dow_e), dim=-1)

    def forward(self, short_x, lt, week_tok, day_tok, return_parts=False):
        week = self.weekly_seasonality_extractor(week_tok, self.supports)
        day = self.daily_seasonality_extractor(day_tok, self.supports)
        trend = self.trend_seasonality_mlp(torch.cat((lt, week, day), dim=-1))
        short = self.short_term_trend_extractor(short_x.transpose(1, 3)).squeeze(-1).transpose(1, 2)
        parts = [short, trend]
        if self.embeddings:
            parts.append(self.identity_features(short_x))
        out = self.mlp(torch.cat(parts, dim=-1))  # (B, N, 12), MinMax-normalised flow
        return (out, parts) if return_parts else out


class SplitData:
    """All tensors live on the GPU: raw series (17856x170x3) + cached long features."""

    def __init__(self, split, series):
        folder = CACHE / split
        meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.index = torch.as_tensor(np.load(folder / "index.npy"), device=DEVICE)
        # Copy to the device in chunks from a memory map: keeps host RAM low (WSL has 5 GB).
        self.lt, self.week, self.day = (self._load(folder / f) for f in ("lt.npy", "week.npy", "day.npy"))
        self.series = series
        self.n = len(self.index)
        self.offsets = torch.arange(12, device=DEVICE)

    @staticmethod
    def _load(path, chunk=1024):
        arr = np.load(path, mmap_mode="r")
        out = torch.empty(arr.shape, dtype=torch.float32, device=DEVICE)
        for s in range(0, len(arr), chunk):
            out[s:s + chunk] = torch.from_numpy(np.ascontiguousarray(arr[s:s + chunk]))
        del arr
        return out

    def batch(self, ids):
        idx = self.index[ids]
        short = self.series[idx[:, 0:1] + self.offsets]  # (B,12,170,3)
        y = self.series[idx[:, 1:2] + self.offsets][..., 0]  # (B,12,170) normalised
        return short, self.lt[ids], self.week[ids], self.day[ids], y


def build_model(cfg, variant):
    model = LSTTNPlus(cfg, **VARIANTS[variant]).to(DEVICE)
    # Supports are plain tensor lists (not buffers); move once instead of every call.
    gpu_supports = [s.float().to(DEVICE) for s in model.supports]
    model.supports = gpu_supports
    model.short_term_trend_extractor.supports = list(gpu_supports)
    return model


def warm_start(model):
    """Copy downstream weights of the epoch-68 LSTTN checkpoint (Transformer/long conv stay cached)."""
    meta = json.loads((ROOT / "results/extension/inference_cost.json").read_text())
    ck = torch.load(ROOT / meta["checkpoint"]["path"], map_location="cpu")["model_state_dict"]
    own = model.state_dict()
    for k, v in ck.items():
        if k.startswith(("transformer", "long_term_trend_extractor")):
            continue
        if k == "mlp.0.weight" and own[k].shape != v.shape:  # extra embedding columns start at zero
            w = torch.zeros_like(own[k])
            w[:, :v.shape[1]] = v
            own[k] = w
        else:
            assert own[k].shape == v.shape, k
            own[k] = v
    model.load_state_dict(own)


def to_flow(x):
    return (x + 1.0) / 2.0 * (FLOW_MAX - FLOW_MIN) + FLOW_MIN


def predict(model, data, batch_size=64):
    model.eval()
    preds, ys = [], []
    with torch.no_grad():
        for start in range(0, data.n, batch_size):
            ids = torch.arange(start, min(start + batch_size, data.n), device=DEVICE)
            short, lt, week, day, y = data.batch(ids)
            out = model(short, lt, week, day).transpose(1, 2)
            preds.append(to_flow(out).cpu())
            ys.append(to_flow(y).cpu())
    return torch.cat(preds).numpy(), torch.cat(ys).numpy()


def masked_mae_nonzero(pred, target):
    mask = target != 0
    return float(np.abs(pred - target)[mask].mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--max-iters", type=int, default=0, help="debug: stop each epoch early")
    parser.add_argument("--feat-dropout", type=float, default=0.0,
                        help="dropout on cached long features during training (stands in for the Transformer's own "
                             "dropout, which is active in the original training loop but absent from an eval-mode cache)")
    parser.add_argument("--tag", default="", help="suffix for the run folder")
    parser.add_argument("--init", choices=["scratch", "epoch68"], default="scratch",
                        help="epoch68: warm-start every shared module from the reproduced LSTTN checkpoint; new "
                             "embedding inputs start with zero weight so the initial model equals LSTTN exactly")
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--milestones", type=int, nargs="*", default=[1, 18, 36, 54, 72])
    parser.add_argument("--amp", action="store_true", help="mixed precision (fp16 autocast) for speed on 6 GB GPU")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    out_dir = LOCAL / "runs" / f"{args.variant}{args.tag}_s{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    result_file = out_dir / "result.json"
    if result_file.exists() and not args.max_iters:
        print("DONE ALREADY", result_file)
        return

    cfg = load_cfg()
    series = torch.as_tensor(pickle.load(open(ROOT / "datasets/PEMS08/data.pkl", "rb")), dtype=torch.float32, device=DEVICE)
    tr, va = SplitData("train", series), SplitData("valid", series)
    model = build_model(cfg, args.variant)
    if args.init == "epoch68":
        warm_start(model)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    try:  # same maths as torch.optim.Adam, fewer kernel launches
        from torch.optim._multi_tensor import Adam as FastAdam
    except ImportError:
        FastAdam = torch.optim.Adam
    opt = FastAdam(model.parameters(), lr=args.lr, weight_decay=1e-5, eps=1e-8)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=args.milestones, gamma=0.5)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)

    history, best, best_epoch = [], float("inf"), -1
    if args.init == "epoch68":  # epoch 0 = the reproduced model itself; selection can keep it
        vp, vy = predict(model, va)
        best, best_epoch = masked_mae_nonzero(vp, vy), 0
        torch.save(model.state_dict(), out_dir / "best.pt")
        print(f"init epoch68 val={best:.3f}", flush=True)
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t_all = time.perf_counter()
    train_seconds = val_seconds = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        order = torch.randperm(tr.n, generator=gen).to(DEVICE)
        total, count = 0.0, 0
        for it, start in enumerate(range(0, tr.n, args.batch)):
            if args.max_iters and it >= args.max_iters:
                break
            ids = order[start:start + args.batch]
            short, lt, week, day, y = tr.batch(ids)
            if args.feat_dropout > 0:
                lt, week, day = (torch.nn.functional.dropout(t, args.feat_dropout, True) for t in (lt, week, day))
            with torch.cuda.amp.autocast(enabled=args.amp):
                out = model(short, lt, week, day).transpose(1, 2)
            loss = torch.abs(to_flow(out.float()) - to_flow(y)).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += float(loss.detach()) * len(ids)
            count += len(ids)
        sched.step()
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        vp, vy = predict(model, va)
        val = masked_mae_nonzero(vp, vy)
        t2 = time.perf_counter()
        train_seconds += t1 - t0
        val_seconds += t2 - t1
        history.append({"epoch": epoch, "train_MAE": total / max(count, 1), "val_MAE": val,
                        "train_s": t1 - t0, "val_s": t2 - t1, "lr": opt.param_groups[0]["lr"]})
        flag = ""
        if val < best:
            best, best_epoch = val, epoch
            torch.save(model.state_dict(), out_dir / "best.pt")
            flag = " *"
        print(f"{args.variant} s{args.seed} ep{epoch:3d} train={total / max(count, 1):.3f} val={val:.3f} "
              f"({t1 - t0:.1f}s+{t2 - t1:.1f}s){flag}", flush=True)
        save_json(out_dir / "history.json", history)
    wall = time.perf_counter() - t_all
    peak = torch.cuda.max_memory_allocated() / 2**30 if DEVICE == "cuda" else 0.0

    if args.max_iters:
        print("debug run finished", wall)
        return
    # Test once with the validation-selected checkpoint.
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=DEVICE))
    te = SplitData("test", series)
    tp, ty = predict(model, te)
    np.save(out_dir / "test_pred.npy", tp.astype(np.float32))
    result = {
        "variant": args.variant, **VARIANTS[args.variant], "seed": args.seed, "epochs": args.epochs, "amp": args.amp, "init": args.init, "lr": args.lr, "milestones": args.milestones, "feat_dropout": args.feat_dropout, "tag": args.tag,
        "best_epoch": best_epoch, "best_val_masked_MAE": best, "trainable_parameters": n_params,
        "train_seconds": train_seconds, "val_seconds": val_seconds, "wall_seconds": wall,
        "seconds_per_epoch": wall / args.epochs, "peak_cuda_allocated_GiB": peak,
        "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU",
        "test": horizon_metrics(tp, ty), "checkpoint_sha256": sha(out_dir / "best.pt"),
        "cache_train_sha256_lt": tr.meta["files"]["lt.npy"],
    }
    save_json(result_file, result)
    print(json.dumps(result["test"], indent=1))


if __name__ == "__main__":
    main()
