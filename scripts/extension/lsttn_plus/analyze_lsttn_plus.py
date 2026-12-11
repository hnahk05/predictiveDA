"""Aggregate LSTTN+ results, compare with LSTTN, and explain the new model (XAI).

Outputs (results/extension/lsttn_plus_v1/):
  test_metrics_by_run.csv      every variant x seed x horizon
  summary.json / summary.csv   mean +- std over seeds, deltas vs reproduced LSTTN
  bootstrap.json               paired block bootstrap, LSTTN+ seed 0 vs reproduced LSTTN
  hourly_mae.csv               MAE by target hour (60 min), reproduced LSTTN vs LSTTN+
  permutation_importance.csv   XAI: permutation feature importance of LSTTN+ (all test windows)
  figures/*.png
"""
from __future__ import annotations

import csv
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts.extension.lsttn_plus.common import DEVICE, LOCAL, RUN, horizon_metrics, metric, save_json
from scripts.extension.lsttn_plus.train_lsttn_plus import SplitData, VARIANTS, build_model, load_cfg, to_flow

FIG = RUN / "figures"
PAPER = {"3": {"MAE": 13.17, "RMSE": 20.78, "MAPE_percent": 8.63},
         "6": {"MAE": 13.71, "RMSE": 21.89, "MAPE_percent": 9.09},
         "12": {"MAE": 14.54, "RMSE": 23.47, "MAPE_percent": 9.77}}
# Run groups: folder prefix in .local_checks/lsttn_plus_v1/runs/<group>_s<seed>
GROUPS = {
    "base_ft": "Huấn luyện tiếp LSTTN (không thêm thành phần)",
    "fix_ft": "+ Sửa graph conv",
    "ste_ft": "+ Embedding không gian-thời gian",
    "plus_ft": "LSTTN+ (sửa graph conv + embedding)",
    "plus": "LSTTN+ huấn luyện từ đầu",
}
ORDER = list(GROUPS)
LABEL = GROUPS
ARCH = {"base_ft": "base", "fix_ft": "fix", "ste_ft": "ste", "plus_ft": "plus", "plus": "plus"}
MAIN = "plus_ft"


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)


def block_bootstrap(err_a, err_b, reps=2000, block=12, seed=20261210):
    """Paired MAE reduction a-b over windows; contiguous blocks of 12 windows."""
    delta = err_a - err_b
    n = len(delta)
    blocks = [delta[s:s + block] for s in range(0, n, block)]
    rng = np.random.RandomState(seed)
    samples = np.array([np.concatenate([blocks[j] for j in rng.randint(0, len(blocks), len(blocks))])[:n].mean()
                        for _ in range(reps)])
    return {"mean_MAE_reduction": float(delta.mean()), "ci95_low": float(np.quantile(samples, .025)),
            "ci95_high": float(np.quantile(samples, .975))}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    series_np = pickle.load(open(ROOT / "datasets/PEMS08/data.pkl", "rb")).astype(np.float32)
    series = torch.as_tensor(series_np, device=DEVICE)
    te = SplitData("test", series)
    index = te.index.cpu().numpy()
    target = to_flow(series_np[index[:, 1:2] + np.arange(12)][..., 0])  # (W,12,170)

    # Reproduced LSTTN (epoch-68 checkpoint) predictions, same test order.
    gcache = ROOT / ".local_checks/gated_fusion_v1/cache_v2/test"
    repro = np.load(gcache / "baseline.npy")
    assert np.allclose(np.load(gcache / "target.npy"), target, atol=1e-3), "test order mismatch"
    repro_m = horizon_metrics(repro, target)

    rows, preds, results = [], {}, {}
    for run in sorted((LOCAL / "runs").glob("*_s*/result.json")):
        r = json.loads(run.read_text(encoding="utf-8"))
        group, seed = run.parent.name.rsplit("_s", 1)
        if group not in GROUPS:
            continue
        seed = int(seed)
        results[(group, seed)] = r
        preds[(group, seed)] = np.load(run.parent / "test_pred.npy")
        for h in ("3", "6", "12", "avg"):
            rows.append({"group": group, "seed": seed, "horizon": h, **r["test"][h], "best_epoch": r["best_epoch"],
                         "best_val": r["best_val_masked_MAE"], "seconds_per_epoch": r["seconds_per_epoch"],
                         "train_wall_seconds": r["wall_seconds"]})
    write_csv(RUN / "test_metrics_by_run.csv", rows)

    # Ensembles, membership fixed before looking at test: equal weights.
    plus_ft = [preds[k] for k in sorted(preds) if k[0] == MAIN]
    ensembles = {
        "ens_A": ("LSTTN tái hiện + 3 LSTTN+ (fine-tune)", [repro] + plus_ft),
        "ens_B": ("ens_A + LSTTN+ huấn luyện từ đầu", [repro] + plus_ft + [preds[k] for k in sorted(preds) if k[0] == "plus"]),
    }
    summary = {"reproduced_LSTTN_epoch68": repro_m, "paper_LSTTN": PAPER, "groups": {}, "ensembles": {}}
    srows = []

    def add_row(name, label, m, extra=None):
        row = {"name": name, "label": label}
        for h in ("3", "6", "12", "avg"):
            for k in ("MAE", "RMSE", "MAPE_percent"):
                row[f"{k}_{h}"] = m[h][k] if not isinstance(m[h][k], dict) else m[h][k]["mean"]
        row.update(extra or {})
        srows.append(row)

    add_row("reproduced", "LSTTN tái hiện (epoch 68)", repro_m)
    for g in ORDER:
        seeds = sorted(s for (gg, s) in results if gg == g)
        if not seeds:
            continue
        entry = {"label": GROUPS[g], "seeds": seeds, "best_epochs": [results[(g, s)]["best_epoch"] for s in seeds],
                 "best_val": [results[(g, s)]["best_val_masked_MAE"] for s in seeds],
                 "trainable_parameters": results[(g, seeds[0])]["trainable_parameters"],
                 "seconds_per_epoch": float(np.mean([results[(g, s)]["seconds_per_epoch"] for s in seeds])),
                 "train_wall_seconds": float(np.mean([results[(g, s)]["wall_seconds"] for s in seeds]))}
        for h in ("3", "6", "12", "avg"):
            entry[h] = {}
            for k in ("MAE", "RMSE", "MAPE_percent"):
                vals = [results[(g, s)]["test"][h][k] for s in seeds]
                entry[h][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
            entry[h]["dMAE_vs_reproduced_percent"] = 100 * (entry[h]["MAE"]["mean"] / repro_m[h]["MAE"] - 1)
        summary["groups"][g] = entry
        add_row(g, GROUPS[g] + f" ({len(seeds)} seed)", entry,
                {"MAE_std_12": entry["12"]["MAE"]["std"], "dMAE60_vs_repro_%": entry["12"]["dMAE_vs_reproduced_percent"]})
    for name, (label, members) in ensembles.items():
        if len(members) < 2:
            continue
        m = horizon_metrics(np.mean(members, axis=0), target)
        summary["ensembles"][name] = {"label": label, "members": len(members), **m,
                                      **{f"dMAE_{h}_vs_reproduced_percent": 100 * (m[h]["MAE"] / repro_m[h]["MAE"] - 1)
                                         for h in ("3", "6", "12", "avg")},
                                      **{f"dMAE_{h}_vs_paper_percent": 100 * (m[h]["MAE"] / PAPER[h]["MAE"] - 1)
                                         for h in ("3", "6", "12")}}
        add_row(name, label + f" ({len(members)} mô hình)", m,
                {"dMAE60_vs_repro_%": summary["ensembles"][name]["dMAE_12_vs_reproduced_percent"]})
        preds[(name, 0)] = np.mean(members, axis=0)
    add_row("paper", "LSTTN bài gốc", {**{h: PAPER[h] for h in PAPER},
                                       "avg": {"MAE": float("nan"), "RMSE": float("nan"), "MAPE_percent": float("nan")}})
    write_csv(RUN / "summary.csv", srows)
    save_json(RUN / "summary.json", summary)

    # Paired block bootstrap vs reproduced LSTTN (positive = MAE reduction).
    boot = {}
    for name in [(MAIN, 0), ("ens_A", 0), ("ens_B", 0), ("base_ft", 0)]:
        if name in preds:
            p = preds[name]
            boot[name[0]] = {str(h * 5): block_bootstrap(np.abs(repro[:, h - 1] - target[:, h - 1]).mean(1),
                                                         np.abs(p[:, h - 1] - target[:, h - 1]).mean(1)) for h in (3, 6, 12)}
    save_json(RUN / "bootstrap.json", boot)

    # Hourly MAE at 60 min (target hour), reproduced LSTTN vs LSTTN+ seed mean.
    best_key = ("ens_B", 0) if ("ens_B", 0) in preds else (MAIN, 0)
    if best_key in preds:
        plus_mean_err = np.abs(preds[best_key][:, 11] - target[:, 11])  # (W,170)
        hour = np.floor(series_np[index[:, 1] + 11, 0, 1] * 24 + 1e-6).astype(int) % 24
        hrows = []
        for hh in range(24):
            m = hour == hh
            a = float(np.abs(repro[m, 11] - target[m, 11]).mean())
            b = float(plus_mean_err[m].mean())
            hrows.append({"target_hour": hh, "LSTTN_reproduced_MAE60": a, "LSTTN_plus_MAE60": b, "compared": best_key[0],
                          "reduction_percent": 100 * (a - b) / a})
        write_csv(RUN / "hourly_mae.csv", hrows)
        node_a = np.abs(repro[:, 11] - target[:, 11]).mean(0)
        node_b = plus_mean_err.mean(0)
        node_gain = 100 * (node_a - node_b) / node_a
        save_json(RUN / "node_gain.json", {"nodes_improved": int((node_gain > 0).sum()), "nodes": 170,
                                           "median_gain_percent": float(np.median(node_gain)),
                                           "gain_top10_worst_nodes_percent": float(node_gain[np.argsort(-node_a)[:10]].mean())})

    # XAI: permutation importance of LSTTN+ seed 0 on all test windows.
    import os
    if (MAIN, 0) in results and not os.environ.get("SKIP_XAI"):
        xai(te, target, summary)
        figures(summary)


@torch.no_grad()
def xai(te, target, summary, repeats=3):
    cfg = load_cfg()
    model = build_model(cfg, "plus")
    model.load_state_dict(torch.load(LOCAL / "runs" / f"{MAIN}_s0" / "best.pt", map_location=DEVICE))
    model.eval()

    def run(mode, perm=None, gen=None):
        outs = []
        for start in range(0, te.n, 64):
            ids = torch.arange(start, min(start + 64, te.n), device=DEVICE)
            short, lt, week, day, _ = te.batch(ids)
            if mode in ("lt", "week", "day"):
                other = te.batch(perm[ids])
                lt, week, day = (other[1] if mode == "lt" else lt, other[2] if mode == "week" else week,
                                 other[3] if mode == "day" else day)
            _, parts = model(short, lt, week, day, return_parts=True)
            short_h, trend_h, ident = parts
            if mode in ("short", "trend", "tod", "dow"):
                other_short, olt, owk, ody, _ = te.batch(perm[ids])
                _, oparts = model(other_short, olt, owk, ody, return_parts=True)
                if mode == "short":
                    short_h = oparts[0]
                elif mode == "trend":
                    trend_h = oparts[1]
                elif mode == "tod":
                    ident = torch.cat((ident[..., :32], oparts[2][..., 32:64], ident[..., 64:]), -1)
                else:
                    ident = torch.cat((ident[..., :64], oparts[2][..., 64:]), -1)
            if mode == "node":
                ident = torch.cat((ident[..., :32][:, perm], ident[..., 32:]), -1)
            out = model.mlp(torch.cat((short_h, trend_h, ident), -1)).transpose(1, 2)
            outs.append(to_flow(out).cpu())
        return torch.cat(outs).numpy()

    ref = horizon_metrics(run("none"), target)
    rows = []
    groups = {"short": "Nhánh ngắn hạn (Graph WaveNet)", "trend": "Nhánh dài hạn + chu kỳ (sau MLP)",
              "lt": "Xu hướng dài hạn (lt)", "week": "Token tuần trước", "day": "Token hôm qua",
              "node": "Embedding trạm", "tod": "Embedding giờ trong ngày", "dow": "Embedding thứ trong tuần"}
    for g, desc in groups.items():
        deltas = {h: [] for h in ("3", "6", "12")}
        for r in range(repeats):
            gen = torch.Generator(device="cpu").manual_seed(1000 + r)
            n = 170 if g == "node" else te.n
            perm = torch.randperm(n, generator=gen).to(DEVICE)
            m = horizon_metrics(run(g, perm), target)
            for h in deltas:
                deltas[h].append(m[h]["MAE"] - ref[h]["MAE"])
        for h in deltas:
            rows.append({"group": g, "description": desc, "horizon_minutes": int(h) * 5,
                         "base_MAE": ref[h]["MAE"], "delta_MAE_mean": float(np.mean(deltas[h])),
                         "delta_MAE_std": float(np.std(deltas[h], ddof=1)),
                         "delta_MAE_percent": 100 * float(np.mean(deltas[h])) / ref[h]["MAE"]})
        print("XAI", g, {h: round(float(np.mean(v)), 3) for h, v in deltas.items()}, flush=True)
    write_csv(RUN / "permutation_importance.csv", rows)

    # Learned embeddings for visualisation.
    np.savez(RUN / "embeddings_plus_s0.npz", node=model.node_emb.cpu().numpy(),
             tod=model.tod_emb.cpu().numpy(), dow=model.dow_emb.cpu().numpy())


def figures(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1) MAE by horizon for every variant vs reproduced and paper.
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    hs = ["3", "6", "12"]
    x = np.arange(3)
    series = [("LSTTN tái hiện (epoch 68)", [summary["reproduced_LSTTN_epoch68"][h]["MAE"] for h in hs], None),
              ("LSTTN bài gốc", [PAPER[h]["MAE"] for h in hs], None)]
    for v in ("base_ft", "plus_ft"):
        if v in summary["groups"]:
            e = summary["groups"][v]
            series.append((LABEL[v], [e[h]["MAE"]["mean"] for h in hs], [e[h]["MAE"]["std"] for h in hs]))
    for name, e in summary["ensembles"].items():
        series.append(("Ensemble " + name[-1] + f" ({e['members']} mô hình)", [e[h]["MAE"] for h in hs], None))
    width = 0.8 / len(series)
    colors = ["#9aa3ad", "#4d4d4d", "#a6cee3", "#1f78b4", "#fdbf6f", "#d95f02"]
    for i, (name, vals, err) in enumerate(series):
        ax.bar(x + (i - len(series) / 2 + 0.5) * width, vals, width, yerr=err, label=name,
               color=colors[i % len(colors)], capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels(["15 phút", "30 phút", "60 phút"])
    ax.set_ylabel("MAE (xe/trạm/5 phút)")
    ax.set_ylim(12, None)
    ax.legend(fontsize=7, ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "mae_by_variant.png", dpi=200)
    plt.close(fig)

    # 2) Hourly MAE at 60 min.
    hourly = list(csv.DictReader(open(RUN / "hourly_mae.csv", encoding="utf-8-sig")))
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    hh = [int(r["target_hour"]) for r in hourly]
    ax.plot(hh, [float(r["LSTTN_reproduced_MAE60"]) for r in hourly], "o-", color="#7f7f7f", ms=3, label="LSTTN tái hiện")
    ax.plot(hh, [float(r["LSTTN_plus_MAE60"]) for r in hourly], "o-", color="#d95f02", ms=3, label="LSTTN+ Ensemble B")
    ax.set_xlabel("Giờ của thời điểm đích")
    ax.set_ylabel("MAE 60 phút")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "hourly_mae60.png", dpi=200)
    plt.close(fig)

    # 3) Permutation importance.
    pi = list(csv.DictReader(open(RUN / "permutation_importance.csv", encoding="utf-8-sig")))
    groups = list(dict.fromkeys(r["group"] for r in pi))
    names = {r["group"]: r["description"] for r in pi}
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    y = np.arange(len(groups))
    for i, (h, c) in enumerate((("15", "#a6cee3"), ("30", "#1f78b4"), ("60", "#d95f02"))):
        vals = [next(float(r["delta_MAE_percent"]) for r in pi if r["group"] == g and r["horizon_minutes"] == h) for g in groups]
        ax.barh(y + (i - 1) * 0.27, vals, 0.27, color=c, label=f"{h} phút")
    ax.set_yticks(y)
    ax.set_yticklabels([names[g] for g in groups], fontsize=8)
    ax.set_xscale("symlog", linthresh=5)
    ax.set_xlabel("MAE tăng khi hoán vị nhóm đặc trưng (%)")
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "permutation_importance.png", dpi=200)
    plt.close(fig)

    # 4) Learned embeddings (PCA).
    emb = np.load(RUN / "embeddings_plus_s0.npz")

    def pca2(a):
        a = a - a.mean(0)
        u, s, vt = np.linalg.svd(a, full_matrices=False)
        return a @ vt[:2].T, (s[:2] ** 2 / (s ** 2).sum())

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
    z, ev = pca2(emb["tod"])
    sc = axes[0].scatter(z[:, 0], z[:, 1], c=np.arange(288) / 12, cmap="twilight", s=8)
    fig.colorbar(sc, ax=axes[0], label="Giờ trong ngày")
    axes[0].set_title(f"Embedding giờ (PCA, {100 * ev.sum():.0f}% phương sai)", fontsize=9)
    series_np = pickle.load(open(ROOT / "datasets/PEMS08/data.pkl", "rb"))
    mean_flow = to_flow(series_np[:10700, :, 0]).mean(0)
    z, ev = pca2(emb["node"])
    sc = axes[1].scatter(z[:, 0], z[:, 1], c=mean_flow, cmap="viridis", s=10)
    fig.colorbar(sc, ax=axes[1], label="Lưu lượng TB (train)")
    axes[1].set_title(f"Embedding trạm (PCA, {100 * ev.sum():.0f}% phương sai)", fontsize=9)
    for a in axes:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(FIG / "embeddings_pca.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
