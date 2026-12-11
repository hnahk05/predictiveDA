"""Shared paths and helpers for the LSTTN+ experiment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "results" / "extension" / "lsttn_plus_v1"
LOCAL = ROOT / ".local_checks" / "lsttn_plus_v1"
CACHE = LOCAL / "cache"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonable(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def save_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=_jsonable), encoding="utf-8")
    temp.replace(path)


def metric(pred, target, mask=None):
    """Same definitions as the report: MAE all labels, RMSE target!=0, MAPE target>=0.01."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    m = np.ones(target.shape, dtype=bool) if mask is None else np.broadcast_to(mask, target.shape)
    err = pred - target
    rm = m & (target != 0)
    mp = m & (target >= 0.01)
    return {
        "MAE": float(np.abs(err[m]).mean()),
        "RMSE": float(np.sqrt(np.square(err[rm]).mean())),
        "MAPE_percent": float(100.0 * np.mean(np.abs(err[mp]) / target[mp])),
    }


def horizon_metrics(pred, target):
    """pred/target: (windows, 12, 170) in original Flow units. Keys 3/6/12 = 15/30/60 min."""
    out = {str(h): metric(pred[:, h - 1], target[:, h - 1]) for h in (3, 6, 12)}
    out["avg"] = metric(pred, target)
    return out
