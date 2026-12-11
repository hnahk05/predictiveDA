"""Check that the cached pipeline reproduces the original LSTTN forward pass.

Loads the epoch-68 LSTTN checkpoint into the cached-feature model (variant 'base',
which has the same downstream modules) and compares its test predictions with the
predictions exported from the original full forward pass. Runs on CPU.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

import scripts.extension.lsttn_plus.common as common

common.DEVICE = "cpu"
import scripts.extension.lsttn_plus.train_lsttn_plus as T  # noqa: E402

T.DEVICE = "cpu"


def main(n=512):
    meta = json.loads((ROOT / "results/extension/inference_cost.json").read_text())
    ck = torch.load(ROOT / meta["checkpoint"]["path"], map_location="cpu")["model_state_dict"]
    model = T.LSTTNPlus(T.load_cfg(), graph_mode="author", embeddings=False)
    keep = {k: v for k, v in ck.items() if not k.startswith(("transformer", "long_term_trend_extractor"))}
    missing, unexpected = model.load_state_dict(keep, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    model.eval()
    series = torch.as_tensor(pickle.load(open(ROOT / "datasets/PEMS08/data.pkl", "rb")), dtype=torch.float32)
    te = T.SplitData("test", series)
    ids = torch.linspace(0, te.n - 1, n).long()
    with torch.no_grad():
        preds = []
        for chunk in ids.split(32):
            short, lt, week, day, _ = te.batch(chunk)
            preds.append(T.to_flow(model(short, lt, week, day).transpose(1, 2)))
    pred = torch.cat(preds).numpy()
    ref = np.load(ROOT / ".local_checks/gated_fusion_v1/cache_v2/test/baseline.npy", mmap_mode="r")[ids.numpy()]
    diff = np.abs(pred - ref)
    out = {"windows_checked": n, "max_abs_diff_flow": float(diff.max()), "mean_abs_diff_flow": float(diff.mean()),
           "note": "Cached features (float32, CUDA) + epoch-68 downstream weights on CPU vs original full-forward export"}
    common.save_json(common.RUN / "cache_fidelity.json", out)
    print(out)


if __name__ == "__main__":
    main()
