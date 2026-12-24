"""One-off conversion of the neural-PID v2 torch weights to a NumPy .npz.

The standalone app runs the network in NumPy, so it never needs torch.
Output layout matches the neural-PID repo's ``redundancy_net.npz``:
W0, b0, ..., W4, b4 (W in torch layout, out x in).

Usage:
    python tools/export_neural_pid_weights.py <dir with redundancy_net.pt> [out_dir]
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import torch


def export(model_dir, out_dir):
    model_dir, out_dir = Path(model_dir), Path(out_dir)
    path = model_dir / "redundancy_net.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("model", state)
    idx = sorted({int(k.split(".")[1]) for k in state if k.startswith("mlp.") and k.endswith(".weight")})
    arrays = {}
    for i, j in enumerate(idx):
        arrays[f"W{i}"] = state[f"mlp.{j}.weight"].detach().cpu().numpy().astype(np.float64)
        arrays[f"b{i}"] = state[f"mlp.{j}.bias"].detach().cpu().numpy().astype(np.float64)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "redundancy_net.npz", **arrays)
    for extra in ("model_metadata.json", "evaluation.json"):
        if (model_dir / extra).exists():
            shutil.copy(model_dir / extra, out_dir / extra)
    print(f"Saved {len(idx)} layers from {path} to {out_dir / 'redundancy_net.npz'}")


if __name__ == "__main__":
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else str(
        Path(__file__).resolve().parents[1] / "nif_toolbox" / "resources" / "neural_pid")
    export(src, out)
