"""Predicted vs true rho, one panel per test window size.

Runs the saved model (config.MODEL_PATH) on the test sims sims_{FILE_TAG}_w{w}_n{N_TEST}_test.npz in
config.TRAINING_SIMULATION_DIR (made by pipeline/2_training/2_generate_training_sims.py, --test-only is enough)
and writes results/plots/pred_vs_true.png.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import config
from common.model import RhoRegressor

OUT = config.REPO_ROOT / "results" / "plots" / "pred_vs_true.png"

model = RhoRegressor()
model.load_state_dict(torch.load(config.MODEL_PATH, map_location="cpu"))
model.eval()

fig, axes = plt.subplots(1, len(config.TEST_SIZES), figsize=(4 * len(config.TEST_SIZES), 4), sharey=True)
for ax, w in zip(axes, config.TEST_SIZES):
    d = np.load(Path(config.TRAINING_SIMULATION_DIR) / f"sims_{config.FILE_TAG}_w{w}_n{config.N_TEST}_test.npz")
    features, scalars = torch.from_numpy(d["features"]), torch.from_numpy(d["scalars"])
    with torch.no_grad():
        pred = torch.cat([model(features[i:i + 250], scalars[i:i + 250]) for i in range(0, len(features), 250)]).numpy()
    ax.scatter(d["rho"], pred, s=4, alpha=0.4)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title(f"w={w}")
    ax.set_xlabel("true rho")
    # add R^2 to the plot
    r2 = np.corrcoef(d["rho"], pred)[0, 1]
    ax.text(0.05, 0.95, f"$R^2={r2:.3f}$", transform=ax.transAxes, va="top", ha="left")
    
axes[0].set_ylabel("predicted rho")
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=150)
print(f"wrote {OUT}")
