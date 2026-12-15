"""
Null control: shuffle all columns of each real MSA (destroys site correlation, keeps column composition)
for genes with low / mid / high predicted rho, then rerun the CNN on the shuffled alignments.
If the model detects site correlation, shuffled predictions should drop to low rho.

Genes and their predicted rho come from results/real_data/results_real.csv (pipeline/4_inference/run_cnn_real.py),
alignment lengths from data/selected_msas.csv, alignments from config.REAL_MSA_DIR.
Writes results/shuffle_control/shuffle_control.csv.
"""

import numpy as np
import pandas as pd
import torch

import config
from common.features_calculator import calculate_cnn_input, calculate_scalar_features
from common.model import RhoRegressor

N_PER_GROUP = 500
SEED = 0
MIN_LENGTH = 500  # only draw genes from alignments this long (predictions are noisier below)
PRED_CSV = config.REPO_ROOT / "results" / "real_data" / "results_real.csv"  # gene, time, nn_rho
LENGTH_CSV = config.REPO_ROOT / "data" / "selected_msas.csv"  # gene, columns
OUT_CSV = config.REPO_ROOT / "results" / "shuffle_control" / "shuffle_control.csv"

GROUPS = {
    "low (<0.25)": lambda r: r < 0.25,
    "mid (0.45-0.55)": lambda r: (r >= 0.45) & (r <= 0.55),
    "high (>0.75)": lambda r: r > 0.75,
}


def read_fasta(path):
    seqs, cur = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur))
                    cur = []
            else:
                cur.append(line.strip())
    if cur:
        seqs.append("".join(cur))
    return seqs


def shuffled_alignment(gene, rng):
    """Shuffle all columns of a gene's alignment with one random permutation."""
    seqs = read_fasta(config.REAL_MSA_DIR / f"{gene}.fasta")
    columns = np.array([list(s) for s in seqs])  # (n_sequences, n_sites)
    columns = columns[:, rng.permutation(columns.shape[1])]
    return ["".join(row) for row in columns]


def main():
    rng = np.random.default_rng(SEED)
    lengths = pd.read_csv(LENGTH_CSV, usecols=["gene", "columns"])
    df = pd.read_csv(PRED_CSV).merge(lengths, on="gene").rename(columns={"nn_rho": "pred_rho"})
    df = df[df["columns"] >= MIN_LENGTH].dropna(subset=["pred_rho"])

    selected = []
    for name, cond in GROUPS.items():
        pool = df[cond(df["pred_rho"])]
        print(f"{name}: {len(pool)} genes available")
        selected.append(pool.sample(min(N_PER_GROUP, len(pool)), random_state=SEED).assign(group=name))
    selected = pd.concat(selected, ignore_index=True)

    model = RhoRegressor()
    model.load_state_dict(torch.load(config.MODEL_PATH, map_location="cpu"))
    model.eval()

    shuffled_rho = np.zeros(len(selected))
    with torch.no_grad():
        for i, gene in enumerate(selected["gene"]):
            seqs = shuffled_alignment(gene, rng)
            x = calculate_cnn_input(seqs, alphabet_size=20).float().unsqueeze(0)
            s = calculate_scalar_features(seqs, alphabet_size=20).float().unsqueeze(0)
            shuffled_rho[i] = model(x, s).item()
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(selected)}")
    selected["shuffled_rho"] = shuffled_rho

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    selected[["gene", "group", "pred_rho", "shuffled_rho"]].to_csv(OUT_CSV, index=False)

    print("\nmean rho per group (original -> shuffled)")
    for name, g in selected.groupby("group", sort=False):
        print(f"  {name} (n={len(g)}): {g['pred_rho'].mean():.3f} -> {g['shuffled_rho'].mean():.3f}")
    print(f"saved {OUT_CSV}")


if __name__ == "__main__":
    main()
