"""Compare the RAxML-NG trees with the true tree, rho 0 vs rho 0.9 (paired by simulation).

Per alignment: share of true internal splits missed, share of inferred splits that contradict the true tree,
total tree length / true, median relative error of the shared branches, alpha estimate, and the log-likelihood
of the inferred tree minus that of the true tree. True splits with length <= 2e-6 are treated as absent.
Writes results/tree_inference/raxml_{n_sites}.csv and prints means and paired Wilcoxon tests.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from ete3 import Tree
from scipy.stats import wilcoxon

import config

HERE = Path(__file__).resolve().parent


def splits(tree, taxa, ref):
    """{split (side without ref): total branch length}."""
    d = {}
    for n in tree.traverse():
        if n.is_root():
            continue
        s = frozenset(n.get_leaf_names())
        if ref in s:
            s = taxa - s
        d[s] = d.get(s, 0) + n.dist
    return d


def last_float(path, pattern):
    return float(re.findall(pattern, Path(path).read_text())[-1])


def compatible(a, b):
    return not (a & b) or a <= b or b <= a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=str(HERE / "tree_10taxa.nwk"))
    ap.add_argument("--n-sites", type=int, default=500)
    ap.add_argument("--sims-dir", default=None)
    ap.add_argument("--raxml-dir", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base = Path(config.DATA_DIR) / "tree_inference"
    sims = Path(args.sims_dir or base / f"sims{args.n_sites}")
    raxml = Path(args.raxml_dir or base / f"raxml{args.n_sites}")
    out = Path(args.out or config.REPO_ROOT / "results" / "tree_inference" / f"raxml_{args.n_sites}.csv")

    true_tree = Tree(args.tree)
    taxa = frozenset(true_tree.get_leaf_names())
    ref = sorted(taxa)[0]
    true = splits(true_tree, taxa, ref)
    real = {s: l for s, l in true.items() if l > 2e-6}
    internal = [s for s in real if 1 < len(s) < len(taxa) - 1]
    short = [s for s in internal if real[s] < 0.01]
    long_ = [s for s in internal if real[s] >= 0.01]

    rows = []
    for fasta in sorted(sims.glob("*.fasta")):
        name = fasta.stem  # r{rho}_{i}
        rho, sim = re.fullmatch(r"r([\d.]+)_(\d+)", name).groups()
        est = splits(Tree(str(raxml / f"{name}.raxml.bestTree")), taxa, ref)
        est_internal = [s for s, l in est.items() if 1 < len(s) < len(taxa) - 1 and l > 1e-5]
        err = np.array([abs(est[s] - real[s]) / real[s] for s in real if s in est])
        ll = r"Final LogLikelihood: (-[\d.]+)"
        rows.append(dict(
            rho=float(rho), sim=sim,
            missed=np.mean([s not in est for s in internal]),
            missed_short=np.mean([s not in est for s in short]),
            missed_long=np.mean([s not in est for s in long_]),
            wrong=np.mean([any(not compatible(s, t) for t in internal) for s in est_internal]),
            len_ratio=sum(est.values()) / sum(true.values()),
            branch_err=np.median(err),
            alpha=last_float(raxml / f"{name}.raxml.log", r"alpha: ([\d.]+)"),
            lnl_gain=last_float(raxml / f"{name}.raxml.log", ll) - last_float(raxml / f"{name}.true.raxml.log", ll)))
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"{len(internal)} true internal splits, {len(short)} short (< 0.01); wrote {out}")
    print(df.groupby("rho")[list(df.columns[2:])].agg(["mean", "std", "median"]).T.to_string())
    for col in ["missed", "wrong", "len_ratio", "branch_err", "alpha"]:
        p = df.pivot(index="sim", columns="rho", values=col)
        line = f"{col}: paired Wilcoxon p = {wilcoxon(p[0.0], p[0.9]).pvalue:.4f}"
        if col == "len_ratio":
            line += f", |ratio - 1| p = {wilcoxon(abs(p[0.0] - 1), abs(p[0.9] - 1)).pvalue:.4f}"
        print(line)


if __name__ == "__main__":
    main()
