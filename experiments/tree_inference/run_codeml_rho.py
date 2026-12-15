"""codeml on the simulated alignments with the TRUE topology: rho fixed at 0 ("zero", rho ignored) vs rho free
("free"). Branch lengths and alpha are estimated in both. Compares total length, branch error and alpha with the
truth, paired by simulation, and writes results/tree_inference/codeml_{n_sites}.csv.
Runs of finished alignments are skipped (marker file `done`).
"""
import argparse
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from ete3 import Tree
from scipy.stats import wilcoxon
from tqdm import tqdm

import config

HERE = Path(__file__).resolve().parent
TRUE_ALPHA = 0.323821


def read_fasta(path):
    seqs = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            key = line[1:].strip()
            seqs[key] = ""
        else:
            seqs[key] += line.strip()
    return seqs


def run(fasta, free, newick, codeml, lg_dat, out_root, timeout):
    d = out_root / f"{fasta.stem}_{'free' if free else 'zero'}"
    if (d / "done").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    seqs = read_fasta(fasta)
    (d / "a.phy").write_text(f"{len(seqs)} {len(next(iter(seqs.values())))}\n"
                             + "".join(f"{k}  {v}\n" for k, v in seqs.items()))
    (d / "t.nwk").write_text(f"{len(seqs)} 1\n{newick}\n")
    ctl = dict(seqfile="a.phy", treefile="t.nwk", outfile="out.txt", noisy=0, verbose=0, runmode=0, seqtype=2,
               aaRatefile=Path(lg_dat).resolve(), model=2, Mgene=0, clock=0, fix_alpha=0, alpha=0.5, Malpha=0,
               ncatG=8, fix_rho=0 if free else 1, rho=0.5 if free else 0, getSE=0, RateAncestor=0,
               Small_Diff=".5e-6", cleandata=0, method=0, fix_blength=0)
    (d / "c.ctl").write_text("".join(f"{k} = {v}\n" for k, v in ctl.items()))
    try:
        subprocess.run([str(Path(codeml).resolve()), "c.ctl"], cwd=d, stdin=subprocess.DEVNULL,
                       capture_output=True, timeout=timeout)
        (d / "done").touch()
    except subprocess.TimeoutExpired:
        pass
    return d


def splits(tree, taxa, ref):
    d = {}
    for n in tree.traverse():
        if n.is_root():
            continue
        s = frozenset(n.get_leaf_names())
        if ref in s:
            s = taxa - s
        d[s] = d.get(s, 0) + n.dist
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=str(HERE / "tree_10taxa.nwk"))
    ap.add_argument("--n-sites", type=int, default=500)
    ap.add_argument("--sims-dir", default=None)
    ap.add_argument("--out-dir", default=None, help="default: data/tree_inference/codeml{n_sites}")
    ap.add_argument("--results", default=None)
    ap.add_argument("--codeml", default=config.CODEML_EXECUTABLE)
    ap.add_argument("--lg-dat", default=config.MODELDAT_FILE)
    ap.add_argument("--cores", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()

    base = Path(config.DATA_DIR) / "tree_inference"
    sims = Path(args.sims_dir or base / f"sims{args.n_sites}")
    out_root = Path(args.out_dir or base / f"codeml{args.n_sites}")
    results = Path(args.results or config.REPO_ROOT / "results" / "tree_inference" / f"codeml_{args.n_sites}.csv")

    tree = Tree(args.tree)
    taxa = frozenset(tree.get_leaf_names())
    ref = sorted(taxa)[0]
    true = splits(tree, taxa, ref)
    real = {s: l for s, l in true.items() if l > 2e-6}
    tree.unroot()  # codeml wants an unrooted tree
    newick = tree.write(format=5, dist_formatter="%.6f")

    jobs = [(f, free) for f in sorted(sims.glob("*.fasta")) for free in (False, True)]
    with ThreadPoolExecutor(args.cores) as pool:
        dirs = list(tqdm(pool.map(lambda j: run(j[0], j[1], newick, args.codeml, args.lg_dat, out_root, args.timeout), jobs), total=len(jobs), desc="codeml"))

    rows, failed = [], 0
    for (fasta, free), d in zip(jobs, dirs):
        rho, sim = re.fullmatch(r"r([\d.]+)_(\d+)", fasta.stem).groups()
        try:
            out = (d / "out.txt").read_text()
            nwk = [l for l in out.splitlines() if l.startswith("(") and ref in l][-1]
            est = splits(Tree(nwk.replace(": ", ":").replace(", ", ",")), taxa, ref)
            rows.append(dict(
                rho=float(rho), sim=sim, model="free" if free else "zero",
                len_ratio=sum(est.values()) / sum(true.values()),
                branch_err=np.median([abs(est[s] - l) / l for s, l in real.items()]),
                alpha=float(re.findall(r"alpha \(gamma, K = 8\) =\s+([\d.]+)", out)[-1]),
                rho_hat=float(re.findall(r"rho \(correlation\) =\s+([\d.-]+)", out)[-1]) if free else np.nan))
        except Exception:
            failed += 1
    df = pd.DataFrame(rows)
    results.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(results, index=False)
    print(f"failed {failed}, n {len(df)}, wrote {results}")
    print(df.groupby(["rho", "model"])[["len_ratio", "branch_err", "alpha", "rho_hat"]].agg(["mean", "std"]).T.to_string())
    for rho in sorted(df["rho"].unique()):
        for col, target in (("len_ratio", 1), ("alpha", TRUE_ALPHA), ("branch_err", 0)):
            p = df[df.rho == rho].pivot(index="sim", columns="model", values=col).dropna()
            a, b = abs(p.zero - target), abs(p.free - target)
            print(f"rho {rho} {col}: n {len(p)}, abs error zero {a.mean():.4f} free {b.mean():.4f}, "
                  f"paired Wilcoxon p = {wilcoxon(a, b).pvalue:.2g}")


if __name__ == "__main__":
    main()
