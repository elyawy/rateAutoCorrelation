"""Alignment effect: how much does alignment error alone change the rho estimates?

For each sampled rho, simulate one MSA with indels on the reference tree (the true alignment), strip its gaps,
realign with MAFFT (FFT-NS-1, via the itaxotools-mafftpy package) and estimate rho on both alignments with
codeml (alpha and branches fixed, rho free) and with the CNN. Also records the sum-of-pairs score (SOP):
the fraction of truly homologous residue pairs that MAFFT puts in the same column.
One row per sample goes to results/alignment_effect/alignment_effect.csv.

Needs: pip install itaxotools-mafftpy
"""
import argparse
import csv
import os
import re
import shutil
import subprocess
import tempfile
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")
from msasim import (ALPHABET_CODES, MODEL_CODES, ReplacementModelSpec,
                    SimProtocol, SiteRateModelSpec, Simulator)
from msasim.constants import SITE_RATE_MODELS
from msasim.distributions import ZipfDistribution

import config
from common.features_calculator import calculate_cnn_input, calculate_scalar_features
from common.model import RhoRegressor

ROOT_LEN = 500
GAMMA_CATEGORIES = 8
INS_RATE, INS_ZIPF = 0.01, 2.15
DEL_RATE, DEL_ZIPF = 0.03, 1.52
ZIPF_TRUNCATION = 150
MAFFT_CMD = "mafftpy-fftns1"  # console script installed by: pip install itaxotools-mafftpy


def simulate(tree, rho, alpha, seed):
    """Simulate one MSA with indels (indel-aware rate categories); return [(name, sequence)]."""
    protocol = SimProtocol(
        tree,
        root_seq_size=ROOT_LEN,
        insertion_rate=INS_RATE,
        deletion_rate=DEL_RATE,
        insertion_dist=ZipfDistribution(INS_ZIPF, ZIPF_TRUNCATION),
        deletion_dist=ZipfDistribution(DEL_ZIPF, ZIPF_TRUNCATION),
        seed=seed,
    )
    rate_model = SiteRateModelSpec(
        gamma_alpha=alpha,
        gamma_categories=GAMMA_CATEGORIES,
        site_rate_correlation=rho,
        indel_awareness=SITE_RATE_MODELS.INDEL_AWARE,
    )
    model = ReplacementModelSpec(
        model=MODEL_CODES.LG, alphabet=ALPHABET_CODES.PROTEIN, site_rate_model=rate_model
    )
    msa = Simulator(protocol, model)()
    rows = []
    for i in range(msa.get_num_sequences()):
        header, seq = msa.get_msa_row(i).split("\n", 1)
        rows.append((header.lstrip(">").strip(), seq.replace("\n", "")))
    return rows


def read_fasta(path):
    records, name, cur = [], None, []
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            if name is not None:
                records.append((name, "".join(cur)))
            name, cur = line[1:].strip(), []
        else:
            cur.append(line.strip())
    records.append((name, "".join(cur)))
    return records


def realign(rows, mafft):
    """Drop the gaps and realign with MAFFT; return rows in the input order."""
    with tempfile.TemporaryDirectory() as tmp:
        unaligned, aligned = Path(tmp) / "in.fasta", Path(tmp) / "out.fasta"
        unaligned.write_text("".join(f">{n}\n{s.replace('-', '')}\n" for n, s in rows))
        subprocess.run([shutil.which(mafft) or mafft, str(unaligned), str(aligned)],
                       check=True, capture_output=True)
        new = {n: s.upper() for n, s in read_fasta(aligned)}
    assert set(new) == {n for n, _ in rows}, "sequences changed during realignment"
    out = [(n, new[n]) for n, _ in rows]
    assert all(a.replace("-", "") == b.replace("-", "") for (_, a), (_, b) in zip(rows, out)), \
        "residues changed during realignment"
    return out


def sum_of_pairs(true_rows, other_rows):
    """Fraction of residue pairs sharing a column in the true alignment that also share one in the other."""
    by_true_col = defaultdict(Counter)  # true column -> {column in the other alignment: n residues}
    for (_, t), (_, o) in zip(true_rows, other_rows):
        t_cols = [k for k, c in enumerate(t) if c != "-"]
        o_cols = [k for k, c in enumerate(o) if c != "-"]
        for tc, oc in zip(t_cols, o_cols):
            by_true_col[tc][oc] += 1
    total = hit = 0
    for counts in by_true_col.values():
        n = sum(counts.values())
        total += n * (n - 1) // 2
        hit += sum(c * (c - 1) // 2 for c in counts.values())
    return hit / total if total else float("nan")


def write_phylip(rows, path):
    with open(path, "w") as f:
        f.write(f" {len(rows)} {len(rows[0][1])}\n")
        for name, seq in rows:
            f.write(f"{name}  {seq}\n")


def run_codeml(codeml, template, lg_dat, tree_file, rows, alpha, timeout):
    """Run codeml in a temp dir (deleted afterwards); return the rho estimate."""
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        write_phylip(rows, run_dir / "aln.phy")
        (run_dir / "tree.nwk").write_text(Path(tree_file).read_text())
        ctl = (
            Path(template).read_text()
            .replace("SEQFILE_PLACEHOLDER", "aln.phy")
            .replace("TREEFILE_PLACEHOLDER", "tree.nwk")
            .replace("WAGFILE_PLACEHOLDER", str(Path(lg_dat).resolve()))
            .replace("ALPHA_PLACEHOLDER", str(alpha))
        )
        (run_dir / "codeml.ctl").write_text(ctl)
        subprocess.run([str(Path(codeml).resolve()), "codeml.ctl"], cwd=run_dir,
                       capture_output=True, timeout=timeout)
        mlb = run_dir / "mlb"
        m = re.search(r"rho \(correlation\)\s*=\s*([-\d.eE+]+)", mlb.read_text()) if mlb.exists() else None
        return float(m.group(1)) if m else float("nan")


def nn_rho(model, rows):
    seqs = [s for _, s in rows]
    x = calculate_cnn_input(seqs, alphabet_size=20).float().unsqueeze(0)
    s = calculate_scalar_features(seqs, alphabet_size=20).float().unsqueeze(0)
    with torch.no_grad():
        return model(x, s).item()


def run_sample(job):
    """One sample: simulate, realign, estimate rho on both alignments; return the CSV row."""
    torch.set_num_threads(1)
    true_rows = simulate(job["tree_str"], job["rho"], job["alpha"], job["seed"])
    mafft_rows = realign(true_rows, job["mafft"])

    model = RhoRegressor()
    model.load_state_dict(torch.load(config.MODEL_PATH, map_location="cpu"))
    model.eval()

    row = {"sample": job["k"], "seed_id": job["seed_id"], "seed": job["seed"], "true_rho": job["rho"], "alpha": job["alpha"],
           "n_columns_true": len(true_rows[0][1]), "n_columns_mafft": len(mafft_rows[0][1]),
           "sop": sum_of_pairs(true_rows, mafft_rows)}
    for label, aln in (("true_aln", true_rows), ("mafft", mafft_rows)):
        row[f"codeml_{label}"] = run_codeml(job["codeml"], job["template"], job["lg_dat"], job["tree"],
                                            aln, job["alpha"], job["timeout"])
        row[f"nn_{label}"] = nn_rho(model, aln)
    return row


def summarize(rows):
    df = pd.DataFrame(rows)
    print(f"\nn = {len(df)}, mean SOP = {df['sop'].mean():.3f}")
    for est in ("codeml", "nn"):
        shift = df[f"{est}_mafft"] - df[f"{est}_true_aln"]
        print(f"{est}: mean shift (MAFFT - true alignment) = {shift.mean():+.3f}")
        for label in ("true_aln", "mafft"):
            err = df[f"{est}_{label}"] - df["true_rho"]
            print(f"   {label}: bias {err.mean():+.3f}, RMSE {np.sqrt((err ** 2).mean()):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=str(config.DATA_DIR / "reference_tree.nwk"))
    ap.add_argument("--codeml", default=config.CODEML_EXECUTABLE)
    ap.add_argument("--lg-dat", default=config.MODELDAT_FILE)
    ap.add_argument("--template", default=config.CODEML_TEMPLATE)
    ap.add_argument("--mafft", default=MAFFT_CMD)
    ap.add_argument("--out-dir", default=str(config.REPO_ROOT / "results" / "alignment_effect"))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--n-rho", type=int, default=1,
                    help="rho values per seed (same indel history); 1 = one random rho per seed")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--n-workers", type=int, default=1,
                    help="samples processed in parallel (codeml itself is single-threaded)")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tree_str = Path(args.tree).read_text().strip()
    rng = np.random.default_rng(args.seed)
    rhos = rng.uniform(0.01, 0.99, args.n)
    # n_rho > 1: every seed (= one indel history) is run at each rho of a fixed grid (paired design)
    grid = np.linspace(0.05, 0.95, args.n_rho)
    # draw all seeds up front so results do not depend on the number of workers
    seeds = [int(rng.integers(1, 2**31 - 1)) for _ in range(args.n)]
    jobs = [dict(k=0, seed_id=i, rho=float(rho), seed=seeds[i], tree_str=tree_str,
                 tree=args.tree, alpha=args.alpha, mafft=args.mafft, codeml=args.codeml,
                 template=args.template, lg_dat=args.lg_dat, timeout=args.timeout)
            for i in range(args.n) for rho in ([rhos[i]] if args.n_rho == 1 else grid)]
    for k, j in enumerate(jobs):
        j["k"] = k
    csv_name = "alignment_effect.csv" if args.n_rho == 1 else "alignment_effect_paired.csv"

    rows = []
    with ProcessPoolExecutor(max_workers=args.n_workers) as pool:
        for fut in as_completed([pool.submit(run_sample, j) for j in jobs]):
            row = fut.result()
            rows.append(row)
            rows.sort(key=lambda r: r["sample"])
            print({k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in row.items()}, flush=True)
            with open(out / csv_name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                w.writeheader()
                w.writerows(rows)
    summarize(rows)


if __name__ == "__main__":
    main()