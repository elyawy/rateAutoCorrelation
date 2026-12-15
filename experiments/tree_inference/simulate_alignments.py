"""Simulate the alignments for the tree-inference experiment.

On the 10-taxon tree (tree_10taxa.nwk, a subtree of gene 91663): N alignments per rho (0 and 0.9),
LG, 8 gamma categories, indel-aware rate correlation, gene 91663's alpha and indel model.
The same seeds are used for every rho, so alignments are paired across rho.
Writes {out-dir}/r{rho}_{i:02d}.fasta; existing files are skipped.
"""
import argparse
from pathlib import Path

from msasim import (ALPHABET_CODES, MODEL_CODES, ReplacementModelSpec,
                    SimProtocol, SiteRateModelSpec, Simulator)
from msasim.constants import SITE_RATE_MODELS
from msasim.distributions import ZipfDistribution

import config

HERE = Path(__file__).resolve().parent
ALPHA = 0.323821
GAMMA_CATEGORIES = 8
INS_RATE, INS_ZIPF = 0.00118243, 2.10244
DEL_RATE, DEL_ZIPF = 0.00606506, 1.4337
ZIPF_TRUNCATION = 150


def simulate(tree, n_sites, rho, seed, path):
    protocol = SimProtocol(
        tree,
        root_seq_size=n_sites,
        insertion_rate=INS_RATE,
        deletion_rate=DEL_RATE,
        insertion_dist=ZipfDistribution(INS_ZIPF, ZIPF_TRUNCATION),
        deletion_dist=ZipfDistribution(DEL_ZIPF, ZIPF_TRUNCATION),
        seed=seed,
    )
    model = ReplacementModelSpec(
        model=MODEL_CODES.LG, alphabet=ALPHABET_CODES.PROTEIN,
        site_rate_model=SiteRateModelSpec(gamma_alpha=ALPHA, gamma_categories=GAMMA_CATEGORIES,
                                          site_rate_correlation=rho,
                                          indel_awareness=SITE_RATE_MODELS.INDEL_AWARE))
    Simulator(protocol, model)().write_msa(str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=str(HERE / "tree_10taxa.nwk"))
    ap.add_argument("--n-sites", type=int, default=500)
    ap.add_argument("--n", type=int, default=100, help="alignments per rho")
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.0, 0.9])
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--out-dir", default=None, help="default: data/tree_inference/sims{n_sites}")
    args = ap.parse_args()

    out = Path(args.out_dir or config.DATA_DIR / "tree_inference" / f"sims{args.n_sites}")
    out.mkdir(parents=True, exist_ok=True)
    tree = Path(args.tree).read_text().strip()
    for rho in args.rhos:
        for i in range(args.n):
            path = out / f"r{rho}_{i:02d}.fasta"
            if not path.exists():
                simulate(tree, args.n_sites, rho, args.seed + i, path)
        print(f"rho={rho}: {args.n} alignments in {out}", flush=True)


if __name__ == "__main__":
    main()
