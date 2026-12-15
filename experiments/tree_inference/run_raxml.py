"""Infer a tree with RAxML-NG (LG+G8, --fast; ignores rho) for every simulated alignment, and evaluate the
true tree on the same alignment (for the likelihood gain of the inferred tree).
Writes {out-dir}/{name}.raxml.bestTree / .raxml.log and {name}.true.raxml.bestTree / .log; finished runs are skipped.
"""
import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import config

HERE = Path(__file__).resolve().parent


def run(job):
    fasta, tree, out_dir, raxml = job
    name = fasta.stem
    common = ["--model", "LG+G8", "--threads", "1", "--seed", "1", "--redo"]
    if not (out_dir / f"{name}.raxml.bestTree").exists():
        subprocess.run([raxml, "--fast", "--msa", str(fasta), *common, "--prefix", str(out_dir / name)],
                       capture_output=True, check=True)
    if not (out_dir / f"{name}.true.raxml.bestTree").exists():
        subprocess.run([raxml, "--evaluate", "--msa", str(fasta), "--tree", str(tree), *common,
                        "--prefix", str(out_dir / f"{name}.true")], capture_output=True, check=True)
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=str(HERE / "tree_10taxa.nwk"))
    ap.add_argument("--n-sites", type=int, default=500)
    ap.add_argument("--sims-dir", default=None, help="default: data/tree_inference/sims{n_sites}")
    ap.add_argument("--out-dir", default=None, help="default: data/tree_inference/raxml{n_sites}")
    ap.add_argument("--raxml", default=str(config.RAXML_ROOT / "raxml-ng"))
    ap.add_argument("--cores", type=int, default=2)
    args = ap.parse_args()

    base = Path(config.DATA_DIR) / "tree_inference"
    sims = Path(args.sims_dir or base / f"sims{args.n_sites}")
    out = Path(args.out_dir or base / f"raxml{args.n_sites}")
    out.mkdir(parents=True, exist_ok=True)
    tree = Path(args.tree).resolve()
    jobs = [(f, tree, out, args.raxml) for f in sorted(sims.glob("*.fasta"))]
    with ProcessPoolExecutor(max_workers=args.cores) as pool:
        for i, name in enumerate(pool.map(run, jobs), start=1):
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
