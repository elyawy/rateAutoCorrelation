# Tree inference

Question: does high site-rate correlation (rho 0.9) hurt tree inference, and does modelling rho recover the loss?

Setup: 10-taxon tree (`tree_10taxa.nwk`, a subtree of gene 91663 drawn at random with seed 1, total length 2.50,
6 internal splits with non-zero length). 100 simulated alignments per rho (0 and 0.9), paired by seed 1000-1099;
LG, 8 gamma categories (alpha 0.3238), indel-aware rates, gene 91663's indel model; 500 or 1000 sites.

Commands (from the repo root; `--n-sites 500` or `1000`):
1. `python experiments/tree_inference/simulate_alignments.py --n-sites 500`
2. `python experiments/tree_inference/run_raxml.py --n-sites 500` (RAxML-NG `--fast`, which ignores rho; needs `bins/raxml-ng`)
3. `python experiments/tree_inference/analyze_raxml.py --n-sites 500`
4. `python experiments/tree_inference/run_codeml_rho.py --n-sites 500` (codeml with the true topology, rho fixed 0 vs free)

Work files go to `data/tree_inference/`, results to `results/tree_inference/` (`raxml_500.csv`, `raxml_1000.csv`,
`codeml_500.csv`).

Results (mean over 100 alignments, rho 0 / rho 0.9):

| RAxML-NG `--fast` | 500 sites | 1000 sites |
|---|---|---|
| true splits missed | 7.7% / 8.5% (p 0.67) | 2.3% / 4.8% (p 0.03) |
| wrong splits | 6.2% / 6.3% (p 0.89) | 1.9% / 3.6% (p 0.04) |
| median relative branch error | 16% / 24% | 11% / 18% |
| total length / true, SD | 0.09 / 0.24 | 0.06 / 0.17 |
| alpha estimate, SD | 0.03 / 0.07 | 0.02 / 0.05 |

The 1000-site topology gap is borderline (only 6 splits); treat as unconfirmed.

codeml, 500 sites, true topology (rho ignored / rho free):

| | rho 0 | rho 0.9 |
|---|---|---|
| median relative branch error | 16.7% / 16.7% | 25.1% / 19.1% (p 4e-8) |
| total length / true, SD | 0.089 / 0.089 | 0.238 / 0.148 |
| alpha estimate, SD | 0.034 / 0.034 | 0.070 / 0.060 |

Free rho is estimated well (mean 0.03 at true 0, 0.90 at true 0.9). Ignoring rho causes much of the extra noise
in lengths and branches, but free rho does not fully reach the rho 0 level.

Caveats: one source tree (one random 10-taxon subset), one alpha, one rho level; codeml uses the same rate model
family that generated the data. Results were produced with msasim 26.12.1, RAxML-NG 2.0.4 and codeml built from
abacus-gene/paml.
