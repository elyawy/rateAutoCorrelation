# Tree inference

Question: does high site-rate correlation (rho 0.9) hurt tree inference, and does modelling rho recover the loss?

Setup: 10-taxon tree (`tree_10taxa.nwk`, a subtree of gene 91663 drawn at random with seed 1, total length 2.50,
6 internal splits with non-zero length). Simulated alignments for rho 0 and 0.9, paired by seed (1000 + i);
LG, 8 gamma categories (alpha 0.3238), indel-aware rates, gene 91663's indel model; 500 or 1000 sites.
Alignments per rho: 100 at 500 sites, 500 at 1000 sites.

Commands (from the repo root; `--n-sites 500` or `1000`, `--n` alignments per rho for step 1):
1. `python experiments/tree_inference/simulate_alignments.py --n-sites 500`
2. `python experiments/tree_inference/run_raxml.py --n-sites 500` (RAxML-NG `--fast`, which ignores rho; needs `bins/raxml-ng`)
3. `python experiments/tree_inference/analyze_raxml.py --n-sites 500`
4. `python experiments/tree_inference/run_codeml_rho.py --n-sites 500` (codeml with the true topology, rho fixed 0 vs free; about 1.7 h for 2000 runs at 1000 sites on 6 cores)

Work files go to `data/tree_inference/`, results to `results/tree_inference/` (`raxml_500.csv`, `raxml_1000.csv`,
`codeml_500.csv`).

## Results (rho 0 / rho 0.9)

RAxML-NG `--fast`:

| | 500 sites (100 per rho) | 1000 sites (500 per rho) |
|---|---|---|
| true splits missed | 7.5% / 8.7% (p 0.45) | 3.5% / 2.7% (p 0.06) |
| wrong splits | 5.0% / 6.5% (p 0.30) | 2.8% / 2.1% (p 0.04) |
| mean relative branch error | 16% / 25% | 11% / 16% |
| total length / true, SD | 0.085 / 0.244 | 0.062 / 0.157 |
| alpha estimate, SD | 0.031 / 0.072 | 0.022 / 0.051 |

Topology is not hurt by rho 0.9. A gap seen at 1000 sites in a first run of 100 alignments per rho (rho 0.9 worse)
did not replicate with 500 alignments (the sign reversed), so it was noise. Branch lengths, total length and alpha
are unbiased but noisier at rho 0.9 (branch errors p < 1e-4 at both lengths).

codeml with the true topology (rho ignored / rho free; branches and alpha estimated in both):

| | 500 sites, rho 0 | 500 sites, rho 0.9 | 1000 sites, rho 0 | 1000 sites, rho 0.9 |
|---|---|---|---|---|
| mean relative branch error | 16.7% / 16.7% | 25.1% / 19.1% (p 4e-8) | 11.6% / 11.6% | 16.5% / 12.6% (p 3e-26) |
| total length / true, SD | 0.089 / 0.089 | 0.238 / 0.148 | 0.062 / 0.062 | 0.158 / 0.088 |
| alpha estimate, SD | 0.034 / 0.034 | 0.070 / 0.060 (abs error p 0.17) | 0.022 / 0.022 | 0.051 / 0.040 (abs error p 3e-16) |

500 sites: 100 alignments per rho (first run); 1000 sites: 500 per rho (20 of the 2000 runs failed, all at rho 0, so
14 of the 500 rho 0 alignments have no complete pair; rho 0.9 is complete).

Free rho is estimated well (mean 0.024 at true 0 and 0.899 at true 0.9 at 1000 sites). At rho 0 ignoring rho costs
nothing. At rho 0.9 modelling rho recovers roughly 80% of the extra branch error and 70% of the extra length noise,
and part of the alpha noise (the alpha gain is only resolved at 500 alignments), but does not fully reach the rho 0
level.
