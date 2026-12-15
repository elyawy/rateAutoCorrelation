# Sim benchmark

Question: how closely does the CNN recover the true rho on held-out simulated alignments?

Inputs: held-out gene trees (estimates CSV + `data/no_sync/indel_estimates_2.csv`), codeml in `bins/`, the trained model.

Commands (from the repo root, in this order):
1. `python experiments/sim_benchmark/simulate_benchmark_msas.py`
   writes `simulated_data/sim_*/alignment.phy`, `tree.newick` and `simulated_data/truth.csv`.
2. `python pipeline/3_codeml/run_codeml.py --mode sim --cores 4`
   runs codeml on every simulation, writes `codeml_runs/`.
3. `python experiments/sim_benchmark/compare_codeml_vs_cnn_sim.py`
   runs the CNN on each simulation and compares both estimates with the true rho.

Output: `results/sim_benchmark/results.csv`; RMSE and correlation per scale are printed.

Expected headline: 139/150 usable codeml runs; CNN RMSE 0.052 and correlation
0.983; codeml RMSE 0.045 and correlation 0.988.

Paper link: simulated benchmark comparison.
