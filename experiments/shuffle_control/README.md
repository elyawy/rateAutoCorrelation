# Shuffle control

Question: does column shuffling eliminate the rho signal?

Inputs: current predictions (`results/real_data/results_real.csv`), alignment lengths
(`data/selected_msas.csv`), the real MSAs (`config.REAL_MSA_DIR`) and the trained model.

Command: `python experiments/shuffle_control/shuffle_control.py`

Method: for genes with low (<0.25), mid (0.45-0.55) and high (>0.75) predicted rho and at least 500 sites
(up to 500 per group), shuffle all alignment columns and rerun the model.

Output: `results/shuffle_control/shuffle_control.csv` (gene, group, pred_rho, shuffled_rho).

`results/shuffle_control/shuffle_control_amino.csv` is the earlier result from the old alpha-prior model
(script kept in `archive/empirical_analysis/3_shuffle_control.py`).
