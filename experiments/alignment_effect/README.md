# Alignment effect

Question: how much does alignment error alone change the recovered rho (codeml and CNN)?

Method: for each sampled rho (uniform 0.01-0.99, fixed reference tree and alpha), simulate one MSA with indels,
strip its gaps, realign with MAFFT FFT-NS-1, and estimate rho on the true and on the MAFFT alignment.
Also records the sum-of-pairs score (SOP) of the MAFFT alignment against the true one.

Needs: `pip install itaxotools-mafftpy`, codeml in `bins/`, the reference tree (`data/reference_tree.nwk`).

Command: `python experiments/alignment_effect/alignment_effect.py --n 100 --n-workers 4`

Output: `results/alignment_effect/alignment_effect.csv` (one row per sample: true_rho, sop,
codeml_true_aln, codeml_mafft, nn_true_aln, nn_mafft, ...); mean shifts and RMSE are printed at the end.
