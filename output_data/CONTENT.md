# Output Data Contents

Once the pipeline has run, this folder contains the following.

- `folds/cneuromod_folds.tsv` — the fold table (`run-folds`), git-tracked. One row per run with a time series: `dataset`, `subject`, `session`, `task`, `run`, `duration_h`, `split_unit` (the stimulus or session that was assigned as a whole), `fold` (`train`, `val`, `test`, `ood`), `in_ubm_pretraining`. Durations come from the run tables.
- `folds/folds_summary.tsv` — hours per dataset and fold, all subjects together. Git-tracked.
- `statistics/{subject}/window-{NN}/` — sufficient statistics (`run-statistics`), one `.npz` each with `gram` (XᵀX), `cross` (XᵀY per horizon), `target_sq`, `target_sum`, `n_samples`:
  - `eval/{fold}_{dataset}.npz` — one per held-out fold and dataset;
  - `train/curve-{curve}_seed-{seed}/hours-{point}.npz` — the running sum at each scaling point;
  - `scaling_index.tsv` — per curve, seed and point: number of runs, hours and samples. Also the marker that the chunk is done.
- `scores/{subject}_window-{NN}_scores.tsv` — tidy table (`run-scores`): `subject`, `window`, `curve`, `seed`, `point`, `hours`, `model` (`all_parcels`, `own_past`), `fold`, `dataset`, `horizon`, `network`, `r2_mean`, `r2_median` (over the parcels of the network; `all` is every parcel). `dataset` is `all` for a fold pooled over datasets and `subset` for the training subset itself. Rows with `horizon = mean` and `network = all` are the overall score: the mean over all parcels and horizons.
- `scores/{subject}_window-{NN}_parcels.npz` — R² per parcel, arrays `(horizon, parcel)` named `curve|seed|point|model|fold`, for the pooled folds.
- `pooled/window-{NN}/curve-{curve}_seed-{seed}/` — encoders of the models that pool subjects (`run-pooled-scores`), one `.npz` per pooled scaling point:
  - `hours-{point}.npz` — `encoder` (inputs × largest rank; a smaller rank is its first columns) and `coefficients` (the pooled ridge, per horizon, float32);
  - `hours-{point}_joint-rank-{KKKK}.npz` — `encoder` refined jointly with the heads at that rank, and `validation_loss` per refinement step (`--joint` only).
- `scores/pooled_window-{NN}_scores.tsv` — tidy table of the pooled models (`run-pooled-scores`), one block per subject scored. Same columns as the per-subject tables, plus `subject_hours` (the subject's own share of `hours`, which is summed over subjects here) and `rank`. `model` is `pooled_ridge` (no rank), `shared_heads` (one row set per rank), `shared_heads_selected` (the rank with the best validation score), and with `--joint` `shared_heads_joint` and `shared_heads_joint_selected`.
- `scores/pooled_window-{NN}_parcels.npz` — R² per parcel, arrays `(horizon, parcel)` named `subject|curve|seed|point|model|fold`, for the pooled ridge and the selected ranks.
- `figures/figure_scaling/` — the scaling-curve figures per horizon and per network, the overall score of every model (`overall_*.png`), and tables of the last scaling point (`run-notebooks`).
- `slurm/` — `jobs.tsv`, `array.sh` and `logs/`, written by `invoke submit`.
- `smoke/` — the synthetic source and every output of `invoke run-smoke`, with the same layout.
- `local/` — outputs of runs given `--output-dir output_data/local` (a subset of parcels).
- `PROVENANCE.json` — what produced the current outputs. Written by `invoke run`, git-tracked.

Only the fold tables and `PROVENANCE.json` are tracked; everything else is ignored.
