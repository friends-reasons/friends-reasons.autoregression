# friends-reasons.autoregression

Autoregressive models of brain activity on the CNeuroMod fMRI time series, and their **scaling curves**: how well the signal is predicted 1 to 6 volumes ahead as the amount of training data grows. The setup follows Paugam et al. 2024 (doi:10.1162/imag_a_00228): per-subject models, R² per parcel.

The design, the decisions and the open points are in the [friends-reasons handbook](https://github.com/friends-reasons/friends-reasons.handbook) (decisions 0002 and 0003, and the page "Folds").

## Status (2026-12-12)

- Built: the fold table, the closed-form ridge (all-parcel and own-past) from sufficient statistics, the scores, the scaling-curve notebook, a Slurm launcher.
- Run so far: unit tests, the smoke test on synthetic data, and one local run on real data (sub-05, 100 of the 1134 parcels, windows 1, 2 and 5). No full-atlas run and no cluster run yet.
- Not started: GCNs (linear and non-linear), and the ridge on a pretrained embedding.
- The fold fractions, the seed, the scaling points and the window lengths in `invoke.yaml` are draft defaults, not decisions.

## Quick start

```bash
uv sync
uv run invoke run-smoke     # whole pipeline on synthetic data, about 10 seconds
uv run invoke fetch         # link the source data (see source_data/CONTENT.md)
uv run invoke run-folds     # build the fold table
uv run invoke run-statistics --subject 05 --window 1 --n-parcels 100 --output-dir output_data/local
uv run invoke run-scores --subject 05 --window 1 --n-parcels 100 --output-dir output_data/local
```

The last two lines are a run that fits a laptop: one subject, one window, 100 parcels evenly spaced over the atlas, written apart from the full outputs. Without `--n-parcels` and `--output-dir`, the same tasks model all 1134 parcels and write under `output_data/`.

`uv run invoke run` chains folds, statistics, scores and notebooks for every subject and window. That is a cluster-sized job; see "On a Slurm cluster".

## How it works

1. **Folds.** `run-folds` reads the run tables of `cneuromod.all.statistics` and gives each run with a time series a fold: `train`, `val`, `test` or `ood`. The rule is the `folds:` block of `invoke.yaml`.
2. **Statistics.** `run-statistics` reads the time series once. For each (subject, window) it writes the sufficient statistics (`XᵀX`, `XᵀY`, and the sums needed for R²) of each held-out fold and dataset, and of each scaling point of each training curve and seed. Statistics add across runs, so the sum over sessions gives exactly the ridge of the pooled data.
3. **Scores.** `run-scores` reads only those statistics. At each scaling point it fits two ridge models, chooses the penalty per parcel and horizon on the validation fold, and computes R² per parcel on every held-out fold and dataset.
   - *All-parcel ridge*: each parcel is predicted from the past of all parcels.
   - *Own-past ridge*: each parcel is predicted from its own past only.
4. **Figures.** `run-notebooks` executes `notebooks/figure_scaling.ipynb`: R² against training hours, per horizon, per network, for both models, on the test and the out-of-distribution folds.

A window of `k` means the `k` most recent volumes are the inputs. Horizons are 1 to 6 volumes (TR = 1.49 s). Two training curves are drawn: `friends` (Friends only) and `mixed` (all datasets, interleaved in proportion).

## On a Slurm cluster

```bash
uv run invoke submit --dry-run   # writes output_data/slurm/jobs.tsv and array.sh
uv run invoke submit             # also calls sbatch
```

One array element per (subject, window) runs `run-statistics` then `run-scores`. Set `account` (and the resources) in the `slurm:` block of `invoke.yaml` first: nothing is submitted while `account` is empty. The time series must already be on the cluster (`invoke fetch`).

Disk use is large. One statistics file holds `XᵀX` and `XᵀY` for six horizons: about 72 MB at window 1 and 1.65 GB at window 10 with all 1134 parcels. There is one file per scaling point, curve and seed, plus one per held-out fold and dataset: 69 files for sub-05, so about 5 GB at window 1 and 114 GB at window 10 for that subject. Check the scratch quota before submitting the long windows.

## Checks

```bash
uv run pytest            # unit tests, including equality with scikit-learn's Ridge and r2_score
uv run invoke run-smoke  # does the pipeline run end to end
uv run invoke verify     # do code, config, data and docs still agree
uv run ruff check .      # linter
```

## Task overview

| Task | What it does |
|---|---|
| `fetch` | Retrieve all source data and record it in `source_data/MANIFEST.json` |
| `fetch-cneuromod` | Link or clone the `cneuromod.all` superdataset (tree only) |
| `fetch-run-tables` | Link or clone `cneuromod.all.statistics` (run tables) |
| `fetch-timeseries` | Retrieve the parcelled time series (`--dataset`, `--subject`) |
| `fetch-parcel-networks` | Link the parcel to network table |
| `run` | Full pipeline: folds, statistics, scores, notebooks (`--force` cleans first) |
| `run-folds` | Build the fold table |
| `run-statistics` | Write the sufficient statistics (`--subject`, `--window`, `--n-parcels`, `--output-dir`) |
| `run-scores` | Fit and score the ridge models from the statistics (same options) |
| `run-notebooks` | Draw the scaling curves |
| `run-smoke` | Whole pipeline on a small synthetic dataset |
| `submit` | Write a Slurm array and submit it (`--dry-run` to only write it) |
| `verify` | Check that code, config, data and docs agree |
| `clean` | Remove all computed outputs |
| `clean-folds`, `clean-statistics`, `clean-scores`, `clean-figures`, `clean-smoke` | Remove the outputs of one step |
| `clean-source` | Remove all source data links |
| `clean-cneuromod`, `clean-run-tables`, `clean-parcel-networks` | Remove one source data link |

Every step skips work whose output already exists. To redo a step, call its `clean-` task first, or use `invoke run --force`.

## Folder structure

| Path | Content |
|---|---|
| `invoke.yaml` | Paths, data sources, and the fold, model, scaling, smoke and Slurm settings |
| `tasks.py` | The tasks listed above |
| `analysis/` | The computation: `folds.py`, `windows.py`, `sufficient_stats.py`, `ridge.py`, `scores.py`, `scaling.py`, `pipeline.py`, `timeseries_reader.py`, `timeseries_layout.py`, `synthetic.py` |
| `notebooks/` | `figure_scaling.ipynb` |
| `slurm/` | `job_template.sh`, the array script template |
| `tests/` | Unit tests |
| `source_data/` | Inputs; see `source_data/CONTENT.md` |
| `output_data/` | Outputs; see `output_data/CONTENT.md` |

## License

Code: MIT (see `LICENSE`). The CNeuroMod data are under a data-use agreement and are not part of this repository.
