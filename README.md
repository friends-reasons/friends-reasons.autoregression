# friends-reasons.autoregression

Autoregressive models of brain activity on the CNeuroMod fMRI time series, and their **scaling curves**: how well the signal is predicted 1 to 6 volumes ahead as the amount of training data grows. The setup follows Paugam et al. 2024 (doi:10.1162/imag_a_00228): per-subject models, R² per parcel. A second set of models pools the subjects: a transform shared by all of them, then one head per subject.

The design, the decisions and the open points are in the [friends-reasons handbook](https://github.com/friends-reasons/friends-reasons.handbook) (decisions 0002, 0003 and 0005, and the page "Folds").

## Status (2026-12-12)

- Built: the fold table, the closed-form ridge (all-parcel and own-past) from sufficient statistics, the scores, the scaling-curve notebook, a Slurm launcher. Also the models that pool subjects: a pooled ridge, a shared encoder with subject heads in closed form, and its joint refinement in PyTorch.
- Run so far: unit tests, the smoke test on synthetic data, and one local run on real data (sub-05, 100 of the 1134 parcels, windows 1, 2 and 5). No full-atlas run and no cluster run yet. The pooled models have run on synthetic data only.
- Not started: GCNs (linear and non-linear), and the ridge on a pretrained embedding.
- The fold fractions, the seed, the scaling points, the window lengths and the `pooled:` block (ranks, joint refinement) in `invoke.yaml` are draft defaults, not decisions.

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

`uv run invoke run` chains folds, statistics, scores, pooled scores and notebooks for every subject and window. That is a cluster-sized job; see "On a Slurm cluster".

## How it works

1. **Folds.** `run-folds` reads the run tables of `cneuromod.all.statistics` and gives each run with a time series a fold: `train`, `val`, `test` or `ood`. The rule is the `folds:` block of `invoke.yaml`.
2. **Statistics.** `run-statistics` reads the time series once. For each (subject, window) it writes the sufficient statistics (`XᵀX`, `XᵀY`, and the sums needed for R²) of each held-out fold and dataset, and of each scaling point of each training curve and seed. Statistics add across runs, so the sum over sessions gives exactly the ridge of the pooled data.
3. **Scores.** `run-scores` reads only those statistics. At each scaling point it fits two ridge models, chooses the penalty per parcel and horizon on the validation fold, and computes R² per parcel on every held-out fold and dataset.
   - *All-parcel ridge*: each parcel is predicted from the past of all parcels.
   - *Own-past ridge*: each parcel is predicted from its own past only.
4. **Pooled scores.** `run-pooled-scores` also reads only statistics, of every subject. See "Pooling subjects" below.
5. **Figures.** `run-notebooks` executes `notebooks/figure_scaling.ipynb`: R² against training hours, per horizon, per network, for both per-subject models, on the test and the out-of-distribution folds. It also draws the overall score of every model, one curve per model.

Every score table also holds an **overall score** per model, scaling point, fold and dataset: the mean R² over all parcels and horizons. These rows have `network = all` and `horizon = mean`.

A window of `k` means the `k` most recent volumes are the inputs. Horizons are 1 to 6 volumes (TR = 1.49 s). Two training curves are drawn: `friends` (Friends only) and `mixed` (all datasets, interleaved in proportion).

## Pooling subjects

One subject has at most about 125 hours of training data. The pooled models go past that by using every subject. All subjects share the atlas, so their statistics add like those of sessions do.

- **Pooled points.** The pooled point `h` of a curve and seed is the sum of the point `h` of each subject, so it holds about 6 × `h` hours. A subject without that point gives its `all` point.
- **Pooled ridge.** One all-parcel ridge on the summed statistics, the same model for everyone. The penalty is chosen on the summed validation folds.
- **Shared encoder, subject heads.** The prediction is `X · W · H`. The encoder `W` (inputs × rank) is shared by all subjects and horizons. It holds the directions that carry most of the fitted values of the pooled ridge (a reduced-rank ridge), scaled to unit variance on the pooled training data. A head `H` is a ridge on the encoded inputs, fitted on one subject, with the penalty chosen on that subject's validation fold. One model per rank of `pooled.ranks`; `shared_heads_selected` is the rank with the best validation score, per subject and scaling point.
- **Joint refinement** (`--joint`, optional). The encoder and the heads are optimised together with L-BFGS in PyTorch, starting from the closed form and stopping on the validation loss. The loss is computed from the statistics, so no time series is read. It needs `uv sync --group torch`, and a GPU for the long windows.

The rank is the axis between the two limiting cases: with the identity as encoder the model is the per-subject ridge, and with no head it is the pooled ridge.

```bash
uv run invoke run-pooled-scores --window 1           # needs the statistics of at least 2 subjects
uv sync --group torch
uv run invoke clean-pooled-scores --tables-only      # keep the encoders, redo the table
uv run invoke run-pooled-scores --window 1 --joint
```

## On a Slurm cluster

```bash
uv run invoke submit --dry-run   # writes output_data/slurm/jobs.tsv and array.sh
uv run invoke submit             # also calls sbatch
```

One array element per (subject, window) runs `run-statistics` then `run-scores`. `run-pooled-scores` is not part of the array: run it once the statistics of all subjects are written. Set `account` (and the resources) in the `slurm:` block of `invoke.yaml` first: nothing is submitted while `account` is empty. The time series must already be on the cluster (`invoke fetch`).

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
| `run-pooled-scores` | Fit and score the models that pool subjects (`--window`, `--joint`, `--n-parcels`, `--output-dir`) |
| `run-notebooks` | Draw the scaling curves |
| `run-smoke` | Whole pipeline on a small synthetic dataset |
| `submit` | Write a Slurm array and submit it (`--dry-run` to only write it) |
| `verify` | Check that code, config, data and docs agree |
| `clean` | Remove all computed outputs |
| `clean-folds`, `clean-statistics`, `clean-scores`, `clean-pooled-scores`, `clean-figures`, `clean-smoke` | Remove the outputs of one step (`clean-pooled-scores --tables-only` keeps the encoders) |
| `clean-source` | Remove all source data links |
| `clean-cneuromod`, `clean-run-tables`, `clean-parcel-networks` | Remove one source data link |

Every step skips work whose output already exists. To redo a step, call its `clean-` task first, or use `invoke run --force`.

## Folder structure

| Path | Content |
|---|---|
| `invoke.yaml` | Paths, data sources, and the fold, model, scaling, pooled, smoke and Slurm settings |
| `tasks.py` | The tasks listed above |
| `analysis/` | The computation: `folds.py`, `windows.py`, `sufficient_stats.py`, `ridge.py`, `scores.py`, `scaling.py`, `pipeline.py`, `shared_heads.py`, `shared_heads_torch.py`, `pooled_pipeline.py`, `timeseries_reader.py`, `timeseries_layout.py`, `synthetic.py` |
| `notebooks/` | `figure_scaling.ipynb` |
| `slurm/` | `job_template.sh`, the array script template |
| `tests/` | Unit tests |
| `source_data/` | Inputs; see `source_data/CONTENT.md` |
| `output_data/` | Outputs; see `output_data/CONTENT.md` |

## License

Code: MIT (see `LICENSE`). The CNeuroMod data are under a data-use agreement and are not part of this repository.
