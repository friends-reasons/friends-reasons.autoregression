"""The two steps of the ridge scaling analysis, for one subject and one window.

1. `compute_statistics` reads the runs once and writes sufficient statistics:
   one file per held-out (fold, dataset), and one cumulative file per scaling
   point of each (curve, seed).
2. `solve_and_score` reads those files only. For each scaling point it fits the
   two ridge models, chooses the penalty per target on the validation fold, and
   scores every held-out (fold, dataset).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from analysis import timeseries_reader as reader
from analysis.scaling import scaling_cuts, training_order
from analysis.scores import fit_and_score
from analysis.sufficient_stats import Statistics, total

HELD_OUT_FOLDS = ("val", "test", "ood")


class RunLoader:
    """Loads standardized runs of one subject, optionally a subset of parcels."""

    def __init__(self, cneuromod_root, parcellation, subject, parcels=None):
        self.root, self.parcellation, self.subject = cneuromod_root, parcellation, subject
        self.parcels = parcels
        self._keys = {}

    def _dataset_keys(self, dataset):
        if dataset not in self._keys:
            path = reader.timeseries_file(self.root, dataset, self.subject, self.parcellation)
            keys = {}
            if path is not None:
                sessionless = {}
                for entity in reader.list_entities(path):
                    identity = reader.run_identity(entity["session"], entity["task"], entity["run"])
                    keys[identity] = entity["key"]
                    sessionless.setdefault((None,) + identity[1:], []).append(entity["key"])
                # Some run tables carry no session (harrypotter) while the h5 keys
                # do: such a row matches when one stored run has its task and run.
                for identity, matches in sessionless.items():
                    if len(matches) == 1:
                        keys.setdefault(identity, matches[0])
            self._keys[dataset] = (path, keys)
        return self._keys[dataset]

    def load(self, row):
        """Standardized `(volumes, parcels)` array of one fold-table row, or None."""
        path, keys = self._dataset_keys(row["dataset"])
        key = keys.get(reader.run_identity(row["session"], row["task"], row["run"]))
        if key is None:
            return None
        array = reader.load_run(path, key)
        if self.parcels is not None:
            array = array[:, self.parcels]
        return reader.standardize_run(array)[0]


def subject_dir(output_dir, subject, window):
    return Path(output_dir) / "statistics" / subject / f"window-{window:02d}"


def curve_rows(train_rows, datasets):
    """Training runs of one curve: `datasets` is a list, or "all"."""
    if datasets == "all":
        return train_rows
    return train_rows[train_rows["dataset"].isin(datasets)]


def _accumulate(rows, loader, window, n_horizons, n_parcels):
    """Sum of the statistics of `rows`; also returns how many runs were missing."""
    stats, missing = Statistics.zeros(n_parcels, window, n_horizons), 0
    for _, row in rows.iterrows():
        run = loader.load(row)
        if run is None:
            missing += 1
            continue
        stats.add(Statistics.from_run(run, window, n_horizons))
    return stats, missing


def compute_statistics(folds, loader, subject, window, settings, output_dir, n_parcels):
    """Write the statistics of one subject and window. Returns the scaling index."""
    rows = folds[folds["subject"] == subject]
    target = subject_dir(output_dir, subject, window)
    n_horizons = settings["n_horizons"]
    missing = 0
    for fold in HELD_OUT_FOLDS:
        for dataset, group in rows[rows["fold"] == fold].groupby("dataset"):
            stats, skipped = _accumulate(group, loader, window, n_horizons, n_parcels)
            missing += skipped
            stats.save(target / "eval" / f"{fold}_{dataset}.npz")
    print(f"   {subject} window {window}: held-out folds written", flush=True)
    index = []
    train_rows = rows[rows["fold"] == "train"]
    for curve, datasets in settings["curves"].items():
        selected = curve_rows(train_rows, datasets)
        if selected.empty:
            continue
        for seed in settings["seeds"]:
            ordered = training_order(selected, seed)
            cuts = scaling_cuts(ordered["duration_h"], settings["hours"])
            running, done = Statistics.zeros(n_parcels, window, n_horizons), 0
            folder = target / "train" / f"curve-{curve}_seed-{seed}"
            for label, n_runs in cuts:
                stats, skipped = _accumulate(ordered.iloc[done:n_runs], loader, window,
                                             n_horizons, n_parcels)
                missing += skipped
                running.add(stats)
                done = n_runs
                running.save(folder / f"hours-{label}.npz")
                index.append({"curve": curve, "seed": seed, "point": label, "n_runs": n_runs,
                              "hours": ordered["duration_h"].iloc[:n_runs].sum(),
                              "n_samples": running.n_samples})
            print(f"   {subject} window {window}: curve {curve}, seed {seed}: "
                  f"{len(cuts)} scaling point(s) written", flush=True)
    index = pd.DataFrame(index)
    index.to_csv(target / "scaling_index.tsv", sep="\t", index=False)
    if missing:
        print(f"⚠️  {subject} window {window}: {missing} run(s) of the fold table "
              "had no time series on disk and were skipped.")
    return index


def load_fold(target, fold, curve_datasets):
    """Sum of one held-out fold over the datasets of a curve, or None if empty."""
    members = [Statistics.load(path) for path in sorted((target / "eval").glob(f"{fold}_*.npz"))
               if curve_datasets == "all" or path.stem.split("_", 1)[1] in curve_datasets]
    return total(members) if members else None


def load_eval(target, curve_datasets):
    """Held-out statistics, per (fold, dataset) and summed per fold as (fold, "all").

    The sums cover the datasets of the curve for `val` (the penalty of a curve
    is chosen on its own datasets) and every dataset for `test`.
    """
    units = {}
    for path in sorted((target / "eval").glob("*.npz")):
        fold, dataset = path.stem.split("_", 1)
        units[(fold, dataset)] = Statistics.load(path)
    for fold in ("val", "test"):
        members = [stats for (unit_fold, dataset), stats in units.items()
                   if unit_fold == fold and (fold == "test" or curve_datasets == "all"
                                             or dataset in curve_datasets)]
        if members:
            units[(fold, "all")] = total(members)
    return units


def _score_point(train, units, alphas):
    """R² (H, P) of both models on the training subset and on every unit."""
    return {name: fit_and_score(name, train, units, alphas)
            for name in ("all_parcels", "own_past")}


def summary_rows(results, networks, context):
    """Mean R² per network (and over all parcels) for one scaling point.

    One more row per model, fold and dataset is the overall score: `network`
    is `all` and `horizon` is `mean`, the mean over all parcels and horizons.
    """
    groups = {"all": np.ones(len(networks), dtype=bool)}
    groups.update({name: networks == name for name in pd.unique(networks)})
    rows = []
    for model, result in results.items():
        for (fold, dataset), r2 in result["r2"].items():
            if np.isfinite(r2).any():
                rows.append({**context, "model": model, "fold": fold, "dataset": dataset,
                             "horizon": "mean", "network": "all",
                             "r2_mean": float(np.nanmean(r2)),
                             "r2_median": float(np.nanmedian(r2))})
            for horizon in range(r2.shape[0]):
                for network, mask in groups.items():
                    values = r2[horizon, mask]
                    if np.isfinite(values).any():
                        rows.append({**context, "model": model, "fold": fold, "dataset": dataset,
                                     "horizon": horizon + 1, "network": network,
                                     "r2_mean": float(np.nanmean(values)),
                                     "r2_median": float(np.nanmedian(values))})
    return rows


def solve_and_score(subject, window, settings, output_dir, networks):
    """Fit and score every scaling point of one subject and window.

    Returns `(summary, parcel_scores)`: a tidy table of mean R² per network, and
    a dict of per-parcel R² arrays for the pooled units.
    """
    target = subject_dir(output_dir, subject, window)
    index = pd.read_csv(target / "scaling_index.tsv", sep="\t", dtype={"point": str})
    rows, parcel_scores = [], {}
    for curve, group in index.groupby("curve", sort=False):
        units = load_eval(target, settings["curves"][curve])
        for _, point in group.iterrows():
            folder = target / "train" / f"curve-{curve}_seed-{point['seed']}"
            train = Statistics.load(folder / f"hours-{point['point']}.npz")
            results = _score_point(train, units, settings["alphas"])
            context = {"subject": subject, "window": window, "curve": curve,
                       "seed": int(point["seed"]), "point": point["point"],
                       "hours": float(point["hours"])}
            rows.extend(summary_rows(results, networks, context))
            for model, result in results.items():
                for (fold, dataset), r2 in result["r2"].items():
                    if dataset in ("all", "subset", "ood"):
                        name = f"{curve}|{point['seed']}|{point['point']}|{model}|{fold}"
                        parcel_scores[name] = r2.astype(np.float32)
    return pd.DataFrame(rows), parcel_scores
