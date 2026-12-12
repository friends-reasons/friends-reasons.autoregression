"""End to end on the synthetic source: statistics, then models and scores."""

import numpy as np
import pandas as pd

from analysis.folds import build_folds, read_run_tables
from analysis.pipeline import RunLoader, compute_statistics, solve_and_score, subject_dir
from analysis.sufficient_stats import Statistics
from analysis.synthetic import write_synthetic_source
from tests.test_folds import SETTINGS

MODEL = {"n_horizons": 3, "alphas": [0.001, 0.1, 10.0], "hours": [0.1, 0.2],
         "curves": {"friends": ["friends"], "mixed": "all"}, "seeds": [0]}


def test_statistics_then_scores(tmp_path):
    n_parcels = 6
    root, run_tables = write_synthetic_source(tmp_path / "source", "cneuromod2026", 1.49,
                                              n_parcels=n_parcels, n_volumes=80)
    folds = build_folds(read_run_tables(run_tables, "cneuromod2026"), SETTINGS)
    loader = RunLoader(root, "cneuromod2026", "sub-01")
    index = compute_statistics(folds, loader, "sub-01", 2, MODEL, tmp_path, n_parcels)

    assert set(index["curve"]) == {"friends", "mixed"}
    for _, group in index.groupby("curve"):
        assert group["n_runs"].is_monotonic_increasing and group["point"].iloc[-1] == "all"
    # Subsets are nested: a larger point holds at least the samples of a smaller one.
    folder = subject_dir(tmp_path, "sub-01", 2) / "train" / "curve-friends_seed-0"
    small, large = (Statistics.load(folder / f"hours-{label}.npz") for label in ("0.1", "all"))
    assert small.n_samples < large.n_samples
    assert np.all(np.diag(large.gram) >= np.diag(small.gram))

    networks = np.array(["a"] * 3 + ["b"] * 3)
    summary, parcel_scores = solve_and_score("sub-01", 2, MODEL, tmp_path, networks)
    assert {"all_parcels", "own_past"} == set(summary["model"])
    assert {"train", "val", "test", "ood"} <= set(summary["fold"])
    assert {"all", "a", "b"} == set(summary["network"])
    assert all(value.shape == (3, n_parcels) for value in parcel_scores.values())

    last = summary.query("point == 'all' and network == 'all' and model == 'all_parcels' "
                         "and curve == 'mixed'")
    test = last.query("fold == 'test' and dataset == 'all'").set_index("horizon")["r2_mean"]
    # The synthetic signal is autoregressive: it is predictable, and less so further ahead.
    assert test[1] > 0.2 and test[1] > test[3]
    assert isinstance(summary, pd.DataFrame)


def test_missing_time_series_are_skipped(tmp_path):
    root, run_tables = write_synthetic_source(tmp_path / "source", "cneuromod2026", 1.49,
                                              n_parcels=4, n_volumes=40)
    folds = build_folds(read_run_tables(run_tables, "cneuromod2026"), SETTINGS)
    ghost = folds.iloc[[0]].assign(task="notthere")
    loader = RunLoader(root, "cneuromod2026", "sub-01")
    assert loader.load(ghost.iloc[0]) is None
    assert loader.load(folds[folds["subject"] == "sub-01"].iloc[0]).shape == (40, 4)


def test_row_without_session_matches_the_only_stored_run(tmp_path):
    root, run_tables = write_synthetic_source(tmp_path / "source", "cneuromod2026", 1.49,
                                              n_parcels=4, n_volumes=40)
    folds = build_folds(read_run_tables(run_tables, "cneuromod2026"), SETTINGS)
    loader = RunLoader(root, "cneuromod2026", "sub-01")
    friends = folds[(folds["subject"] == "sub-01") & (folds["dataset"] == "friends")].iloc[[0]]
    assert loader.load(friends.assign(session="").iloc[0]) is not None
    # mario has one run 01 per session: without a session the row is ambiguous.
    mario = folds[(folds["subject"] == "sub-01") & (folds["dataset"] == "mario")].iloc[[0]]
    assert loader.load(mario.assign(session="").iloc[0]) is None
