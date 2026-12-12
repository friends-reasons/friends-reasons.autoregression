import numpy as np
import pandas as pd
import pytest

from analysis.folds import build_folds, draw_folds, read_run_tables, summarize_folds
from analysis.synthetic import write_synthetic_source

SETTINGS = {
    "seed": 0,
    "fractions": {"val": 0.1, "test": 0.1},
    "ood_datasets": ["ood"],
    "exclude_datasets": ["emotion-videos"],
    "stimulus_units": {"friends": {"field": "task", "pattern": r"^(s\d+e\d+)"}},
    "fixed_test_units": {"friends": []},
    "ubm_pretraining_datasets": ["mario"],
}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("source")
    _, run_tables = write_synthetic_source(root, "cneuromod2026", 1.49, n_parcels=3, n_volumes=20)
    return read_run_tables(run_tables, "cneuromod2026")


def test_every_run_has_exactly_one_fold(runs):
    table = build_folds(runs, SETTINGS)
    assert len(table) == len(runs)
    assert not table.duplicated(["dataset", "subject", "session", "task", "run"]).any()
    assert set(table["fold"]) == {"train", "val", "test", "ood"}


def test_no_stimulus_unit_spans_two_folds(runs):
    table = build_folds(runs, SETTINGS)
    friends = table[table["dataset"] == "friends"]
    assert set(friends["split_unit"]) == {f"s01e{episode:02d}" for episode in range(1, 9)}
    assert (friends.groupby("split_unit")["fold"].nunique() == 1).all()
    assert friends["subject"].nunique() == 2


def test_sessions_are_split_per_subject(runs):
    table = build_folds(runs, SETTINGS)
    mario = table[table["dataset"] == "mario"]
    assert (mario.groupby(["subject", "session"])["fold"].nunique() == 1).all()
    assert mario["in_ubm_pretraining"].all() and not table[table.dataset == "ood"][
        "in_ubm_pretraining"].any()


def test_ood_dataset_is_never_trained_on(runs):
    table = build_folds(runs, SETTINGS)
    assert set(table[table["dataset"] == "ood"]["fold"]) == {"ood"}


def test_fixed_test_units_are_respected(runs):
    settings = SETTINGS | {"fixed_test_units": {"friends": ["s01e03", "s01e07"]}}
    friends = build_folds(runs, settings).query("dataset == 'friends'")
    assert set(friends[friends["fold"] == "test"]["split_unit"]) == {"s01e03", "s01e07"}
    assert {"train", "val"} <= set(friends["fold"])


def test_table_is_reproducible(runs):
    pd.testing.assert_frame_equal(build_folds(runs, SETTINGS), build_folds(runs, SETTINGS))


def test_draw_folds_reaches_the_fractions_and_keeps_training_data():
    hours = {f"unit{index:02d}": 1.0 for index in range(50)}
    folds = draw_folds(hours, {"val": 0.1, "test": 0.1}, np.random.default_rng(0))
    counts = pd.Series(folds).value_counts()
    assert counts["test"] == 5 and counts["val"] == 5 and counts["train"] == 40
    assert set(draw_folds({"a": 1.0, "b": 1.0}, {"val": 0.1, "test": 0.1},
                          np.random.default_rng(0)).values()) == {"train"}
    three = draw_folds({"a": 1.0, "b": 1.0, "c": 1.0}, {"val": 0.5, "test": 0.5},
                       np.random.default_rng(0))
    assert sorted(three.values()) == ["test", "train", "val"]


def test_summary_totals(runs):
    table = build_folds(runs, SETTINGS)
    summary = summarize_folds(table).set_index("dataset")
    assert summary.loc["total", "total"] == pytest.approx(table["duration_h"].sum(), abs=0.02)
