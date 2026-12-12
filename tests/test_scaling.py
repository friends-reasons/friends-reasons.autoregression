import numpy as np
import pandas as pd

from analysis.scaling import scaling_cuts, training_order


def make_rows():
    rows = []
    for dataset, n_sessions in (("friends", 30), ("mario", 10)):
        for session in range(n_sessions):
            for run in ("01", "02"):
                rows.append({"dataset": dataset, "session": f"ses-{session:03d}",
                             "task": dataset, "run": run, "duration_h": 0.2})
    return pd.DataFrame(rows)


def test_order_is_a_seeded_permutation_keeping_sessions_together():
    rows = make_rows()
    ordered = training_order(rows, seed=0)
    assert len(ordered) == len(rows)
    assert ordered.equals(training_order(rows, seed=0))
    assert not ordered.equals(training_order(rows, seed=1))
    keys = list(zip(ordered["dataset"], ordered["session"]))
    assert keys[0::2] == keys[1::2]
    assert list(ordered["run"][:2]) == ["01", "02"]


def test_mixed_order_is_stratified_by_dataset():
    ordered = training_order(make_rows(), seed=3)
    share = (ordered["dataset"].iloc[:40] == "mario").mean()
    assert 0.15 <= share <= 0.35


def test_cuts_are_nested_prefixes():
    cuts = scaling_cuts(np.full(20, 0.2), hours=[0.5, 1, 2, 100])
    assert cuts == [("0.5", 3), ("1", 5), ("2", 10), ("all", 20)]
