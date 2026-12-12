import h5py
import numpy as np

from analysis.timeseries_reader import (
    list_entities,
    parse_run_key,
    run_identity,
    standardize_run,
    timeseries_file,
)


def test_parse_run_key_with_and_without_run():
    assert parse_run_key("ses-001/ses-001_task-mario_run-1_timeseries")["run"] == "1"
    entity = parse_run_key("ses-001/ses-001_task-s01e02a_timeseries")
    assert entity["run"] is None and entity["task"] == "s01e02a"


def test_run_identity_matches_run_table_and_h5_spellings():
    assert run_identity("ses-001", "mario", "01") == run_identity("001", "mario", "1")
    assert run_identity("ses-001", "s01e02a", "") == run_identity("001", "s01e02a", None)
    assert run_identity("ses-001", "mario", "01") != run_identity("ses-002", "mario", "01")


def test_standardize_run_zeroes_invalid_parcels():
    rng = np.random.default_rng(0)
    array = rng.normal(5.0, 3.0, size=(100, 3)).astype(np.float32)
    array[:, 1] = 2.0
    standardized, invalid = standardize_run(array)
    assert list(invalid) == [False, True, False]
    assert (standardized[:, 1] == 0).all()
    np.testing.assert_allclose(standardized[:, [0, 2]].mean(axis=0), 0, atol=1e-9)
    np.testing.assert_allclose(standardized[:, [0, 2]].std(axis=0, ddof=1), 1, atol=1e-9)


def test_timeseries_file_and_entities(tmp_path):
    folder = tmp_path / "mario" / "timeseries" / "timeseries" / "atlas" / "sub-01"
    folder.mkdir(parents=True)
    assert timeseries_file(tmp_path, "mario", "sub-01", "atlas") is None
    with h5py.File(folder / "sub-01_task-mario_timeseries.h5", "w") as handle:
        handle["ses-001/ses-001_task-mario_run-1_timeseries"] = np.zeros((4, 2))
    path = timeseries_file(tmp_path, "mario", "sub-01", "atlas")
    assert [entity["task"] for entity in list_entities(path)] == ["mario"]
