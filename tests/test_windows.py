import numpy as np

from analysis.windows import lagged_design, n_samples


def test_inputs_and_targets_are_the_right_volumes():
    run = np.arange(20, dtype=float)[:, None] * np.array([1.0, 100.0])
    inputs, targets = lagged_design(run, window=3, n_horizons=2)
    assert inputs.shape == (n_samples(20, 3, 2), 6) == (16, 6)
    # First sample is anchored at volume 2: inputs are volumes 2, 1, 0.
    np.testing.assert_array_equal(inputs[0], [2, 200, 1, 100, 0, 0])
    np.testing.assert_array_equal(targets[:, 0, 0], [3, 4])
    # Last sample is anchored at volume 17: the last target is the last volume.
    np.testing.assert_array_equal(inputs[-1, :2], [17, 1700])
    np.testing.assert_array_equal(targets[:, -1, 0], [18, 19])


def test_windows_never_cross_a_run():
    """Every value of a sample comes from one run, never from its neighbour."""
    first, second = np.full((12, 2), 1.0), np.full((9, 2), 2.0)
    for run, value in ((first, 1.0), (second, 2.0)):
        inputs, targets = lagged_design(run, window=4, n_horizons=3)
        assert (inputs == value).all() and (targets == value).all()
    total = sum(n_samples(len(run), 4, 3) for run in (first, second))
    assert total < n_samples(len(first) + len(second), 4, 3)


def test_short_run_gives_no_sample():
    assert lagged_design(np.zeros((5, 2)), window=3, n_horizons=3) == (None, None)
