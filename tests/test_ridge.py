"""The statistics route gives the same models and scores as scikit-learn."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

from analysis.ridge import FullRidge, OwnPastRidge
from analysis.scores import FullScorer, OwnPastScorer, select_alphas
from analysis.sufficient_stats import Statistics, total
from analysis.windows import lag_columns, lagged_design

WINDOW, HORIZONS, PARCELS = 3, 4, 5


def make_runs(seed, n_runs=4, n_volumes=60):
    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(n_runs):
        run = np.cumsum(rng.standard_normal((n_volumes, PARCELS)), axis=0) * 0.2
        runs.append(run + rng.standard_normal((n_volumes, PARCELS)))
    return runs


def pooled(runs):
    designs = [lagged_design(run, WINDOW, HORIZONS) for run in runs]
    return (np.concatenate([inputs for inputs, _ in designs]),
            np.concatenate([targets for _, targets in designs], axis=1))


def statistics_of(runs):
    return total([Statistics.from_run(run, WINDOW, HORIZONS) for run in runs])


def test_summed_statistics_equal_pooled_statistics():
    runs = make_runs(0)
    inputs, targets = pooled(runs)
    stats = statistics_of(runs)
    assert stats.n_samples == inputs.shape[0]
    np.testing.assert_allclose(stats.gram, inputs.T @ inputs)
    for horizon in range(HORIZONS):
        np.testing.assert_allclose(stats.cross[horizon], inputs.T @ targets[horizon])
    np.testing.assert_allclose(stats.target_sq, (targets ** 2).sum(axis=1))
    np.testing.assert_allclose(stats.target_sum, targets.sum(axis=1))


@pytest.mark.parametrize("alpha", [0.001, 0.5])
def test_full_ridge_equals_sklearn(alpha):
    train_runs, test_runs = make_runs(1), make_runs(2)
    inputs, targets = pooled(train_runs)
    test_inputs, test_targets = pooled(test_runs)
    train, test = statistics_of(train_runs), statistics_of(test_runs)
    model = FullRidge(train)
    coefficients = model.coefficients(alpha)
    r2 = FullScorer(model, test).r2(model.rotated_coefficients(alpha))
    for horizon in range(HORIZONS):
        reference = Ridge(alpha=alpha * train.n_samples, fit_intercept=False)
        reference.fit(inputs, targets[horizon])
        np.testing.assert_allclose(coefficients[horizon], reference.coef_.T, atol=1e-8)
        expected = r2_score(test_targets[horizon], reference.predict(test_inputs),
                            multioutput="raw_values")
        np.testing.assert_allclose(r2[horizon], expected, atol=1e-8)


def test_own_past_ridge_equals_sklearn():
    alpha = 0.01
    train_runs, test_runs = make_runs(3), make_runs(4)
    inputs, targets = pooled(train_runs)
    test_inputs, test_targets = pooled(test_runs)
    train, test = statistics_of(train_runs), statistics_of(test_runs)
    model = OwnPastRidge(train)
    coefficients = model.coefficients(alpha)
    r2 = OwnPastScorer(test).r2(coefficients)
    columns = lag_columns(PARCELS, WINDOW)
    for horizon in range(HORIZONS):
        for parcel in range(PARCELS):
            reference = Ridge(alpha=alpha * train.n_samples, fit_intercept=False)
            reference.fit(inputs[:, columns[parcel]], targets[horizon][:, parcel])
            np.testing.assert_allclose(coefficients[horizon, parcel], reference.coef_, atol=1e-8)
            expected = r2_score(test_targets[horizon][:, parcel],
                                reference.predict(test_inputs[:, columns[parcel]]))
            np.testing.assert_allclose(r2[horizon, parcel], expected, atol=1e-8)


def test_per_target_alphas_match_scalar_solutions():
    train = statistics_of(make_runs(5))
    model = FullRidge(train)
    alphas = np.where(np.arange(HORIZONS * PARCELS).reshape(HORIZONS, PARCELS) % 2, 0.1, 10.0)
    mixed = model.coefficients(alphas)
    for alpha in (0.1, 10.0):
        chosen = alphas == alpha
        scalar = model.coefficients(alpha)
        for horizon, parcel in zip(*np.nonzero(chosen)):
            np.testing.assert_allclose(mixed[horizon, :, parcel], scalar[horizon, :, parcel])


def test_select_alphas_takes_lowest_error():
    sse = np.array([[[3.0, 1.0]], [[2.0, 5.0]]])
    np.testing.assert_array_equal(select_alphas(sse, [0.1, 10.0]), [[10.0, 0.1]])


def test_save_and_load_round_trip(tmp_path):
    stats = statistics_of(make_runs(6))
    stats.save(tmp_path / "nested" / "stats.npz")
    loaded = Statistics.load(tmp_path / "nested" / "stats.npz")
    np.testing.assert_array_equal(loaded.gram, stats.gram)
    np.testing.assert_array_equal(loaded.cross, stats.cross)
    assert loaded.n_samples == stats.n_samples
    np.testing.assert_array_equal(stats.parcel_covariance(), stats.gram[:PARCELS, :PARCELS])
