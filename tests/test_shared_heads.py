"""The pooled two-stage model: its limiting cases, and a direct fit on the samples."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import r2_score

from analysis.pooled_pipeline import score_point
from analysis.scores import fit_and_score, r2_from_sse, sse_on_inputs
from analysis.shared_heads import (
    fit_encoder,
    leading,
    pooling_plan,
    project,
    select_rank,
    top_right_singular_vectors,
)
from analysis.sufficient_stats import Statistics, total
from analysis.windows import lagged_design

WINDOW, HORIZONS, PARCELS = 2, 3, 6
FEATURES = WINDOW * PARCELS
ALPHAS = [0.001, 0.1, 10.0]


def make_subject(seed, n_runs=6, n_volumes=70):
    """Runs of one subject: a shared autoregressive part and a subject-specific one."""
    shared = np.random.default_rng(0).standard_normal((PARCELS, PARCELS))
    rng = np.random.default_rng(seed)
    own = rng.standard_normal((PARCELS, PARCELS))
    transition = 0.5 * np.eye(PARCELS) + 0.05 * shared + 0.03 * own
    runs = []
    for _ in range(n_runs):
        run, state = np.zeros((n_volumes, PARCELS)), rng.standard_normal(PARCELS)
        for volume in range(n_volumes):
            state = transition @ state + rng.standard_normal(PARCELS)
            run[volume] = state
        runs.append(run)
    return runs


def statistics_of(runs):
    return total([Statistics.from_run(run, WINDOW, HORIZONS) for run in runs])


def samples_of(runs):
    designs = [lagged_design(run, WINDOW, HORIZONS) for run in runs]
    return (np.concatenate([inputs for inputs, _ in designs]),
            np.concatenate([targets for _, targets in designs], axis=1))


@pytest.fixture(scope="module")
def subjects():
    """Per subject: training, validation and test runs."""
    return {name: {"train": runs[:4], "val": runs[4:5], "test": runs[5:]}
            for name, runs in (("sub-01", make_subject(1)), ("sub-02", make_subject(2)))}


def units_of(subject):
    return {("val", "all"): statistics_of(subject["val"]),
            ("test", "all"): statistics_of(subject["test"])}


def pooled(subjects, fold):
    return total([statistics_of(subject[fold]) for subject in subjects.values()])


def test_identity_encoder_is_the_per_subject_ridge(subjects):
    subject = subjects["sub-01"]
    train, units = statistics_of(subject["train"]), units_of(subject)
    direct = fit_and_score("all_parcels", train, units, ALPHAS)
    identity = np.eye(FEATURES)
    through = fit_and_score("all_parcels", project(train, identity),
                            {unit: project(stats, identity) for unit, stats in units.items()},
                            ALPHAS)
    np.testing.assert_array_equal(direct["alpha"], through["alpha"])
    for unit in direct["r2"]:
        np.testing.assert_allclose(direct["r2"][unit], through["r2"][unit])


def test_pooled_ridge_is_a_ridge_on_the_concatenated_subjects(subjects):
    train, validation = pooled(subjects, "train"), pooled(subjects, "val")
    _, coefficients = fit_encoder(train, validation, [0.1], FEATURES)
    inputs, targets = samples_of([run for subject in subjects.values()
                                  for run in subject["train"]])
    penalty = 0.1 * inputs.shape[0] * np.eye(FEATURES)
    for horizon in range(HORIZONS):
        expected = np.linalg.solve(inputs.T @ inputs + penalty, inputs.T @ targets[horizon])
        np.testing.assert_allclose(coefficients[horizon], expected, atol=1e-10)


def test_encoder_is_whitened_nested_and_ordered(subjects):
    train = pooled(subjects, "train")
    encoder, _ = fit_encoder(train, pooled(subjects, "val"), ALPHAS, FEATURES)
    assert encoder.shape == (FEATURES, FEATURES)
    np.testing.assert_allclose(encoder.T @ train.gram @ encoder / train.n_samples,
                               np.eye(FEATURES), atol=1e-8)
    smaller, _ = fit_encoder(train, pooled(subjects, "val"), ALPHAS, 4)
    np.testing.assert_allclose(np.abs(smaller), np.abs(encoder[:, :4]), atol=1e-8)


def test_singular_vectors_match_numpy_both_ways():
    rng = np.random.default_rng(3)
    for shape in ((5, 9), (9, 5)):
        matrix = rng.standard_normal(shape)
        right, singular = top_right_singular_vectors(matrix, 3)
        _, expected_values, expected_vectors = np.linalg.svd(matrix)
        np.testing.assert_allclose(singular, expected_values[:3])
        np.testing.assert_allclose(np.abs(right.T @ expected_vectors[:3].T), np.eye(3), atol=1e-8)


def test_heads_equal_a_direct_fit_of_x_w_h(subjects):
    """R² from projected statistics equals a ridge fitted on the encoded samples."""
    rank, alpha = 4, 0.1
    encoder, _ = fit_encoder(pooled(subjects, "train"), pooled(subjects, "val"), ALPHAS, rank)
    for subject in subjects.values():
        train = project(statistics_of(subject["train"]), encoder)
        test = project(statistics_of(subject["test"]), encoder)
        result = fit_and_score("all_parcels", train, {("test", "all"): test}, [alpha])
        inputs, targets = samples_of(subject["train"])
        encoded = inputs @ encoder
        test_inputs, test_targets = samples_of(subject["test"])
        for horizon in range(HORIZONS):
            head = np.linalg.solve(encoded.T @ encoded + alpha * len(encoded) * np.eye(rank),
                                   encoded.T @ targets[horizon])
            expected = r2_score(test_targets[horizon], test_inputs @ encoder @ head,
                                multioutput="raw_values")
            np.testing.assert_allclose(result["r2"][("test", "all")][horizon], expected,
                                       atol=1e-8)


def test_score_point_reports_every_model(subjects):
    encoder, coefficients = fit_encoder(pooled(subjects, "train"), pooled(subjects, "val"),
                                        ALPHAS, 8)
    subject = subjects["sub-02"]
    train, units = statistics_of(subject["train"]), units_of(subject)
    named = score_point(train, units, {"encoder": encoder, "coefficients": coefficients},
                        ALPHAS, ranks=[2, 4, 8, 64])
    assert {key for key in named if key[0] == "shared_heads"} == {
        ("shared_heads", 2), ("shared_heads", 4), ("shared_heads", 8)}
    selected = [rank for model, rank in named if model == "shared_heads_selected"]
    by_rank = {rank: named[("shared_heads", rank)] for rank in (2, 4, 8)}
    assert selected == [select_rank(by_rank)]
    test = units[("test", "all")]
    expected = r2_from_sse(sse_on_inputs(test, coefficients), test)
    np.testing.assert_allclose(named[("pooled_ridge", None)]["r2"][("test", "all")], expected)
    # The signal is predictable: a shared encoder with subject heads recovers it.
    assert np.nanmean(named[("shared_heads", 8)]["r2"][("test", "all")][0]) > 0.1
    full = leading(project(train, encoder), 8)
    assert full.gram.shape == (8, 8) and full.cross.shape == (HORIZONS, 8, PARCELS)


def test_pooling_plan_falls_back_to_all():
    index = pd.DataFrame({
        "subject": ["sub-01"] * 3 + ["sub-02"] * 2, "curve": "mixed", "seed": 0,
        "point": ["1", "2", "all", "1", "all"], "hours": [1.0, 2.0, 3.0, 1.1, 1.5],
    })
    plan = {point["point"]: point for point in pooling_plan(index)}
    assert list(plan) == ["1", "2", "all"]
    assert plan["2"]["members"] == {"sub-01": ("2", 2.0), "sub-02": ("all", 1.5)}
    assert plan["1"]["hours"] == pytest.approx(2.1)
    assert plan["all"]["hours"] == pytest.approx(4.5)
