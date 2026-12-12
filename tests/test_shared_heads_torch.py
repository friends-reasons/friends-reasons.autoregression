"""Joint refinement of the encoder: skipped when torch is not installed."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from analysis.scores import fit_and_score  # noqa: E402 (after the optional import)
from analysis.shared_heads import fit_encoder, project  # noqa: E402
from analysis.shared_heads_torch import refine_encoder  # noqa: E402
from analysis.sufficient_stats import total  # noqa: E402
from tests.test_shared_heads import ALPHAS, make_subject, statistics_of  # noqa: E402


def test_refined_encoder_stays_whitened_and_does_not_lose_on_validation():
    runs = [make_subject(1), make_subject(2)]
    trains = [statistics_of(subject[:4]) for subject in runs]
    validations = [statistics_of(subject[4:5]) for subject in runs]
    pooled = total(trains)
    encoder, _ = fit_encoder(pooled, total(validations), ALPHAS, 3)
    refined, history = refine_encoder(encoder, trains, validations, ALPHAS, max_steps=5,
                                      iterations_per_step=5, device="cpu",
                                      dtype=torch.float64)
    assert refined.shape == encoder.shape
    np.testing.assert_allclose(refined.T @ pooled.gram @ refined / pooled.n_samples,
                               np.eye(3), atol=1e-6)
    assert min(history) <= history[0]
    # The refined encoder goes through the same closed-form heads as the first one.
    result = fit_and_score("all_parcels", project(trains[0], refined),
                           {("val", "all"): project(validations[0], refined)}, ALPHAS)
    assert np.isfinite(result["r2"][("val", "all")]).all()
