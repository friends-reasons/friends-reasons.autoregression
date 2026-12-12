"""R² per parcel, computed from the statistics of the scored runs.

For one target with coefficients `b`, the squared error over a set of runs is

    SSE = YᵀY − 2·bᵀ(XᵀY) + bᵀ(XᵀX)b

so a model is scored on a fold without reading that fold's samples again.
R² uses the total sum of squares around the mean of the scored targets, which
is what `sklearn.metrics.r2_score` does.
"""

import numpy as np

from analysis.ridge import FullRidge, OwnPastRidge, own_past_blocks


def r2_from_sse(sse, statistics):
    """R² (H, P); NaN where the target has no variance or no sample."""
    if statistics.n_samples == 0:
        return np.full(sse.shape, np.nan)
    total = statistics.target_sq - statistics.target_sum ** 2 / statistics.n_samples
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 0, 1.0 - sse / total, np.nan)


def sse_on_inputs(statistics, coefficients):
    """Squared error (H, P) of coefficients on the inputs (H, F, P), no eigenbasis."""
    linear = (coefficients * statistics.cross).sum(axis=1)
    quadratic = np.stack([(one * (statistics.gram @ one)).sum(axis=0) for one in coefficients])
    return statistics.target_sq - 2.0 * linear + quadratic


class FullScorer:
    """Scores all-parcel models on one set of runs, in the model's eigenbasis."""

    def __init__(self, model, statistics):
        self.statistics = statistics
        self.gram = model.rotate_gram(statistics.gram)
        self.cross = model.rotate_cross(statistics.cross)

    def sse(self, rotated_coefficients):
        """Squared error (H, P) of coefficients given in the eigenbasis (H, F, P)."""
        linear = (rotated_coefficients * self.cross).sum(axis=1)
        quadratic = np.stack([
            (coefficients * (self.gram @ coefficients)).sum(axis=0)
            for coefficients in rotated_coefficients
        ])
        return self.statistics.target_sq - 2.0 * linear + quadratic

    def r2(self, rotated_coefficients):
        return r2_from_sse(self.sse(rotated_coefficients), self.statistics)


class OwnPastScorer:
    """Scores own-past models on one set of runs."""

    def __init__(self, statistics):
        self.statistics = statistics
        self.gram, self.cross = own_past_blocks(statistics)

    def sse(self, coefficients):
        """Squared error (H, P) of coefficients (H, P, K)."""
        linear = (coefficients * self.cross).sum(axis=2)
        quadratic = np.einsum("hpk,pkj,hpj->hp", coefficients, self.gram, coefficients)
        return self.statistics.target_sq - 2.0 * linear + quadratic

    def r2(self, coefficients):
        return r2_from_sse(self.sse(coefficients), self.statistics)


def select_alphas(sse_per_alpha, alphas):
    """Per-target penalty with the lowest validation error.

    `sse_per_alpha` is (A, H, P); returns the chosen penalties (H, P).
    """
    best = np.argmin(sse_per_alpha, axis=0)
    return np.asarray(alphas, dtype=np.float64)[best]


def choose_alphas(solve, scorer, alphas, shape):
    """Penalty (H, P) chosen on a validation scorer; the median penalty without one."""
    if scorer is None or scorer.statistics.n_samples == 0:
        return np.full(shape, float(np.median(alphas)))
    return select_alphas(np.stack([scorer.sse(solve(alpha)) for alpha in alphas]), alphas)


def fit_and_score(model_name, train, units, alphas):
    """Fit one ridge (`all_parcels` or `own_past`) and score it.

    `units` maps `(fold, dataset)` to statistics; the penalty is chosen per
    target on `("val", "all")`. Returns `{"r2": {unit: (H, P)}, "alpha": (H, P)}`,
    with the training subset scored as `("train", "subset")`.
    """
    full = model_name == "all_parcels"
    model = FullRidge(train) if full else OwnPastRidge(train)
    solve = model.rotated_coefficients if full else model.coefficients
    make = (lambda stats: FullScorer(model, stats)) if full else OwnPastScorer
    validation = units.get(("val", "all"))
    chosen = choose_alphas(solve, make(validation) if validation is not None else None,
                           alphas, train.target_sq.shape)
    coefficients = solve(chosen)
    scores = {("train", "subset"): make(train).r2(coefficients)}
    for unit, stats in units.items():
        scores[unit] = make(stats).r2(coefficients)
    return {"r2": scores, "alpha": chosen}
