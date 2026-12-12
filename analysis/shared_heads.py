"""A linear two-stage model fitted from sufficient statistics.

The prediction for subject `s` at horizon `h` is `X · W · H_s,h`:

- `W` (F, k), the encoder, is shared by all subjects and horizons;
- `H_s,h` (k, P), the head, belongs to one subject and one horizon.

Statistics add across subjects, since every subject uses the same atlas. The
encoder comes from a reduced-rank ridge on the summed statistics: fit the
all-parcel ridge on the pooled data, then keep the `k` directions that carry
most of its fitted values, over all horizons and targets. The columns are
ordered, so the encoder of a smaller rank is the first columns of a larger one.
They are scaled so that the encoded signal `X·W` has unit variance and no
correlation on the pooled training data.

A head is a ridge on the encoded inputs. Its statistics are projections of the
subject's own, `WᵀGW` and `WᵀC`, so the existing ridge and scores apply as is.
"""

import numpy as np
from scipy.linalg import eigh

from analysis.ridge import FullRidge
from analysis.scores import FullScorer, choose_alphas
from analysis.sufficient_stats import Statistics

RELATIVE_TOLERANCE = 1e-10


def pooling_plan(index):
    """Which scaling point each subject gives to each pooled point.

    `index` holds the scaling indices of the subjects, with a `subject` column.
    The pooled point `h` of a (curve, seed) sums the point `h` of every subject;
    a subject without that point gives its `all` point. Returns a list of dicts
    with `curve`, `seed`, `point`, `hours` (the pooled total), and `members`,
    a dict subject -> `(point, hours)`.
    """
    plan = []
    for (curve, seed), group in index.groupby(["curve", "seed"], sort=False):
        numeric = sorted({label for label in group["point"] if label != "all"}, key=float)
        by_subject = {subject: rows.set_index("point")["hours"]
                      for subject, rows in group.groupby("subject")}
        for label in [*numeric, "all"]:
            members = {}
            for subject, hours in by_subject.items():
                own = label if label in hours.index else "all"
                members[subject] = (own, float(hours[own]))
            plan.append({"curve": curve, "seed": int(seed), "point": label, "members": members,
                         "hours": sum(hours for _, hours in members.values())})
    return plan


def top_right_singular_vectors(matrix, rank):
    """The `rank` leading right singular vectors and singular values of `matrix`.

    Uses the eigenvectors of the smaller of `M·Mᵀ` and `Mᵀ·M`. A direction with
    a singular value of (numerically) zero is returned as a zero vector.
    """
    n_rows, n_columns = matrix.shape
    rank = min(rank, n_rows, n_columns)
    if n_rows <= n_columns:
        values, left = eigh(matrix @ matrix.T, subset_by_index=(n_rows - rank, n_rows - 1))
        singular = np.sqrt(np.clip(values[::-1], 0.0, None))
        keep = singular > RELATIVE_TOLERANCE * singular.max(initial=0.0)
        right = (matrix.T @ left[:, ::-1]) / np.where(keep, singular, np.inf)
    else:
        values, right = eigh(matrix.T @ matrix,
                             subset_by_index=(n_columns - rank, n_columns - 1))
        singular = np.sqrt(np.clip(values[::-1], 0.0, None))
        keep = singular > RELATIVE_TOLERANCE * singular.max(initial=0.0)
        right = right[:, ::-1] * keep
    return right, np.where(keep, singular, 0.0)


def fit_encoder(train, validation, alphas, max_rank):
    """Pooled ridge, and the encoder made of its `max_rank` leading directions.

    `train` and `validation` are pooled statistics (`validation` may be None).
    Returns `(encoder, coefficients)`: the encoder (F, k) with k at most
    `max_rank`, and the coefficients (H, F, P) of the pooled ridge itself.
    """
    model = FullRidge(train)
    scorer = FullScorer(model, validation) if validation is not None else None
    chosen = choose_alphas(model.rotated_coefficients, scorer, alphas, train.target_sq.shape)
    rotated = model.rotated_coefficients(chosen)
    stacked = np.concatenate(list(rotated), axis=1)
    # In the eigenbasis of XᵀX, the fitted values X·B have the singular values
    # and right singular vectors of sqrt(eigenvalues) * coefficients.
    fitted = np.sqrt(model.eigenvalues)[:, None] * stacked
    directions, singular = top_right_singular_vectors(fitted, max_rank)
    scale = np.sqrt(train.n_samples) / np.where(singular > 0, singular, np.inf)
    encoder = model.eigenvectors @ (stacked @ directions * scale)
    return encoder, model.coefficients(chosen)


def project(statistics, encoder):
    """Statistics of the encoded inputs `X·W`: `WᵀGW` and `WᵀC`."""
    return Statistics(
        gram=encoder.T @ statistics.gram @ encoder,
        cross=np.einsum("fk,hfp->hkp", encoder, statistics.cross, optimize=True),
        target_sq=statistics.target_sq, target_sum=statistics.target_sum,
        n_samples=statistics.n_samples)


def leading(projected, rank):
    """Projected statistics restricted to the first `rank` encoder columns."""
    return Statistics(projected.gram[:rank, :rank], projected.cross[:, :rank],
                      projected.target_sq, projected.target_sum, projected.n_samples)


def usable_ranks(ranks, encoder_width):
    """The requested ranks the encoder can serve, without duplicates, ascending."""
    return sorted({min(int(rank), encoder_width) for rank in ranks})


def select_rank(results):
    """The rank with the best mean validation R², or None without a validation fold.

    `results` maps rank -> the output of `fit_and_score`.
    """
    means = {rank: np.nanmean(result["r2"][("val", "all")])
             for rank, result in results.items()
             if ("val", "all") in result["r2"] and np.isfinite(result["r2"][("val", "all")]).any()}
    return max(means, key=means.get) if means else None
