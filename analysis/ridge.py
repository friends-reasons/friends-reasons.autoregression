"""Closed-form ridge from sufficient statistics. No intercept: runs are z-scored.

Two models are fitted from the same `XᵀX` and `XᵀY`:

- the all-parcel model: every target is predicted from the past of all parcels.
  One eigendecomposition of `XᵀX` serves every target, horizon and penalty.
- the own-past model: each parcel is predicted from its own past only. It uses
  the `window x window` sub-blocks of the same `XᵀX`.

Penalties are relative: the penalty applied is `alpha * n_samples`, so one grid
keeps its meaning when the amount of training data changes.
"""

import numpy as np

from analysis.windows import lag_columns


class FullRidge:
    """All-parcel ridge, held in the eigenbasis of the training `XᵀX`."""

    def __init__(self, train):
        eigenvalues, self.eigenvectors = np.linalg.eigh(train.gram)
        self.eigenvalues = np.clip(eigenvalues, 0.0, None)
        self.rotated_cross = self.rotate_cross(train.cross)
        self.n_samples = train.n_samples

    def rotate_cross(self, cross):
        """`Vᵀ XᵀY` for each horizon: (H, F, P)."""
        return np.einsum("fg,hfp->hgp", self.eigenvectors, cross, optimize=True)

    def rotate_gram(self, gram):
        """`Vᵀ G V`."""
        return self.eigenvectors.T @ gram @ self.eigenvectors

    def rotated_coefficients(self, alpha):
        """Coefficients in the eigenbasis: (H, F, P).

        `alpha` is a scalar or an array (H, P), one relative penalty per target.
        """
        penalty = np.asarray(alpha, dtype=np.float64) * self.n_samples
        if penalty.ndim == 2:
            penalty = penalty[:, None, :]
        return self.rotated_cross / (self.eigenvalues[None, :, None] + penalty)

    def coefficients(self, alpha):
        """Coefficients on the inputs: (H, F, P)."""
        rotated = self.rotated_coefficients(alpha)
        return np.einsum("fg,hgp->hfp", self.eigenvectors, rotated, optimize=True)


def own_past_blocks(statistics):
    """Each parcel's own-past sub-statistics.

    Returns `gram` (P, K, K) and `cross` (H, P, K), with K the window length.
    """
    n_parcels = statistics.n_parcels
    columns = lag_columns(n_parcels, statistics.window)
    gram = statistics.gram[columns[:, :, None], columns[:, None, :]]
    cross = statistics.cross[:, columns, np.arange(n_parcels)[:, None]]
    return gram, cross


class OwnPastRidge:
    """One small ridge per parcel, on that parcel's own lags."""

    def __init__(self, train):
        gram, self.cross = own_past_blocks(train)
        eigenvalues, self.eigenvectors = np.linalg.eigh(gram)
        self.eigenvalues = np.clip(eigenvalues, 0.0, None)
        self.n_samples = train.n_samples

    def coefficients(self, alpha):
        """Coefficients (H, P, K); `alpha` is a scalar or an array (H, P)."""
        penalty = np.asarray(alpha, dtype=np.float64) * self.n_samples
        if penalty.ndim == 2:
            penalty = penalty[:, :, None]
        rotated = np.einsum("pkj,hpk->hpj", self.eigenvectors, self.cross)
        rotated = rotated / (self.eigenvalues[None, :, :] + penalty)
        return np.einsum("pkj,hpj->hpk", self.eigenvectors, rotated)
