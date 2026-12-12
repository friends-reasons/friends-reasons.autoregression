"""Sufficient statistics of a lagged linear regression.

Everything the ridge models and their scores need from a set of runs is held
in five arrays. They add across runs, so the statistics of pooled data are the
sum of the statistics of its parts, and a model is fitted without ever holding
the pooled samples in memory.
"""

from dataclasses import dataclass

import numpy as np

from analysis.windows import lagged_design


@dataclass
class Statistics:
    """Sums over samples; `F` inputs, `P` targets, `H` horizons.

    gram        (F, F)     XᵀX
    cross       (H, F, P)  XᵀY, one per horizon
    target_sq   (H, P)     sum of squared targets
    target_sum  (H, P)     sum of targets
    n_samples   int
    """

    gram: np.ndarray
    cross: np.ndarray
    target_sq: np.ndarray
    target_sum: np.ndarray
    n_samples: int

    @classmethod
    def zeros(cls, n_parcels, window, n_horizons):
        n_features = n_parcels * window
        return cls(
            gram=np.zeros((n_features, n_features)),
            cross=np.zeros((n_horizons, n_features, n_parcels)),
            target_sq=np.zeros((n_horizons, n_parcels)),
            target_sum=np.zeros((n_horizons, n_parcels)),
            n_samples=0,
        )

    @classmethod
    def from_run(cls, run, window, n_horizons):
        """Statistics of one run; all-zero statistics if the run is too short."""
        stats = cls.zeros(run.shape[1], window, n_horizons)
        inputs, targets = lagged_design(np.asarray(run, dtype=np.float64), window, n_horizons)
        if inputs is None:
            return stats
        stats.gram = inputs.T @ inputs
        stats.cross = np.einsum("nf,hnp->hfp", inputs, targets, optimize=True)
        stats.target_sq = (targets ** 2).sum(axis=1)
        stats.target_sum = targets.sum(axis=1)
        stats.n_samples = inputs.shape[0]
        return stats

    def add(self, other):
        """Add `other` in place and return self."""
        self.gram += other.gram
        self.cross += other.cross
        self.target_sq += other.target_sq
        self.target_sum += other.target_sum
        self.n_samples += other.n_samples
        return self

    def copy(self):
        return Statistics(self.gram.copy(), self.cross.copy(), self.target_sq.copy(),
                          self.target_sum.copy(), self.n_samples)

    @property
    def n_parcels(self):
        return self.cross.shape[2]

    @property
    def window(self):
        return self.cross.shape[1] // self.cross.shape[2]

    def parcel_covariance(self):
        """Lag-0 block of XᵀX: the parcel-by-parcel sum of products."""
        return self.gram[: self.n_parcels, : self.n_parcels]

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".part.npz")
        np.savez(temporary, gram=self.gram, cross=self.cross, target_sq=self.target_sq,
                 target_sum=self.target_sum, n_samples=self.n_samples)
        temporary.replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            return cls(data["gram"], data["cross"], data["target_sq"],
                       data["target_sum"], int(data["n_samples"]))


def total(statistics):
    """Sum of a non-empty list of statistics (inputs are left untouched)."""
    result = statistics[0].copy()
    for item in statistics[1:]:
        result.add(item)
    return result
