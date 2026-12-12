"""Lagged inputs and targets for one run.

A sample is anchored at a time point `t`. Its inputs are the `window` most
recent volumes, `run[t], run[t-1], ..., run[t-window+1]`, and its targets are
`run[t+1], ..., run[t+n_horizons]`. Only samples with every horizon available
are kept, so all horizons share the same inputs and therefore the same `XᵀX`.

Windows are built from one run at a time: a sample never crosses a run.
"""

import numpy as np


def n_samples(n_volumes, window, n_horizons):
    """Number of samples one run of `n_volumes` contributes (0 if too short)."""
    return max(n_volumes - window - n_horizons + 1, 0)


def lagged_design(run, window, n_horizons):
    """Inputs and targets of one run.

    Parameters
    ----------
    run : array (n_volumes, n_parcels)

    Returns
    -------
    inputs : array (n_samples, window * n_parcels)
        Columns `lag * n_parcels + parcel`; lag 0 is the most recent volume.
    targets : array (n_horizons, n_samples, n_parcels)
        `targets[h - 1]` is the signal `h` volumes after the most recent input.

    Returns `(None, None)` when the run is too short for one sample.
    """
    count = n_samples(run.shape[0], window, n_horizons)
    if count == 0:
        return None, None
    last = window - 1
    inputs = np.concatenate(
        [run[last - lag: last - lag + count] for lag in range(window)], axis=1
    )
    targets = np.stack(
        [run[last + horizon: last + horizon + count] for horizon in range(1, n_horizons + 1)]
    )
    return inputs, targets


def lag_columns(n_parcels, window):
    """Input columns holding each parcel's own past: array (n_parcels, window)."""
    return np.arange(n_parcels)[:, None] + n_parcels * np.arange(window)[None, :]
