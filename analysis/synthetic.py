"""A tiny synthetic stand-in for the CNeuroMod time series, for the smoke test.

Writes the same layout the pipeline reads: one `.h5` per dataset and subject,
and one run table per dataset and subject. The signal is a stable first-order
autoregressive process, so the ridge has something real to recover.
"""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

# dataset -> list of (session, task, run)
_LAYOUT = {
    "friends": [(f"{1 + episode // 2:03d}", f"s01e{episode + 1:02d}{half}", "")
                for episode in range(8) for half in "ab"],
    "mario": [(f"{session:03d}", "mario", f"{run:02d}")
              for session in range(1, 7) for run in (1, 2)],
    "ood": [("001", task, "") for task in ("chaplin1", "chaplin2")],
}


def _simulate(rng, transition, n_volumes):
    signal = np.zeros((n_volumes, transition.shape[0]))
    state = rng.standard_normal(transition.shape[0])
    for volume in range(n_volumes):
        state = transition @ state + rng.standard_normal(transition.shape[0])
        signal[volume] = state
    return signal.astype(np.float32)


def write_synthetic_source(root, parcellation, tr_seconds, n_parcels=12, n_volumes=90,
                           subjects=("sub-01", "sub-02"), seed=0):
    """Write the synthetic tree under `root`; returns `(cneuromod_root, run_tables_dir)`."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    cneuromod_root, run_tables_dir = root / "cneuromod.all", root / "run_tables"
    for subject in subjects:
        mixing = rng.standard_normal((n_parcels, n_parcels))
        radius = np.abs(np.linalg.eigvals(mixing)).max()
        transition = 0.6 * np.eye(n_parcels) + 0.25 * mixing / radius
        for dataset, runs in _LAYOUT.items():
            folder = cneuromod_root / dataset / "timeseries" / "timeseries" / parcellation / subject
            folder.mkdir(parents=True, exist_ok=True)
            rows = []
            with h5py.File(folder / f"{subject}_task-{dataset}_timeseries.h5", "w") as handle:
                for session, task, run in runs:
                    suffix = f"_run-{int(run)}" if run else ""
                    key = f"ses-{session}/ses-{session}_task-{task}{suffix}_timeseries"
                    handle[key] = _simulate(rng, transition, n_volumes)
                    table_suffix = f"_run-{run}" if run else ""
                    rows.append({
                        "session": f"ses-{session}",
                        "run_key": f"{subject}_ses-{session}_task-{task}{table_suffix}",
                        "task": task, "duration_h": round(n_volumes * tr_seconds / 3600, 5),
                        "asset": f"ts_{parcellation}", "present": "True",
                    })
            table_dir = run_tables_dir / dataset
            table_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(table_dir / f"{dataset}_{subject}_runs.tsv",
                                      sep="\t", index=False)
    return cneuromod_root, run_tables_dir
