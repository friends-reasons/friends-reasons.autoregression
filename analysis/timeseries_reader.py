"""Read one subject's parcelled-timeseries `.h5`.

One file holds every session and run as separate 2-D `(timepoints, parcels)`
datasets, keyed `ses-XXX/ses-XXX_task-<task>[_run-N]_timeseries` — the run
segment is optional (`friends` omits it). There are no HDF5 attributes
anywhere in these files: no TR, no parcel names, so both are config, not read
from the data.

Copied from `cneuromod.all.connectome_stats` (analysis/timeseries_reader.py) on
2026-12-12. One change: `standardize_run` is plain numpy instead of nilearn, and
sets invalid parcels to zero instead of NaN.
"""

import re

import h5py
import numpy as np

_KEY_PATTERN = re.compile(
    r"ses-(?P<session>[^_/]+)_task-(?P<task>[^_]+?)(?:_run-(?P<run>[^_]+))?_timeseries$"
)


def parse_run_key(key):
    """Parse one h5 dataset key into its session/task/run entities.

    `run` is `None` when the key carries no `_run-N` segment (e.g. `friends`).
    """
    match = _KEY_PATTERN.search(key)
    if not match:
        raise ValueError(f"key does not match the expected timeseries naming: {key!r}")
    return {
        "key": key,
        "session": match.group("session"),
        "task": match.group("task"),
        "run": match.group("run"),
    }


def list_entities(h5_path):
    """Every run entity stored in one subject's `.h5`, parsed from its keys."""
    entities = []

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and name.endswith("_timeseries"):
            entities.append(parse_run_key(name))

    with h5py.File(h5_path, "r") as handle:
        handle.visititems(visit)
    return entities


def load_run(h5_path, key):
    """Load one run's `(timepoints, parcels)` array as float32."""
    with h5py.File(h5_path, "r") as handle:
        return np.asarray(handle[key], dtype=np.float32)


def invalid_columns(array):
    """Boolean mask (length n_parcels) of columns that cannot be estimated on.

    A parcel is invalid for this run if any of its values are NaN, or if it is
    constant (zero variance) — both make correlation/precision estimation
    ill-defined for that column.
    """
    is_nan = np.isnan(array).any(axis=0)
    is_constant = np.nanstd(array, axis=0) == 0
    return is_nan | is_constant


def standardize_run(array):
    """Z-score each parcel's column within this run alone (sample standard deviation).

    Runs are already standardized upstream, so this is a safeguard. Invalid
    columns (see `invalid_columns`) are set to zero, which removes them from
    every sum of products: they neither predict nor get predicted.

    Returns `(standardized, invalid_mask)`.
    """
    invalid = invalid_columns(array)
    safe = np.where(invalid, 0.0, array).astype(np.float64)
    centered = safe - safe.mean(axis=0)
    scale = centered.std(axis=0, ddof=1)
    scale[scale == 0] = 1.0
    standardized = centered / scale
    standardized[:, invalid] = 0.0
    return standardized, invalid


def session_runs(entities):
    """Group run entities by session, each group sorted by run (blank last)."""
    sessions = {}
    for entity in entities:
        sessions.setdefault(entity["session"], []).append(entity)
    for session in sessions:
        sessions[session].sort(key=lambda e: (e["run"] is None, e["run"] or ""))
    return sessions


def timeseries_file(cneuromod_root, dataset, subject, parcellation):
    """Path of one subject's `.h5` for one dataset, or None if it is not on disk.

    Matched on the filename suffix: the atlas entity is spelled in several ways
    upstream.
    """
    from pathlib import Path

    folder = Path(cneuromod_root) / dataset / "timeseries" / "timeseries" / parcellation / subject
    matches = sorted(path for path in folder.glob("*_timeseries.h5") if path.is_file())
    return matches[0] if matches else None


def run_identity(session, task, run):
    """Key that matches a run-table row to an h5 entity.

    The run tables write `run-01` and the h5 keys `run-1`, so runs are compared
    as integers. A missing session or run is None.
    """
    def number(value):
        return int(value) if value not in (None, "") and str(value).isdigit() else (value or None)

    return (number(str(session).removeprefix("ses-")) if session else None, task, number(run))
