"""Nested training subsets for the scaling curves.

The training runs of one subject are put in a seeded order, and each scaling
point is a prefix of that order. Subsets are therefore nested: a larger point
contains every run of a smaller one.

Sessions are the unit that is shuffled; the runs of a session stay together and
keep their order. In a curve that mixes datasets, sessions are interleaved so
that every prefix holds the datasets in about their overall proportions.
"""

import numpy as np


def training_order(train_rows, seed):
    """Order the training runs of one subject. Returns the reordered table.

    `train_rows` is a DataFrame with `dataset`, `session`, `task`, `run`.
    """
    rng = np.random.default_rng(seed)
    positions = {}
    for dataset, group in sorted(train_rows.groupby("dataset"), key=lambda item: item[0]):
        sessions = sorted(group["session"].unique())
        shuffled = rng.permutation(len(sessions))
        offsets = rng.random(len(sessions))
        for rank, index in enumerate(shuffled):
            # Rank within the dataset, mapped to (0, 1): sorting all sessions by
            # this value interleaves the datasets in proportion to their size.
            positions[(dataset, sessions[index])] = (rank + offsets[rank]) / len(sessions)
    keys = list(zip(train_rows["dataset"], train_rows["session"]))
    ordered = train_rows.assign(_position=[positions[key] for key in keys])
    ordered = ordered.sort_values(["_position", "task", "run"], kind="stable")
    return ordered.drop(columns="_position").reset_index(drop=True)


def scaling_cuts(durations_h, hours):
    """Number of runs in each scaling point.

    `durations_h` are the run durations in training order. A point of `h` hours
    is the shortest prefix that reaches `h`. Points above the total are dropped
    and a final point, labelled "all", holds every run.

    Returns a list of `(label, n_runs)`.
    """
    cumulative = np.cumsum(np.asarray(durations_h, dtype=np.float64))
    cuts = []
    for point in sorted(hours):
        # The tolerance absorbs rounding in the running sum of durations.
        if cumulative.size == 0 or point >= cumulative[-1] - 1e-9:
            continue
        n_runs = int(np.searchsorted(cumulative, point - 1e-9, side="left")) + 1
        cuts.append((f"{point:g}", n_runs))
    cuts.append(("all", int(cumulative.size)))
    return cuts
