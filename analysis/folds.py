"""Build the fold table: one row per run that has a time series.

The rule (handbook, design/folds.md):

- datasets listed as out-of-distribution get the fold `ood`;
- in a stimulus-locked dataset, the stimulus unit (episode, movie, story, ...)
  gets one fold, the same for every subject, so repeated viewings stay together;
- in every other dataset, sessions are split per subject;
- held-out folds are filled, by duration, up to their target fraction.

Nothing is recounted: the runs, their durations and whether a time series
exists all come from the run tables of `cneuromod.all.statistics`.
"""

import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

FOLD_COLUMNS = ["dataset", "subject", "session", "task", "run", "duration_h",
                "split_unit", "fold", "in_ubm_pretraining"]
_RUN_KEY = re.compile(
    r"^(?P<subject>sub-[^_]+)(?:_(?P<session>ses-[^_]+))?_task-(?P<task>[^_]+)"
    r"(?:_run-(?P<run>[^_]+))?$"
)


def read_run_tables(run_tables_dir, parcellation):
    """Runs with a time series for `parcellation`, from every dataset's run table."""
    frames = []
    for path in sorted(Path(run_tables_dir).glob("*/*_runs.tsv")):
        table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        table = table[(table["asset"] == f"ts_{parcellation}") & (table["present"] == "True")]
        frames.append(table.assign(dataset=path.parent.name))
    if not frames:
        raise FileNotFoundError(f"no run table under {run_tables_dir}")
    runs = pd.concat(frames, ignore_index=True)
    parsed = runs["run_key"].str.extract(_RUN_KEY)
    if parsed["subject"].isna().any():
        unparsed = runs["run_key"][parsed["subject"].isna()].tolist()[:5]
        raise ValueError(f"unparsed run keys: {unparsed}")
    runs = runs.assign(subject=parsed["subject"], session=parsed["session"].fillna(""),
                       run=parsed["run"].fillna(""), duration_h=runs["duration_h"].astype(float))
    return runs[["dataset", "subject", "session", "task", "run", "duration_h"]]


def stimulus_unit(row, rule):
    """Name of the stimulus a run belongs to, from a `stimulus_units` rule."""
    field = rule.get("field", "task")
    value = f"{row['session']}_run-{row['run']}" if field == "session_run" else row[field]
    match = re.search(rule.get("pattern", "(.+)"), value)
    return match.group(1) if match else value


def draw_folds(unit_hours, fractions, rng, fixed_test=()):
    """Assign each unit to train, val or test.

    Units are shuffled; `test` then `val` each take units in that order until
    they hold their fraction of the total duration. Units in `fixed_test` go to
    test and none is drawn for it. With fewer than three units to draw from,
    all of them are training data.
    """
    folds = {unit: "test" for unit in fixed_test if unit in unit_hours}
    free = sorted(unit for unit in unit_hours if unit not in folds)
    if len(free) < 3:
        return folds | {unit: "train" for unit in free}
    order = [free[index] for index in rng.permutation(len(free))]
    total_hours = sum(unit_hours.values())
    held_out = ["val"] if folds else ["test", "val"]
    position = 0
    for fold in held_out:
        filled = 0.0
        # Always leave at least one unit for each fold still to fill and for train.
        reserve = len(held_out) - held_out.index(fold)
        while filled < fractions[fold] * total_hours and position < len(order) - reserve:
            folds[order[position]] = fold
            filled += unit_hours[order[position]]
            position += 1
    return folds | {unit: "train" for unit in order[position:]}


def _rng(seed, *names):
    return np.random.default_rng([seed] + [zlib.crc32(name.encode()) for name in names])


def build_folds(runs, settings):
    """Add `split_unit`, `fold` and `in_ubm_pretraining` to the run list.

    `settings` is the `folds:` block of invoke.yaml.
    """
    runs = runs[~runs["dataset"].isin(settings.get("exclude_datasets", []))].copy()
    stimulus_rules = settings.get("stimulus_units", {})
    fractions = settings["fractions"]
    fixed_test = settings.get("fixed_test_units", {}) or {}
    parts = []
    for dataset, group in runs.groupby("dataset", sort=True):
        group = group.copy()
        if dataset in settings.get("ood_datasets", []):
            group["split_unit"] = "dataset"
            group["fold"] = "ood"
        elif dataset in stimulus_rules:
            group["split_unit"] = group.apply(stimulus_unit, axis=1, rule=stimulus_rules[dataset])
            hours = group.groupby("split_unit")["duration_h"].sum().to_dict()
            folds = draw_folds(hours, fractions, _rng(settings["seed"], dataset),
                               fixed_test=fixed_test.get(dataset, []))
            group["fold"] = group["split_unit"].map(folds)
        else:
            group["split_unit"] = group["session"].where(group["session"] != "", "ses-none")
            group["fold"] = ""
            for subject, rows in group.groupby("subject", sort=True):
                hours = rows.groupby("split_unit")["duration_h"].sum().to_dict()
                folds = draw_folds(hours, fractions, _rng(settings["seed"], dataset, subject))
                group.loc[rows.index, "fold"] = rows["split_unit"].map(folds)
        parts.append(group)
    table = pd.concat(parts, ignore_index=True)
    seen_by_ubm = settings.get("ubm_pretraining_datasets", [])
    table["in_ubm_pretraining"] = table["dataset"].isin(seen_by_ubm)
    table = table.sort_values(["dataset", "subject", "session", "task", "run"], kind="stable")
    return table[FOLD_COLUMNS].reset_index(drop=True)


def summarize_folds(table):
    """Hours per dataset and fold (all subjects), with a total row."""
    summary = table.pivot_table(index="dataset", columns="fold", values="duration_h",
                                aggfunc="sum", fill_value=0.0)
    summary = summary.reindex(columns=["train", "val", "test", "ood"], fill_value=0.0)
    summary.loc["total"] = summary.sum()
    summary["total"] = summary.sum(axis=1)
    return summary.round(2).reset_index()


def read_folds(path):
    return pd.read_csv(path, sep="\t", dtype={"session": str, "run": str, "task": str},
                       keep_default_na=False)
