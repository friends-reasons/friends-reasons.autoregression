"""The pooled models, for one window: encoders first, then scores per subject.

1. `fit_encoders` sums the training statistics of the subjects at each scaling
   point, fits the pooled ridge and the shared encoder, and writes one file per
   point. With `joint` settings it also refines the encoder of some ranks
   together with the heads (`analysis/shared_heads_torch.py`).
2. `score_subject` reads those files and one subject's statistics. It scores the
   pooled ridge (one model for everyone) and, for each rank, the shared encoder
   with heads fitted on that subject.

Neither step reads a time series.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.pipeline import load_eval, load_fold, subject_dir, summary_rows
from analysis.scores import fit_and_score, r2_from_sse, sse_on_inputs
from analysis.shared_heads import (
    fit_encoder,
    leading,
    pooling_plan,
    project,
    select_rank,
    usable_ranks,
)
from analysis.sufficient_stats import Statistics


def pooled_dir(output_dir, window):
    return Path(output_dir) / "pooled" / f"window-{window:02d}"


def encoder_file(output_dir, window, point, joint_rank=None):
    folder = pooled_dir(output_dir, window) / f"curve-{point['curve']}_seed-{point['seed']}"
    suffix = f"_joint-rank-{joint_rank:04d}" if joint_rank else ""
    return folder / f"hours-{point['point']}{suffix}.npz"


def read_plan(output_dir, subjects, window):
    """The pooling plan of the subjects whose statistics exist for this window."""
    tables = []
    for subject in subjects:
        path = subject_dir(output_dir, subject, window) / "scaling_index.tsv"
        if path.is_file():
            table = pd.read_csv(path, sep="\t", dtype={"point": str})
            tables.append(table.assign(subject=subject))
    if not tables:
        return []
    return pooling_plan(pd.concat(tables, ignore_index=True))


def _train_file(output_dir, subject, window, point):
    own_point = point["members"][subject][0]
    folder = subject_dir(output_dir, subject, window) / "train"
    return folder / f"curve-{point['curve']}_seed-{point['seed']}" / f"hours-{own_point}.npz"


def _save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)


def _subject_validation(output_dir, window, point, settings):
    datasets = settings["curves"][point["curve"]]
    return {subject: load_fold(subject_dir(output_dir, subject, window), "val", datasets)
            for subject in point["members"]}


def _sum(statistics):
    """Sum of statistics, skipping None; None if nothing is left."""
    result = None
    for item in statistics:
        if item is not None:
            result = item.copy() if result is None else result.add(item)
    return result


def fit_encoders(plan, window, settings, output_dir):
    """Write the encoder file of every pooled point that has none. Returns the count."""
    written, validation, validation_curve = 0, None, None
    max_rank = max(settings["ranks"])
    for point in plan:
        path = encoder_file(output_dir, window, point)
        if path.is_file():
            continue
        if validation_curve != point["curve"]:
            per_subject = _subject_validation(output_dir, window, point, settings)
            validation, validation_curve = _sum(per_subject.values()), point["curve"]
        train = _sum(Statistics.load(_train_file(output_dir, subject, window, point))
                     for subject in point["members"])
        encoder, coefficients = fit_encoder(train, validation, settings["alphas"], max_rank)
        _save(path, encoder=encoder, coefficients=coefficients.astype(np.float32))
        written += 1
    return written


def refine_encoders(plan, window, settings, output_dir):
    """Write the jointly refined encoders (needs torch). Returns the count."""
    from analysis.shared_heads_torch import refine_encoder

    joint, written = settings["joint"], 0
    validations, validation_curve = None, None
    for point in plan:
        with np.load(encoder_file(output_dir, window, point)) as data:
            encoder = data["encoder"]
        ranks = [rank for rank in usable_ranks(joint["ranks"], encoder.shape[1])
                 if not encoder_file(output_dir, window, point, rank).is_file()]
        if not ranks:
            continue
        if validation_curve != point["curve"]:
            validations = _subject_validation(output_dir, window, point, settings)
            validation_curve = point["curve"]
        subjects = list(point["members"])
        trains = [Statistics.load(_train_file(output_dir, subject, window, point))
                  for subject in subjects]
        for rank in ranks:
            refined, history = refine_encoder(
                encoder[:, :rank], trains, [validations[subject] for subject in subjects],
                settings["alphas"], max_steps=joint["max_steps"],
                iterations_per_step=joint["iterations_per_step"], patience=joint["patience"])
            _save(encoder_file(output_dir, window, point, rank), encoder=refined,
                  validation_loss=np.asarray(history))
            written += 1
    return written


def _with_selected(results, family):
    """`{(model, rank): result}` for one family, plus its rank chosen on validation."""
    named = {(family, rank): result for rank, result in results.items()}
    best = select_rank(results)
    if best is not None:
        named[(f"{family}_selected", best)] = results[best]
    return named


def score_point(train, units, encoders, alphas, ranks):
    """Score every pooled model of one scaling point on one subject.

    `encoders` holds `encoder` (F, k) and `coefficients` (H, F, P) of the pooled
    ridge, and optionally `joint`, a dict rank -> refined encoder. Returns
    `{(model, rank): {"r2": {unit: (H, P)}}}`; the rank is None for the pooled
    ridge.
    """
    everything = {("train", "subset"): train, **units}
    pooled_r2 = {unit: r2_from_sse(sse_on_inputs(stats, encoders["coefficients"]), stats)
                 for unit, stats in everything.items()}
    named = {("pooled_ridge", None): {"r2": pooled_r2}}
    projected_train = project(train, encoders["encoder"])
    projected_units = {unit: project(stats, encoders["encoder"]) for unit, stats in units.items()}
    results = {}
    for rank in usable_ranks(ranks, encoders["encoder"].shape[1]):
        results[rank] = fit_and_score(
            "all_parcels", leading(projected_train, rank),
            {unit: leading(stats, rank) for unit, stats in projected_units.items()}, alphas)
    named.update(_with_selected(results, "shared_heads"))
    joint = {}
    for rank, encoder in encoders.get("joint", {}).items():
        joint[rank] = fit_and_score(
            "all_parcels", project(train, encoder),
            {unit: project(stats, encoder) for unit, stats in units.items()}, alphas)
    named.update(_with_selected(joint, "shared_heads_joint"))
    return named


def _load_encoders(output_dir, window, point, settings):
    with np.load(encoder_file(output_dir, window, point)) as data:
        encoders = {"encoder": data["encoder"],
                    "coefficients": data["coefficients"].astype(np.float64)}
    encoders["joint"] = {}
    for rank in usable_ranks(settings["joint"]["ranks"], encoders["encoder"].shape[1]):
        path = encoder_file(output_dir, window, point, rank)
        if path.is_file():
            with np.load(path) as data:
                encoders["joint"][rank] = data["encoder"]
    return encoders


def score_subject(subject, plan, window, settings, output_dir, networks):
    """Score the pooled models on one subject, at every pooled point.

    Returns `(summary, parcel_scores)` like `solve_and_score`, with two more
    columns: `subject_hours`, the subject's own share of the pooled `hours`,
    and `rank`. Per-parcel R² is kept for the pooled ridge and the selected ranks.
    """
    target = subject_dir(output_dir, subject, window)
    rows, parcel_scores, units, units_curve = [], {}, None, None
    for point in plan:
        if subject not in point["members"]:
            continue
        if units_curve != point["curve"]:
            units = load_eval(target, settings["curves"][point["curve"]])
            units_curve = point["curve"]
        train = Statistics.load(_train_file(output_dir, subject, window, point))
        encoders = _load_encoders(output_dir, window, point, settings)
        named = score_point(train, units, encoders, settings["alphas"], settings["ranks"])
        for (model, rank), result in named.items():
            context = {"subject": subject, "window": window, "curve": point["curve"],
                       "seed": point["seed"], "point": point["point"], "hours": point["hours"],
                       "subject_hours": point["members"][subject][1], "rank": rank}
            rows.extend(summary_rows({model: result}, networks, context))
            if rank is not None and not model.endswith("_selected"):
                continue
            for (fold, dataset), r2 in result["r2"].items():
                if dataset in ("all", "subset", "ood"):
                    name = (f"{subject}|{point['curve']}|{point['seed']}|{point['point']}"
                            f"|{model}|{fold}")
                    parcel_scores[name] = r2.astype(np.float32)
    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary["rank"] = summary["rank"].astype("Int64")
    return summary, parcel_scores
