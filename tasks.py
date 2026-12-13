from pathlib import Path

from invoke import task

RUN_STEPS = "run-folds,run-statistics,run-scores,run-pooled-scores,run-notebooks"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _dataset_dir(c, name):
    """Where a `datasets:` entry is made available under source_data/."""
    return Path(c.config.get("datasets", {}).get(name, {})["output_dir"])


def _install_dataset(c, name, source=None):
    """Link an existing checkout of a `datasets:` entry, or clone it from its `url`.

    An explicit `source` must exist. The default `source:` of invoke.yaml is a
    convenience for machines that have a checkout next to this repository: when
    it is not there, the dataset is cloned.
    """
    from airoh.datalad import ensure_dataset

    entry = dict(c.config.get("datasets")[name])
    default = entry.get("source")
    if source is None and default and not Path(default).expanduser().exists():
        print(f"🫧 No checkout at {default}: cloning {name} from {entry['url']}")
        default = None
    ensure_dataset(entry["output_dir"], url=entry.get("url"), source=source or default)


def _settings(c, smoke=False, n_parcels=None, output_dir=None):
    """Paths and model settings of one run, with the smoke overrides applied.

    A smoke run reads the synthetic source written by `run-folds --smoke` and
    writes everything under `smoke.output_dir`, never among the real outputs.
    """
    model = dict(c.config.get("model"))
    scaling = dict(c.config.get("scaling"))
    pooled = dict(c.config.get("pooled"))
    joint = dict(pooled["joint"])
    settings = {
        "parcellation": c.config.get("parcellation"),
        "tr_seconds": c.config.get("tr_seconds"),
        "cneuromod_root": _dataset_dir(c, "cneuromod_all"),
        "run_tables_dir": _dataset_dir(c, "run_tables") / c.config.get("run_tables_subdir"),
        "output_dir": Path(output_dir or c.config.get("output_data_dir")),
        "n_parcels": int(n_parcels) if n_parcels else None,
        "windows": list(model["windows"]),
        "n_horizons": int(model["n_horizons"]),
        "alphas": [float(alpha) for alpha in model["alphas"]],
        "hours": [float(hours) for hours in scaling["hours"]],
        "curves": {name: (value if value == "all" else list(value))
                   for name, value in dict(scaling["curves"]).items()},
        "seeds": [int(seed) for seed in scaling["seeds"]],
        "pooled_subjects": pooled["subjects"],
        "ranks": [int(rank) for rank in pooled["ranks"]],
        "joint": {**joint, "ranks": [int(rank) for rank in joint["ranks"]]},
        "smoke": smoke,
    }
    if smoke:
        overrides = dict(c.config.get("smoke"))
        root = Path(output_dir or overrides["output_dir"])
        settings.update(
            output_dir=root,
            cneuromod_root=root / "source" / "cneuromod.all",
            run_tables_dir=root / "source" / "run_tables",
            n_parcels=None,
            windows=list(overrides["windows"]),
            hours=[float(hours) for hours in overrides["hours"]],
            seeds=[int(seed) for seed in overrides["seeds"]],
            ranks=[int(rank) for rank in overrides["ranks"]],
            joint={**joint, "ranks": [int(rank) for rank in overrides["joint_ranks"]]},
        )
    return settings


def _folds_file(settings):
    return settings["output_dir"] / "folds" / "cneuromod_folds.tsv"


def _read_folds(settings):
    from analysis.folds import read_folds

    path = _folds_file(settings)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run `invoke run-folds` first.")
    return read_folds(path)


def _parcel_selection(c, settings, folds):
    """Indices of the parcels to model and their network names.

    All parcels by default. `--n-parcels N` keeps N parcels evenly spaced over
    the atlas, for a run that fits a small machine. The parcel count is read
    from the first time series found.
    """
    import numpy as np
    import pandas as pd

    from analysis import timeseries_reader as reader

    n_total = None
    for (dataset, subject), _ in folds.groupby(["dataset", "subject"]):
        path = reader.timeseries_file(settings["cneuromod_root"], dataset, subject,
                                      settings["parcellation"])
        if path is not None:
            n_total = reader.load_run(path, reader.list_entities(path)[0]["key"]).shape[1]
            break
    if n_total is None:
        raise FileNotFoundError("no time series found: run `invoke fetch` first.")
    count = settings["n_parcels"] or n_total
    parcels = np.unique(np.linspace(0, n_total - 1, min(count, n_total)).round().astype(int))
    labels_file = Path(c.config.get("files")["parcel_networks"]["output_file"])
    if labels_file.is_file() and not settings["smoke"]:
        networks = pd.read_csv(labels_file, sep="\t")["network"].to_numpy()[parcels]
    else:
        networks = np.array(["unlabelled"] * len(parcels))
    return (None if len(parcels) == n_total else parcels), networks, len(parcels)


def _chunks(settings, folds, subject, window):
    """The (subject, window) pairs a step should process."""
    from analysis.timeseries_layout import parse_labels

    subjects = parse_labels(subject, prefix="sub-") or sorted(folds["subject"].unique())
    windows = [int(value) for value in str(window).split(",")] if window else settings["windows"]
    return [(one_subject, one_window) for one_subject in subjects for one_window in windows]


# --------------------------------------------------------------------------- #
# Fetch
# --------------------------------------------------------------------------- #
@task(help={"source": "Existing local cneuromod.all checkout to symlink instead of cloning."})
def fetch_cneuromod(c, source=None):
    """
    Make the cneuromod.all Datalad superdataset available under source_data/.

    Symlinks an existing checkout, or `datalad clone`s the remote. This gets
    the dataset tree only, no annexed content.
    """
    _install_dataset(c, "cneuromod_all", source=source)


@task(help={"source": "Existing local cneuromod.all.statistics checkout to symlink."})
def fetch_run_tables(c, source=None):
    """
    Make cneuromod.all.statistics available under source_data/ (for its run tables).

    The run tables are plain git files, so no content retrieval follows.
    """
    _install_dataset(c, "run_tables", source=source)


@task(help={
    "source": "Path to an existing parcel -> network table to symlink.",
    "copy": "Copy the table instead of symlinking it.",
})
def fetch_parcel_networks(c, source=None, copy=False):
    """
    Link the parcel -> network table built by cneuromod.all.connectome_stats.

    Optional: without it, scores are reported over all parcels only. A missing
    source warns and continues.
    """
    from airoh.acquisition import fetch_data

    entry = c.config.get("files")["parcel_networks"]
    if not Path(source or entry["source"]).exists():
        print(f"⚠️  Parcel network table not found at {source or entry['source']}; "
              "scores will not be broken down by network.")
        return
    fetch_data(c, "parcel_networks", source=source, copy=copy)


@task(help={
    "dataset": "Comma-separated dataset names to restrict the fetch to.",
    "subject": "Comma-separated subject labels (e.g. 01,03) to restrict the fetch to.",
    "strict": "Raise if a timeseries subdataset fails to install.",
})
def fetch_timeseries(c, dataset=None, subject=None, strict=False):
    """
    Retrieve the parcelled time series of the configured `parcellation`.

    Same route as cneuromod.all.connectome_stats: install each
    `{dataset}/timeseries` subdataset, then `datalad get` its `.h5` files.
    Content sits on a credentialed S3 remote, so a file that cannot be
    retrieved warns and is skipped, and is remembered in
    `source_data/.fetch_failures.json` so it is not retried.
    """
    from airoh.datalad import (
        install_subdataset,
        load_known_failures,
        prefetch_pattern,
        save_known_failures,
    )

    from analysis.timeseries_layout import parcellation_subdir, parse_labels, subject_filter

    root = _dataset_dir(c, "cneuromod_all")
    marker = c.config.get("timeseries_marker")
    source_dir = Path(c.config.get("source_data_dir"))
    names = parse_labels(dataset) or sorted(
        child.name for child in root.iterdir()
        if child.is_dir() and not child.name.startswith(".") and (child / marker).is_dir()
    ) if root.is_dir() else []
    if not names:
        print(f"⚠️  No dataset with a '{marker}' subdataset under {root}; "
              "run `invoke fetch-cneuromod` first.")
        return
    match = subject_filter(parse_labels(subject, prefix="sub-"))
    failures = load_known_failures(source_dir)
    totals = {"present": 0, "fetched": 0, "skipped": 0, "failed": 0}
    for name in names:
        install_subdataset(f"{name}/{marker}", root, strict=strict)
        subdir = f"{name}/{marker}/{parcellation_subdir(c.config.get('parcellation'))}"
        present, fetched, skipped, new_failures, resolved = prefetch_pattern(
            root, "*_timeseries.h5", subdir=subdir, skip_set=failures, match=match)
        failures |= new_failures
        failures -= resolved
        for key, value in zip(totals, (present, fetched, skipped, len(new_failures))):
            totals[key] += value
    save_known_failures(source_dir, failures)
    print(f"📦 time series: {totals['present']} present, {totals['fetched']} fetched, "
          f"{totals['skipped']} skipped (known failures), {totals['failed']} failed")
    if totals["failed"] or totals["skipped"]:
        print("   Inaccessible content is expected without CNeuroMod S3 credentials.")


@task(help={
    "cneuromod_source": "Existing cneuromod.all checkout to symlink.",
    "run_tables_source": "Existing cneuromod.all.statistics checkout to symlink.",
    "parcel_networks_source": "Existing parcel -> network table to symlink.",
    "dataset": "Comma-separated dataset names to restrict the time series fetch to.",
    "subject": "Comma-separated subject labels to restrict the time series fetch to.",
})
def fetch(c, cneuromod_source=None, run_tables_source=None, parcel_networks_source=None,
          dataset=None, subject=None):
    """
    Retrieve all source data, and record what each asset resolved to in
    source_data/MANIFEST.json.
    """
    from airoh.provenance import record_sources

    fetch_cneuromod(c, source=cneuromod_source)
    fetch_run_tables(c, source=run_tables_source)
    fetch_timeseries(c, dataset=dataset, subject=subject)
    fetch_parcel_networks(c, source=parcel_networks_source)
    record_sources(c)
    print("✅ fetch complete.")


# --------------------------------------------------------------------------- #
# Analysis steps
# --------------------------------------------------------------------------- #
@task(help={"smoke": "Build a synthetic source and its fold table under the smoke folder."})
def run_folds(c, smoke=False):
    """
    Build the fold table: one row per run with a time series, and its fold.

    Writes `folds/cneuromod_folds.tsv` and `folds/folds_summary.tsv` (hours per
    dataset and fold). The rule and its settings are the `folds:` block of
    invoke.yaml. Skipped when the table exists.
    """
    from analysis.folds import build_folds, read_run_tables, summarize_folds

    settings = _settings(c, smoke=smoke)
    path = _folds_file(settings)
    if path.is_file():
        print(f"🫧 Skipping folds ({path} exists)")
        return
    if smoke:
        from analysis.synthetic import write_synthetic_source
        write_synthetic_source(settings["output_dir"] / "source", settings["parcellation"],
                               settings["tr_seconds"],
                               n_parcels=int(c.config.get("smoke")["n_parcels"]))
    runs = read_run_tables(settings["run_tables_dir"], settings["parcellation"])
    table = build_folds(runs, dict(c.config.get("folds")))
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, sep="\t", index=False)
    summary = summarize_folds(table)
    summary.to_csv(path.with_name("folds_summary.tsv"), sep="\t", index=False)
    print(f"🗂️  {len(table)} runs, {table['duration_h'].sum():.1f} h -> {path}")
    print(summary.to_string(index=False))


@task(help={
    "subject": "Comma-separated subject labels (default: every subject of the fold table).",
    "window": "Comma-separated window lengths in volumes (default: `model.windows`).",
    "smoke": "Use the synthetic source and the reduced smoke design.",
    "n_parcels": "Model only this many parcels, evenly spaced over the atlas.",
    "output_dir": "Write under this folder instead of `output_data_dir`.",
})
def run_statistics(c, subject=None, window=None, smoke=False, n_parcels=None, output_dir=None):
    """
    Read the runs once and write the sufficient statistics (XᵀX, XᵀY, ...).

    One chunk per (subject, window). It writes the statistics of each held-out
    (fold, dataset), then streams the training runs in scaling order and saves
    the running sums at each scaling point of each (curve, seed). A chunk is
    skipped when its `scaling_index.tsv` exists.

    A file holds XᵀX and XᵀY for every horizon: about 72 MB at window 1 with
    1134 parcels, 1.65 GB at window 10. See README.md, "On a Slurm cluster".
    """
    from analysis.pipeline import RunLoader, compute_statistics, subject_dir

    settings = _settings(c, smoke=smoke, n_parcels=n_parcels, output_dir=output_dir)
    folds = _read_folds(_settings(c, smoke=smoke))
    parcels, _, count = _parcel_selection(c, settings, folds)
    for one_subject, one_window in _chunks(settings, folds, subject, window):
        target = subject_dir(settings["output_dir"], one_subject, one_window)
        if (target / "scaling_index.tsv").is_file():
            print(f"🫧 Skipping statistics of {one_subject} window {one_window} (exists)")
            continue
        loader = RunLoader(settings["cneuromod_root"], settings["parcellation"],
                           one_subject, parcels=parcels)
        index = compute_statistics(folds, loader, one_subject, one_window, settings,
                                   settings["output_dir"], count)
        print(f"🧮 {one_subject} window {one_window}: {len(index)} scaling point(s) -> {target}")


@task(help={
    "subject": "Comma-separated subject labels (default: every subject of the fold table).",
    "window": "Comma-separated window lengths in volumes (default: `model.windows`).",
    "smoke": "Use the smoke folder and the reduced smoke design.",
    "n_parcels": "Must match the value given to run-statistics.",
    "output_dir": "Read and write under this folder instead of `output_data_dir`.",
})
def run_scores(c, subject=None, window=None, smoke=False, n_parcels=None, output_dir=None):
    """
    Fit the ridge models from the saved statistics and score them.

    For each scaling point: the all-parcel and the own-past ridge, the penalty
    chosen per target on the validation fold, then R² per parcel on the training
    subset and on every held-out (fold, dataset). Writes, per (subject, window),
    `scores/{subject}_window-{NN}_scores.tsv` (mean R² per network) and
    `scores/{subject}_window-{NN}_parcels.npz` (R² per parcel on the pooled
    folds). Reads no time series. A chunk is skipped when its table exists.
    """
    import numpy as np

    from analysis.pipeline import solve_and_score

    settings = _settings(c, smoke=smoke, n_parcels=n_parcels, output_dir=output_dir)
    folds = _read_folds(_settings(c, smoke=smoke))
    _, networks, _ = _parcel_selection(c, settings, folds)
    scores_dir = settings["output_dir"] / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    for one_subject, one_window in _chunks(settings, folds, subject, window):
        stem = f"{one_subject}_window-{one_window:02d}"
        if (scores_dir / f"{stem}_scores.tsv").is_file():
            print(f"🫧 Skipping scores of {one_subject} window {one_window} (exists)")
            continue
        summary, parcel_scores = solve_and_score(one_subject, one_window, settings,
                                                 settings["output_dir"], networks)
        np.savez_compressed(scores_dir / f"{stem}_parcels.npz", **parcel_scores)
        summary.to_csv(scores_dir / f"{stem}_scores.tsv", sep="\t", index=False)
        print(f"📈 {one_subject} window {one_window}: {len(summary)} score rows")


@task(help={
    "window": "Comma-separated window lengths in volumes (default: `model.windows`).",
    "joint": "Also refine the encoders jointly with the heads (needs the `torch` group).",
    "smoke": "Use the smoke folder and the reduced smoke design.",
    "n_parcels": "Must match the value given to run-statistics.",
    "output_dir": "Read and write under this folder instead of `output_data_dir`.",
})
def run_pooled_scores(c, window=None, joint=False, smoke=False, n_parcels=None, output_dir=None):
    """
    Fit and score the models that pool subjects, from the saved statistics.

    Per window: sum the training statistics of the `pooled.subjects` at each
    scaling point, fit the pooled ridge and a shared encoder, then, for each
    subject, score the pooled ridge and the encoder with heads fitted on that
    subject, at each rank of `pooled.ranks`. `--joint` first refines the encoder
    of each rank of `pooled.joint.ranks` together with the heads. Encoders go
    in `pooled/window-{NN}/`, the table in `scores/pooled_window-{NN}_scores.tsv`.
    Subjects without statistics for the window are left out. Reads no time
    series. A window is skipped when its table exists.
    """
    import numpy as np
    import pandas as pd

    from analysis.pooled_pipeline import fit_encoders, read_plan, refine_encoders, score_subject

    settings = _settings(c, smoke=smoke, n_parcels=n_parcels, output_dir=output_dir)
    folds = _read_folds(_settings(c, smoke=smoke))
    _, networks, _ = _parcel_selection(c, settings, folds)
    subjects = settings["pooled_subjects"]
    subjects = sorted(folds["subject"].unique()) if subjects == "all" else list(subjects)
    scores_dir = settings["output_dir"] / "scores"
    for _, one_window in _chunks(settings, folds, subjects[0], window):
        stem = f"pooled_window-{one_window:02d}"
        if (scores_dir / f"{stem}_scores.tsv").is_file():
            print(f"🫧 Skipping pooled scores of window {one_window} (exists)")
            continue
        plan = read_plan(settings["output_dir"], subjects, one_window)
        members = sorted({subject for point in plan for subject in point["members"]})
        if len(members) < 2:
            print(f"🫧 Skipping pooled scores of window {one_window}: statistics of "
                  f"{len(members)} subject(s), at least 2 are needed")
            continue
        written = fit_encoders(plan, one_window, settings, settings["output_dir"])
        print(f"🧲 window {one_window}: {len(members)} subjects pooled, "
              f"{written} encoder(s) fitted, {len(plan) - written} already there")
        if joint:
            refined = refine_encoders(plan, one_window, settings, settings["output_dir"])
            print(f"🔥 window {one_window}: {refined} encoder(s) refined jointly")
        tables, parcel_scores = [], {}
        for subject in members:
            summary, parcels = score_subject(subject, plan, one_window, settings,
                                             settings["output_dir"], networks)
            tables.append(summary)
            parcel_scores.update(parcels)
        scores_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(scores_dir / f"{stem}_parcels.npz", **parcel_scores)
        table = pd.concat(tables, ignore_index=True)
        table.to_csv(scores_dir / f"{stem}_scores.tsv", sep="\t", index=False)
        print(f"📈 pooled window {one_window}: {len(table)} score rows")


@task(help={"smoke": "Run on the smoke outputs; the executed copy goes in the smoke folder."})
def run_notebooks(c, smoke=False):
    """
    Draw the scaling curves from the score tables (notebooks/figure_scaling.ipynb).

    Each notebook writes into `figures_dir/{notebook_stem}/`, which is also the
    marker that it already ran.
    """
    from airoh.utils import ensure_dir_exist
    from airoh.utils import run_notebooks as airoh_run_notebooks

    notebooks_dir = Path(c.config.get("notebooks_dir"))
    if smoke:
        root = _settings(c, smoke=True)["output_dir"].resolve()
        env = {"OUTPUT_DATA_DIR": str(root), "FIGURES_DIR": str(root / "figures")}
        for notebook in sorted(notebooks_dir.glob("*.ipynb")):
            c.run(f"jupyter nbconvert --to notebook --execute {notebook} "
                  f"--output-dir {root / 'notebooks'}", env=env)
        return
    ensure_dir_exist(c, "output_data_dir")
    airoh_run_notebooks(c, notebooks_dir, Path(c.config.get("figures_dir")).resolve(),
                        keys=["source_data_dir", "output_data_dir", "figures_dir"])


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
@task(help={
    "subject": "Comma-separated subject labels to restrict the run to.",
    "window": "Comma-separated window lengths to restrict the run to.",
    "force": "Delete every computed output first, then run from scratch.",
})
def run(c, subject=None, window=None, force=False):
    """
    Full pipeline: folds -> statistics -> scores -> pooled scores -> notebooks.

    Steps are called in the body so flags reach them. Every step skips when its
    output exists; `--force` cleans everything first. On all subjects and
    windows this is a cluster-sized job: use `invoke submit` there.
    """
    from airoh.provenance import record_run

    if force:
        print("💥 --force: removing every computed output before running")
        clean(c)
    run_folds(c)
    run_statistics(c, subject=subject, window=window)
    run_scores(c, subject=subject, window=window)
    run_pooled_scores(c, window=window)
    run_notebooks(c)
    record_run(c, tasks=RUN_STEPS)
    print("all analyses completed")


@task
def run_smoke(c):
    """
    Smoke test: the whole pipeline on a small synthetic dataset.

    Needs no CNeuroMod data. It rebuilds the smoke folder from scratch, so it
    always exercises the code as it is now.
    """
    clean_smoke(c)
    run_folds(c, smoke=True)
    run_statistics(c, smoke=True)
    run_scores(c, smoke=True)
    run_pooled_scores(c, smoke=True)
    run_notebooks(c, smoke=True)
    print("✅ Smoke test complete.")


@task(help={
    "subject": "Comma-separated subject labels (default: every subject of the fold table).",
    "window": "Comma-separated window lengths (default: `model.windows`).",
    "dry_run": "Write the job table and the script, but do not call sbatch.",
})
def submit(c, subject=None, window=None, dry_run=False):
    """
    Write a Slurm array (one element per subject x window) and submit it.

    The script comes from slurm/job_template.sh and the `slurm:` block of
    invoke.yaml. Each element runs `run-statistics` then `run-scores` for its
    chunk. Nothing is submitted while `slurm.account` is empty, or with
    `--dry-run`.
    """
    slurm = dict(c.config.get("slurm"))
    settings = _settings(c)
    jobs = _chunks(settings, _read_folds(settings), subject, window)
    slurm_dir = settings["output_dir"] / "slurm"
    (slurm_dir / "logs").mkdir(parents=True, exist_ok=True)
    job_table = slurm_dir / "jobs.tsv"
    job_table.write_text("subject\twindow\n" + "".join(f"{s}\t{w}\n" for s, w in jobs))
    script = slurm_dir / "array.sh"
    script.write_text(Path("slurm/job_template.sh").read_text().format(
        account=slurm["account"], time=slurm["time"], cpus=slurm["cpus"], mem=slurm["mem"],
        n_jobs=len(jobs), log_dir=(slurm_dir / "logs").resolve(),
        project_dir=Path.cwd(), job_table=job_table.resolve()))
    print(f"📝 {len(jobs)} job(s) -> {script}")
    if dry_run or not slurm["account"]:
        reason = "" if dry_run else ": `slurm.account` is empty in invoke.yaml"
        print(f"   Not submitted{reason}.")
        return
    c.run(f"sbatch {script}")


@task(help={
    "skip": "Comma-separated check names to skip.",
    "strict": "Treat warnings as failures.",
})
def verify(c, skip=None, strict=False):
    """
    Check that the code, config, data and docs still agree.

    Run this before committing. It is deliberately NOT part of `run`.
    """
    from airoh.verify import verify as airoh_verify
    airoh_verify(c, skip=skip, strict=strict)


# --------------------------------------------------------------------------- #
# Clean
# --------------------------------------------------------------------------- #
def _remove_tree(path):
    import shutil

    if Path(path).exists():
        shutil.rmtree(path)
        print(f"🧹 Removed: {path}")
    else:
        print(f"🫧 Skipping: {path} does not exist.")


@task
def clean_folds(c):
    """
    Remove the fold table. The handbook holds a copy of it: after rebuilding,
    copy the new table there too.
    """
    _remove_tree(Path(c.config.get("output_data_dir")) / "folds")


@task
def clean_statistics(c):
    """Remove the sufficient statistics."""
    _remove_tree(Path(c.config.get("output_data_dir")) / "statistics")


@task
def clean_scores(c):
    """Remove the score tables, those of the pooled models included."""
    _remove_tree(Path(c.config.get("output_data_dir")) / "scores")


@task(help={"tables_only": "Keep the encoders in `pooled/`; remove only the pooled tables."})
def clean_pooled_scores(c, tables_only=False):
    """Remove the pooled encoders and the pooled score tables."""
    output_dir = Path(c.config.get("output_data_dir"))
    if not tables_only:
        _remove_tree(output_dir / "pooled")
    for path in sorted((output_dir / "scores").glob("pooled_window-*")):
        path.unlink()
        print(f"🧹 Removed: {path}")


@task
def clean_figures(c):
    """Remove the figures dir (notebook panels and their "already ran" markers)."""
    from airoh.utils import clean_folder
    clean_folder(c, "figures_dir")


@task
def clean_smoke(c):
    """Remove the smoke folder (synthetic source and its outputs)."""
    _remove_tree(Path(c.config.get("smoke")["output_dir"]))


@task
def clean(c):
    """
    Remove all computed outputs. Steps are called in the body, because a `pre=`
    chain does not fire when `run --force` calls this from Python.
    """
    clean_folds(c)
    clean_statistics(c)
    clean_scores(c)
    clean_pooled_scores(c)
    clean_figures(c)
    clean_smoke(c)


def _remove_link(path):
    path = Path(path)
    if path.is_symlink() or path.is_file():
        path.unlink()
        print(f"🧹 Removed: {path}")
    elif path.is_dir():
        print(f"⚠️  {path} is a real directory (a clone); remove it by hand if intended.")
    else:
        print(f"🫧 Skipping: {path} does not exist.")


@task
def clean_cneuromod(c):
    """Remove the cneuromod.all symlink (a real clone is left alone)."""
    _remove_link(_dataset_dir(c, "cneuromod_all"))


@task
def clean_run_tables(c):
    """Remove the cneuromod.all.statistics symlink (a real clone is left alone)."""
    _remove_link(_dataset_dir(c, "run_tables"))


@task
def clean_parcel_networks(c):
    """Remove the parcel -> network table (symlink or copy)."""
    _remove_link(c.config.get("files")["parcel_networks"]["output_file"])


@task
def clean_source(c):
    """Remove all source data assets. Not called by `clean` or `run --force`."""
    clean_cneuromod(c)
    clean_run_tables(c)
    clean_parcel_networks(c)
