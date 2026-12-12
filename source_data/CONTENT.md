# Source Data Contents

After `invoke fetch`, expect the following.

- `cneuromod.all/` — the CNeuroMod Datalad superdataset (`fetch-cneuromod`). Normally a symlink to a local checkout (`../cneuromod.all` by default; `invoke fetch --cneuromod-source /path` or the `source:` key in `invoke.yaml` to change it), cloned from GitHub when none is found. Only the tree comes with it; file content is fetched separately.
- `cneuromod.all.statistics/` — the CNeuroMod statistics project (`fetch-run-tables`), symlinked or cloned the same way. Only its run tables are read, under `output_data/run_tables/`: one table per dataset and subject, with one row per run and asset, the run duration, and whether the asset is present. Rows with asset `ts_cneuromod2026` and `present` True define the runs of the fold table.
- `cneuromod2026_networks.tsv` — parcel to network table (`index`, `name`, `network`), linked by `fetch-parcel-networks` from a local checkout of `cneuromod.all.connectome_stats`, which builds it. Optional: without it, scores are reported over all parcels only.
- `MANIFEST.json` — what each asset resolved to (real path, commit of the repository it belongs to). Written by `invoke fetch`, git-tracked.
- `.fetch_failures.json` — files this machine could not retrieve, so they are not retried. Per-environment, never committed.

## Parcelled time series

`fetch-timeseries` installs each `{dataset}/timeseries` subdataset of `cneuromod.all` and retrieves, for the parcellation named in `invoke.yaml` (`cneuromod2026`, 1134 parcels), one file per subject:

```
cneuromod.all/{dataset}/timeseries/timeseries/cneuromod2026/sub-0X/sub-0X_task-{dataset}_..._timeseries.h5
```

Each `.h5` holds every run as a `(volumes, parcels)` array, keyed `ses-XXX/ses-XXX_task-<task>[_run-N]_timeseries`. The files carry no attributes: the TR (1.49 s) is config.

## Access requirements

The time series content sits on a credentialed S3 remote of the CNeuroMod project and is under a data-use agreement. Without credentials, `fetch-timeseries` warns, skips the files it cannot get, and the run steps skip the runs that have no time series. Access is requested through the CNeuroMod project (https://www.cneuromod.ca). `invoke run-smoke` needs none of this: it uses synthetic data.

## Known mismatches (2026-12-12, this machine)

The run tables and the local time series do not fully agree. Runs listed in the fold table with no stored time series are skipped with a warning (26 `mario` rows over all subjects, 3 `mariostars`). Stored runs absent from the run tables are not used (238 for `multfs`, a few for `floc`, `mario`, `mario3`, `shinobi`, `triplets`). The local `mario`, `mario3`, `mariostars` and `shinobi` time series checkouts differ from the commit pinned by `cneuromod.all`. The cause was not investigated.
