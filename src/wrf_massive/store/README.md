<!--
SPDX-FileCopyrightText: 2026 Maximilian Pierzyna

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Stores: where post-processed output goes

A post-processing stage only reads and processes; its `store` decides where the result goes:

- `NetCDFStore` (default): one netCDF file per `wrfout` file in the stage's work dir.
- `ZarrStore`: one zarr store for many domains, laid out for machine learning. Each domain is a group with arrays
  `(sim, lead_time, bottom_top, y, x)`: native grid and model levels, no spin-up, one file (shard) per variable and
  input file, chunks of full columns of 64 × 64 grid points. Jobs write their frames straight into the store, in
  parallel and resuming after a crash; lossy encodings per variable save space with a known error bound. A HEALPix
  index of every grid point pairs the data with other datasets.

The zarr store needs the `store` extra (`wrf-massive[postproc,store]`). Design, layout and benchmarks:
[DESIGN.md](DESIGN.md).

## Writing into a zarr store

```python
# pipeline.py
from wrf_massive.stages.postproc.cn2 import Cn2PostProcStage
from wrf_massive.store.zarr_store import BitRound, FixedScaleOffset, ZarrStore

cn2 = Cn2PostProcStage(
    work_dir="4_postproc",
    wrfout_dir="3_wrf",
    domain=1,
    crop=5,  # drop WRF's lateral boundary zone (spec_bdy_width) in y and x, after processing
    store=ZarrStore(
        path="/project/otprof.zarr",  # shared by all domains (relative paths: to the workspace root)
        domain="alps",  # group in the store
        static_vars=["HGT", "LANDMASK"],  # time-invariant: stored once
        encoding={"th": FixedScaleOffset(offset=300, step=1e-3), "cn2": BitRound(keepbits=10)},  # default: lossless
    ),
    run_parallel=True,
    resources=...,
)
```

```bash
wrf-massive store init-domain --stage cn2 sim_2017-01-05   # once per domain: layout from this sim's output
wrf-massive store alloc-sims --stage cn2 sim_*             # the sims to write (only their config is needed)
wrf-massive submit --stages cn2 sim_*                      # post-process into the store
```

`init-domain` takes the layout (variables, grid, static fields, output interval) from one processed frame of the given
sim, so that sim must have run WRF; from another workspace, it adds that domain to the same store. `alloc-sims` needs
only the sims' configuration, so all sims can be allocated right after `init-domain`, also those still waiting for
WRF. Run it again for new sims. Both write metadata only. Before writing, each job checks that its sim is allocated
and its files fit the store; output on another grid (or with another `crop`) is refused before it is written.

## Ingesting existing netCDF output

Output already post-processed into netCDF is copied into the store with an `IngestStage`, which runs like any stage:

```python
from wrf_massive.store.ingest import IngestStage
from wrf_massive.store.netcdf import NetCDFStore

ingest = IngestStage(
    work_dir="5_ingest",  # holds only a lock
    src=NetCDFStore(file_suffix="cn2"),  # the netCDF files to read (sims_root="/old/ws": another workspace's sims)
    src_dir="4_postproc",  # work dir of the stage that wrote them
    crop=5,  # as PostProcStage.crop, for output that was written uncropped
    store=ZarrStore(path="/project/otprof.zarr", domain="nl", static_vars=["HGT", "LANDMASK"]),
    run_parallel=True,
    resources=...,
)
```

```bash
wrf-massive store init-domain --stage ingest sim_1   # layout from the sim's first netCDF file
wrf-massive store alloc-sims --stage ingest sim_*
wrf-massive submit --stages ingest sim_*             # or `run` locally
```

## CLI

```bash
wrf-massive store init-domain --stage cn2 sim_1        # create store/domain from one sim's output (metadata only)
wrf-massive store alloc-sims --stage cn2 sim_*          # append sims to the domain (metadata only)
wrf-massive --debug store alloc-sims --stage cn2 sim_*  # dry run (also init-domain): only report what would be done
wrf-massive store verify -s cn2                         # per domain: sims, frames written, size (-s = --stage)
wrf-massive store verify --path /project/otprof.zarr    # any store or copy, no workspace needed
wrf-massive store verify --path otprof.zarr --clean     # also remove leftovers of killed writes (nothing writing!)
wrf-massive store pull hpc:/project/otprof.zarr ~/data/otprof.zarr \
    --domain alps --vars cn2,z,HGT --sims 'sim_2017-*'   # partial copy with rclone (--rclone-config, --dry-run)
wrf-massive store view ~/data/otprof.zarr                # web viewer (`viewer` extra), see below
```

## Reading

```python
import numpy as np
from wrf_massive.store.zarr_store.read import hp_index, open_domain, select_cells

ds = open_domain("/project/otprof.zarr", "alps")  # lazy xarray dataset, sims sorted by begin
print(ds["sim_name"].values, ds["lead_time"].values)

frame = ds.isel(sim=0, lead_time=12)  # one sim, 12 h after the end of the spin-up
assert frame["written"]  # only written frames hold data (the others read as NaN)
log_cn2 = np.log10(frame["cn2"])  # (bottom_top, y, x); the store holds physical values
hagl = frame["z"] - ds["HGT"]  # height above ground of every model level

cells = hp_index(ds, 8)  # ERA5-sized HEALPix cell (order 8) of every grid point
in_cell = select_cells(ds, [cells.values[100, 200]], 8)  # (y, x) mask: the grid points inside that cell
columns = frame["cn2"].where(in_cell, drop=True)  # their Cn² columns
```

`open_domain(..., chunks=None)` reads without dask (each access goes straight to zarr). On a copy made by
`store pull`, `open_domain` exposes only the sims and variables the copy holds, so anything else raises instead of
reading as NaN.

Scripts that run a stage with `run_parallel=True` need an `if __name__ == "__main__":` guard: workers are started
with `spawn` and import the main module again (the `wrf-massive` CLI and notebooks need nothing).

## Viewer

`wrf-massive store view PATH` (needs the `viewer` extra) serves a small web app at http://localhost:8501 (`--port`)
to look at a store or a copy: pick a domain and a variable, then what goes on the x and y axis. Two dims (e.g. `x`
and `y`, or `lead_time` and `bottom_top`) give a colored map, a dim and `(values)` a line (e.g. `(values)` over
`bottom_top` for a profile). The remaining dims are fixed with sliders; frames that were not written are marked and
read as NaN. Sims are a dim like any other, sorted by begin: a slider by name, or an axis by index (e.g. `sim` against
`lead_time` to compare sims at the same lead time); valid times differ between sims, so sims are not joined into one
time axis. Axis and color ranges are automatic unless "set range" is on: then a slider spans the range of the
current data (in log10 with log10 scaling) and the chosen range is kept while stepping through frames or sims. Log10
scaling of x, y and color and the colormap are set in the sidebar too. On a cluster, forward the port:
`ssh -L 8501:localhost:8501 host`, then open the URL locally.
