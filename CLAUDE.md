<!--
SPDX-FileCopyrightText: 2026 Maximilian Pierzyna

SPDX-License-Identifier: GPL-3.0-or-later
-->

# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this project is

`wrf-massive` orchestrates large numbers of WRF (Weather Research and Forecasting) simulations with SLURM. It manages
staging of input data, job submission, and output collection so a simulation pipeline can be tested locally (laptop/
workstation) and then scaled to an HPC cluster with minimal changes. It was built to generate a 1-year CERRA-forced
WRF dataset for the Netherlands (see the [OTProf](https://github.com/mpierzyna/otprof) project for the production
use case).

- Package manager: `uv` (`uv sync` to install, `uv run <cmd>` to run anything in the managed env).
- Python: `>=3.12`.
- `wrf-python` needs a working `gfortran`/gcc toolchain to build. It is the optional `postproc` extra (only
  `stages/postproc/wrfout.py` imports `wrf`; that import raises a pointer to the extra if it's missing).
- Users install wrf-massive from a GitHub tag (README "Installation"); `bump-my-version` updates those tags in
  README.md. The pip example also pins `wrf-python` to the tag in `[tool.uv.sources]` (pip ignores uv sources) —
  update it there by hand when that pin changes.
- Formatting: `ruff format` (`uvx ruff format src tests`; line-length 120, see `[tool.ruff]` in `pyproject.toml`);
  submodules and `third_party/` are excluded. The `[tool.black]` section only keeps black consistent if run by accident.
- `README.md` files (top-level, `src/wrf_massive/`, `src/wrf_massive/stages/`, `src/wrf_massive/store/`) are
  user-facing: describe what a feature does and how to use it, not the underlying implementation mechanics.
  Implementation details belong here in `CLAUDE.md` instead (for the store also in `store/DESIGN.md`).

## Repository layout

```
src/wrf_massive/        # generic, project-agnostic orchestration package
  base.py                # Stage / Simulation / Pipeline / Resources core abstractions
  config.py              # BaseYAMLConfig: pydantic <-> yaml (de)serialization helpers
  cli.py                  # `wrf-massive` click group `main` (init/init-sims/run/teardown/submit, plot group); console script.
                          #   init-sims and `plot sim-timeline -m` share _load_sims_from_module
  workspace.py            # env file discovery, Workspace (root, env, lazy pipeline), load_env(), init_workspace(),
                          #   import_module() (workspace-independent, also used by the plot group)
  log.py                  # logging helpers
  plotting.py             # plot_domain_geo_em (geo_em terrain), plot_domain_nml (runs third_party/plot_domains.py),
                          #   plot_sim_timeline (usable sim windows on a timeline)
  third_party/plot_domains.py  # unchanged copy of WPS v4.7.0 util/plot_domains.py + copyright info (Anthony Islas 2025, MIT)
  tmp_dir.py              # move a stage's work dir to a fast tmp location (e.g. ramdisk) and back
  stages/
    forcing/              # download/prepare forcing data for WPS (currently: CERRA via rclone)
    wps/                  # render namelist.wps, run WPS (geogrid/ungrib/metgrid)
    wrf/                  # render namelist.input, run WRF
    postproc/             # postprocessing of WRF output (e.g. Cn2)
    misc/                 # small utility stages (array.py, done.py, gc.py)
    utils.py               # render_template, run_cmd_logged, namelist template loader/getter
  store/                  # where postproc output goes (design in store/DESIGN.md): base.py (PostProcStore, Writer),
                          #   frames.py (frame times), netcdf.py (NetCDFStore), zarr_store/ (ZarrStore: encoding,
                          #   store, layout, init = init-domain/alloc-sims, write = session/writer/is_done)
  templates/workspace/    # files copied by `wrf-massive init` (the reference for how to build a workspace)
    env.tmpl.yaml          # -> env_local.yaml (+ symlink env.yaml): WPS/WRF paths (placeholders), pipeline, log_level
    gitignore              # -> .gitignore
    pipeline.py            # p_default: CERRA + ERA5 via PullCdsStage -> WPS -> WRF -> MarkDone
    simulations.py         # sim_test (1 day, NL domain, area set for the ERA5 crop)
    namelist.tmpl.wps/.input, myoutfields.txt, slurm.job.sh
submodules/WRF, submodules/WPS   # optional NCAR submodules (git submodule update --init --recursive)
tests/                    # pytest; fixtures.py has StageA/StageB/StageFail/StageReadsOther test doubles
                          #   + simple_simulation fixture
```

`wrf_massive` itself must stay workspace-agnostic — project-specific config, templates and pipelines belong in a
workspace outside the package, created with `wrf-massive init` (`templates/workspace` is the canonical template).

## Workspaces and the CLI (`workspace.py`, `cli.py`)

- **Root discovery**: `env.yaml` is the only env file (no `--env-file` option, so nothing has to carry the chosen
  file from the CLI into `pipeline.py` or into SLURM jobs). `find_env_file(start)` searches the cwd and its parents for
  it. The root is its parent via `os.path.abspath`, *not* `.resolve()`, so the usual `env.yaml -> env_<machine>.yaml`
  symlink doesn't move the root.
- **Activation** (`Workspace.activate`): configures logging from the env's `log_level` (default `info`; root logger
  level + `basicConfig`, which is a no-op if handlers exist), `os.chdir(root)` and puts the root first on `sys.path`.
  The chdir is what keeps all relative paths in workspaces (`namelist_tmpl_path`, env paths, `TPathExists`
  validation at import time) working from any subdir. `pipeline.py` is then imported by file path and registered as
  `sys.modules["pipeline"]`; `init-sims` imports the sims module the same way. `load_env()` is stateless
  (`Workspace.discover().env`): it is called while the cwd is the root, so it finds the CLI's env.yaml. Errors while
  importing `pipeline.py` become a `WorkspaceError` naming the env file.
- **Click ordering**: a group callback runs *before* the subcommand's args are parsed/validated. So `main` only stores
  `CliState(debug)` in `ctx.obj`; each command first makes its path args absolute against the invocation
  cwd (`os.path.abspath`), then touches `state.workspace`/`state.pipeline`, which activates (chdirs) lazily. This also
  keeps `--help`, `init` and the `plot` group working outside a workspace. The `plot` commands import `plotting`
  inside the command (xarray/matplotlib add ~0.3 s to every CLI start otherwise). Sim dirs are therefore absolute inside commands.
- **`submit`** takes the job script from `--jobfile`, else from the env file's `job_file` (`Workspace.job_file`,
  relative to the root; a missing one is a `UsageError`). It runs `sbatch` with `cwd=root` and passes the job variables (`job_env`) explicitly as
  `--export=ALL,WRF_MASSIVE_ENV_SHA256=<Workspace.env_hash>[,FORCE_SETUP=1]` (SHA-256 of the env.yaml bytes read at
  load). Setting them only in the sbatch process env is not enough: some clusters (Snellius) drop such variables
  despite `SLURM_EXPORT_ENV=ALL`. The command-line `--export` also overrides a job script's `#SBATCH --export`
  (values must not contain commas; `submit` raises otherwise). In the job, `CliState.workspace` calls
  `check_env_unchanged` with that variable before activating, so a job fails if env.yaml was edited or relinked since
  submission (no check if the variable is unset, e.g. local runs). `--debug` prints the
  command instead (dry run) and sets the `wrf_massive` logger to DEBUG. `--force-setup` adds `FORCE_SETUP=1`
  (the envvar of `run --force-setup`) to the job env, so it works with any job script. Both options read the same
  envvar, so an exported `FORCE_SETUP` affects `submit` and its jobs alike.
- **Monitoring** (`monitor.py`, `monitor.sh`): with `$WRF_MASSIVE_MONITOR=<s>`, `run` wraps each stage (one
  `p.run(s, stages=[name])` per stage) in `monitor()`, which starts the bundled `monitor.sh` as a child process (so
  it sits in the SLURM job's cgroup), waits for its first sample (its TERM trap is set by then) and terminates it
  afterwards. The trap only sets a flag and kills the `sleep`; the loop then finishes the current sample and writes a
  last one, so both CSVs always have the same rows. Memory: job-level cgroup `job_<SLURM_JOB_ID>` found via
  `/proc/self/cgroup` (v2: `memory.current`, `anon` of `memory.stat`, `memory.peak`, `memory.max`; v1:
  `memory.usage_in_bytes`, `total_rss`, `memory.max_usage_in_bytes`, `memory.limit_in_bytes`), else `/proc/meminfo`
  (`source=node`). Disk: `du -s -k -D <stage work dir>` (`-D` follows a work dir symlinked to tmp storage, but no
  symlinks inside it). Tests fake the cgroup tree via `_WRF_MASSIVE_CGROUP_ROOT`/`_WRF_MASSIVE_PROC_CGROUP`.
  Multi-node jobs: first node only.
- **`init`** copies every file in `templates/workspace` via `importlib.resources`, renaming per `TEMPLATE_RENAMES`
  (`env.tmpl.yaml` so the template dir is never mistaken for a workspace by the upward env search, `gitignore` as in
  the stage dirs), then symlinks `env.yaml -> env_local.yaml` (relative; the template `.gitignore` ignores `/env.yaml`,
  so the env file is committed and the per-machine link is not). An existing `env.yaml`, even a dangling link, counts
  as an existing file for the `--force` check. Template files carry no SPDX headers (they end up in users' workspaces); REUSE.toml covers them.
  `tests/test_init.py` checks the template imports and submits (dry run) once its env paths point to existing dirs —
  keep it passing when changing the template or stage signatures.

## Core abstractions (`src/wrf_massive/base.py`)

- **`Simulation`** (`pydantic` + `BaseYAMLConfig`): one WRF run. `begin`/`end` bound the *usable* period;
  `begin_w_warmup = begin - warmup_h` adds a spin-up window. `settings: Dict[str,str]` feeds Jinja2 namelist
  templates. `sim_dir` is where everything for this run lives. `area: BBox | None` is an optional lat/lon
  bounding box (N/W/S/E) used by CDS-based forcing downloads (must fully cover the WRF domain; see
  `stages/forcing/geo.py`). Persisted via `to_disk()`/`from_disk()` as `simulation.yaml`.
- **`Stage`** (abstract `pydantic.BaseModel`): one pipeline step. Every stage implements
  `is_setup`, `setup`, `is_done`, `run`. `work_dir` is relative to `sim_dir` unless given as an absolute path
  (`get_work_dir()` handles resolution + directory creation). Stages should keep side effects (network, big
  downloads) inside `setup()`/`run()` so they're easy to mock in tests, and should be idempotent.
- **Running a stage on temporary storage**: any `Stage` can have its work dir relocated to fast storage (ramdisk,
  node-local or shared scratch) by setting `tmp_work_root`. The mechanism lives entirely in
  `Stage.tmp_work_dir(s)` (a `@contextlib.contextmanager` wrapping `tmp_dir.py`'s `setup_tmp_work_dir` /
  `teardown_tmp_work_dir`) and is entered by the *driver* — `Pipeline.run_stage` wraps its whole setup/run block
  in it. Concrete stages therefore need **no** changes: the work dir is moved to
  `<tmp_work_root>/<workspace>/<sim.name>/<work_dir>` and the original path becomes a symlink to it, so `get_work_dir()` keeps
  returning the same path and the kernel does the redirection (this also makes cross-stage reads like
  `s.sim_dir / self.met_em_dir` follow the *other* stage's symlink for free). The `<workspace>` prefix
  (`tmp_dir.tmp_sim_dir`) is the name of the sim dir's parent (sim dirs sit in the workspace root), so workspaces
  sharing a scratch root don't clash on equal sim names; derived from the sim dir alone, not from the CLI's workspace,
  so it is the same in notebooks and tests. Setup/teardown follow an existing symlink, so a changed prefix never
  strands a work dir. Knobs: `tmp_teardown_globs` (move only
  matching files back), `tmp_skip_teardown` (leave results in tmp even on success). Teardown can also be forced out
  of band via `Stage.teardown_tmp_work_dir(s, all_files=...)` / `Pipeline.teardown()` / the CLI's `teardown`: it decides
  purely from the on-disk symlink (not from `tmp_work_root`), is a no-op on a work dir that is not symlinked, and
  ignores `tmp_skip_teardown` and every `.done` marker — that is how results left on scratch by
  `tmp_skip_teardown`, by a crash, or by an already setup+done stage (which `run_stage` skips *before* relocating
  anything) are reclaimed. `StageArray` overrides it to recurse into its substages. On an exception the work dir is
  left symlinked into tmp and a re-run resumes in place (`setup_tmp_work_dir` is idempotent, and both it and
  `get_work_dir` repair a dangling symlink if the tmp root was wiped in between). `_check_tmp_work_dir_allowed`
  refuses an absolute `work_dir` or one that is/contains `sim_dir` (e.g. `MarkDone(work_dir=".")`) — that would
  relocate the entire simulation. Caveat for stage authors: the redirection is *by path*, so calling `.resolve()`
  on the work dir or caching an absolute path at construction time leaks tmp paths. A bare `stage.run(s)` called
  outside `Pipeline`/`StageArray` gets no tmp dir.
- **`Pipeline`**: ordered dict of named `Stage`s. `run_stage()` skips a stage if its `work_dir/.done` exists or if it
  is already both `is_setup()` and `is_done()` (checked before any tmp relocation, so a finished simulation costs
  nothing), then calls `setup()` unless already `is_setup()` and `run()` unless already `is_done()`, all inside the
  stage's tmp context. `Pipeline.run()` skips the whole simulation if `sim_dir/.done` exists.
- **`Resources`**: `n_tasks` (total over all nodes, SLURM `--ntasks`), `cpus_per_task`, `mem_per_cpu`, `n_nodes`
  (default 1, SLURM `--nodes`), optional `walltime`, optional `partition` (SLURM `--partition`; passed on the
  command line, so it overrides the job file's `#SBATCH --partition`; None keeps the job file's); used by the CLI's SLURM
  submission helpers to build `sbatch` args. Optional `max_concurrent: int` caps how many jobs for that
  stage can be *running* at once across all simulations, independent of CPU/core headroom — enforced in
  `cli.py`'s `_submit_stage_slurm` via SLURM's `--dependency=singleton`, hashing each sim_dir into one of
  `max_concurrent` lanes that share a job name (so only one job per lane runs at a time). Useful for
  stages that shouldn't run too many in parallel regardless of free CPUs (e.g. a download stage hitting a
  rate-limited remote). Unset (`None`) by default — no cap, current `submit`-command behavior.
- Path validators: `TPath` (coerce to `Path`), `TPathExists` (must already exist), `TPathMkdir` (created on
  validation if missing). Always use these for new `Stage` fields.

More detail: `src/wrf_massive/README.md` (developer guide with a stage-implementation skeleton) and
`src/wrf_massive/stages/README.md` (one-line description of each of the four pipeline stages: forcing, wps, wrf,
postproc).

## The pipeline stages

1. **`forcing`** — retrieve/prepare forcing data for WPS. Two stages exist:
   - `PullCerraStage` (`stages/forcing/cerra.py`): reads a pre-built remote file listing (`remote_flist_path`,
     produced out-of-band via `find /path/to/cerra -type f > cerra_filelist.txt`), slices it to the simulation's
     `[begin_w_warmup, end]` window at the expected 3-hourly cadence, writes an `includes.txt`, and shells out to
     `rclone copy --include-from includes.txt ...` (`pull_cerra_db.tmpl.sh`) against a remote configured in the
     user's `rclone` config (`remote_path`, e.g. `tudelft:staff-umbrella/.../CERRA`). This assumes someone already
     mirrored/prepared GRIB files (CERRA `PRES`/`U10_V10`/`SFC`/`soil` file kinds) at a reachable rclone remote.
   - `PullCdsStage` (`stages/forcing/cds.py`): downloads GRIB directly from the Copernicus Climate Data Store via
     the official `cdsapi` client — no pre-mirrored data needed. Takes a `prefix` (must match Vtable/`fg_name`,
     e.g. `"CERRA"`/`"ERA5"`) and a list of `CdsRequestSpec` (one per CDS dataset/variable-set, e.g. pressure-level
     + single-level). Each request is downloaded as one CDS retrieve **per calendar month** (keeping the
     request's year/month/day cross-product waste-free across month boundaries), then each monthly file is
     **split into one GRIB file per valid time**, `<prefix>_<file_suffix>_<YYYYMMDD_HHMM>.grb`. The per-time split
     is required because WPS ungrib decodes a single valid time per input file (`ungrib/src/rd_grib2.F` reads the
     reference time once, from the first message, and applies it to the whole file), so a multi-time monthly file
     would otherwise collapse onto its first timestep. The split (`split_grib_by_reference_time`) is a pure
     byte-level copy that groups GRIB messages by their Section-1 reference time and handles both GRIB1 (ERA5) and
     GRIB2 (CERRA), independent of the product-definition template (CERRA uses the local template 4.214). The
     per-time files match `run_wps.sh`'s `find $FORCING_DIR -name '<prefix>*.grb'` glob (concatenated by
     `link_grib.csh`); re-runs skip already-produced per-time files and resume the split of any already-downloaded
     month. Per-request knobs: `product_type` (`"reanalysis"` for ERA5,
     `"analysis"` for CERRA), `use_area` (ERA5 supports lat/lon cropping to `Simulation.area`; CERRA's projected
     grid is pulled in full and cropped by WPS), and `extra_params` (e.g. CERRA's `data_type`/`level_type`).
     Area-cropped requests need `Simulation.area` (`BBox`), validated against the WRF domain (reprojected from the
     Lambert `namelist.wps` geogrid corners) via `stages/forcing/geo.py::validate_area_covers_domain`.
     Variable/level lists per `(source, level_type)` live in `stages/forcing/variables.py`. Note CERRA provides
     10m wind only as speed/direction (not the u/v components `Vtable.CERRA` needs), so source 10m u/v from ERA5.
   - An ARCO/Zarr-based fast path (ECMWF's Analysis-Ready Cloud-Optimized stores) was investigated but not
     implemented: it returns Zarr/xarray, not GRIB, so it would need a hand-written bridge into WPS's binary
     "intermediate format" — judged too risky/novel for the initial pass. Revisit if a lower-latency alternative to
     CDS's request queue is needed later.
2. **`wps`** (`stages/wps/wps.py`) — renders one `namelist.wps.<PREFIX>` per forcing source (currently `CERRA`,
   `ERA5`) from a single Jinja2 template, copies `Vtable.CERRA` + WPS run/setup scripts into the stage work dir, then
   `run_wps.sh` runs `geogrid.exe` once, `ungrib.exe` once per forcing source (linking `CERRA*.grb`/`ERA5*.grb` from
   `forcing_dir` via `link_grib.csh`, swapping in the right `Vtable`/`namelist.wps`), and finally `metgrid.exe`
   (`fg_name = 'ERA5','CERRA'`) to produce `met_em*` files. `is_done` (`is_metgrid_successful`) needs `met_em*`
   plus the success line in `metgrid.log` (serial) or rank 0's `metgrid.log.0000` (MPI via `$RUNNER`), matching the
   `LOG_EXT` logic of `run_wps.sh`.
3. **`wrf`** (`stages/wrf/wrf.py`) — renders `namelist.input`, links `met_em*` output, runs WRF. A model validator
   compares `resources.n_tasks` with `stages/wrf/utils.py::estimate_ncpus_from_namelist` (UCAR forum rule
   e_we/100·e_sn/100 … e_we/25·e_sn/25; nests: max of the lower, min of the upper limits) and logs info/warning,
   never raises. `validate_assignment=True` makes it re-run when resources are assigned later (StageArray,
   `stage.resources = ...` after a deepcopy).
4. **`postproc`** (`stages/postproc/`) — post-processes WRF output (e.g. `cn2.py`). Modules: `base.py`
   (`PostProcFn`, `PostProcStage`), `variables.py` (naming convention, `DERIVED_VARS` table), `wrfout.py`
   (wrf-python reading: `read_var`, `load_wrfout`; the only module importing `wrf`), `iofields.py`
   (`parse_myoutfields`). Naming: ALL-CAPS names are WRF fields, lower-case names derived variables. A wrf-python
   derived variable (`DERIVED_VARS`: `wrf.getvar()` name, WRF fields it reads, optional component index for stacked
   results like `uvmet`) is read from the file exactly like a WRF field, so it is not a postproc fn: `vars_to_read()`
   = everything in `extract_vars` or any `requires` that no postproc fn returns (a postproc fn returning a derived
   name replaces it). Overriding `postproc_fns` therefore never loses derived variables. `check_vars` at init:
   (1) the WRF fields needed for `vars_to_read()` (plus `XLAT`/`XLONG`, which wrf-python needs for the coordinates of
   every variable, raw fields included) must be in `parse_myoutfields(myoutfields_path, iofields_stream)` (skipped
   with a warning if `myoutfields_path` is None; unknown derived names raise regardless), (2) each postproc fn may
   only require what is read or returned by an earlier fn. `parse_myoutfields` mirrors WRF's `modify_io_masks`: `#`
   anywhere comments out the line, reading stops at the first blank line, names are case-insensitive.
   `test_derived_requires_are_sufficient` reads each `DERIVED_VARS` entry from a copy of the first fixture
   (`tests/fixtures.py::WRFOUT_DIRS`: `wrfout` with QRAIN/QSNOW, `wrfout_extended` with PSFC/Q2, QSQ/COV and
   WRF-Solar fields) that has all its `requires`, reduced to just those; an entry no fixture covers fails. Postproc
   tests derive their expectations from the fixtures' contents and the stage config, never from a particular
   project setup. `Cn2PostProcStage` stores only `ct2`/`cn2` (+ `z`/`HGT`/`p`); projects subclass it with their own
   `extract_vars`. A name needed both raw and destaggered raises at
   init (wrf-python's metadata decorators also need a template field, `P` for heights and 3D winds).
   `PostProcStage` (like `IngestStage`) is a `stages/parallel.py::FileParallelStage`: `process_file(s, f)` per input,
   `process_files` runs them serially or with `run_parallel=True` in a `spawn` process pool of `n_workers` (default
   None = `resources.cpus_total`; only with `run_parallel`, ≤ `cpus_total`, checked at init; lower trades CPUs for
   memory per worker), collecting all failures; `run_single` names the failing file. Spawn, not fork: zarr's
   IO/asyncio threads live in the parent once `session` ran, and forking a multi-threaded process can deadlock; so
   stages and postproc fns must be importable by module name (a workspace's `pipeline.py` is, being on `sys.path`
   after activation) and scripts running them in parallel need a `__main__` guard.
   `crop` (≥ 0) is applied at the end of `output_frame` by `store/frames.py::crop_xy` (`[n:-n]` on every
   horizontal dim incl. `_stag`, coords alike, `attrs["crop"]`; raises if nothing is left), so postproc fns see the
   full grid; `IngestStage.crop` does the same for uncropped netCDF. `ZarrWriter` compares the static fields of every
   written frame with the stored ones, so a changed crop is refused before it is written.
   `process_file` works frame by frame to bound memory: `output_frame(f, i)` reads frame `i`
   (`load_wrfout(..., timeidx=i)`; `read_var` re-adds the `Time` dim wrf-python drops for a single frame), applies the
   postproc fns (so they must be time-local), keeps the stored vars and casts float64 fn results to float32
   (`read_var` always returns float32: wrf-python's float64 is a double-precision computation artefact; there is no
   option for float64 output). `i=None` processes all frames at once;
   `test_framewise_output_matches_whole_file` checks that both give identical files.
   **Writing is the job of `store`** (`wrf_massive/store/`, design in `store/DESIGN.md`): the stage only reads and
   processes. `PostProcStore` (pydantic, `extra="forbid"`, discriminated by `kind`) is configuration only, pickled
   to the workers; `store.session(s, work_dir, inputs, variables)` is a context around the pool in the parent
   (checks + locks), `store.is_done(s, work_dir, inputs)` backs `is_done`, and `store.writer(s, work_dir, f)` is a
   context manager yielding a `Writer` per input file in the worker: `pending_frames(n)` says which frames to process,
   `write(ds, i0)` takes one or more consecutive frames (zarr commits per write, netCDF when the context is left).
   Stores never get the stage object, only these plain values (`work_dir` as configured; `variables` =
   `stage.stored_vars(s)`), and stages define nothing store-specific: their one output method `output_frame(f, i)` is
   used for writing and by the CLI to lay out a zarr domain (the user wants no store logic on stages, where a
   subclass could override it by accident).
   `NetCDFStore(compression, file_suffix)`
   (default of `PostProcStage`; `Cn2PostProcStage` defaults to `file_suffix="cn2"`) writes `<input>_<suffix>.nc`
   into the work dir: frame(s) at `i0 == 0` with `to_netcdf(unlimited_dims=["time"])` and `_encoding` (time as
   int64 `seconds since <t0>`, one chunk per frame, zlib if `compression`), later frames appended in place by
   `_append_frames` (h5netcdf `resize_dimension`), all into a hidden temp file renamed on commit; an existing
   output means the file is complete, so `pending_frames` returns `[]`. `tests/test_netcdf_store.py` covers the
   writer on synthetic frames (no wrf-python). `store` is a `TStore` (discriminated union NetCDFStore | ZarrStore).
   **`ZarrStore`** (`store/zarr_store/`, `store` extra = zarr pinned >= 3.4.2 + healpy; zarr only imported when used, so
   configs load without it): `init.py::init_domain(store, s, inputs, read_frame, dry_run)` (CLI `wrf-massive store
   init-domain -s NAME SIM_DIR`, one sim with output, global `--debug` = dry run; the CLI passes `stage.store`,
   `stage.get_inputs(s)` and `stage.output_frame(f, 0)`) creates the root (`schema_version`) and the domain group with
   an empty `sim` dim from the first frame (`_DomainSpec`; interval and frames per file = shard length from the inputs'
   frame times); no-op if the domain exists. `init.py::alloc_sims(store, sims, dry_run)` (CLI `store alloc-sims -s NAME
   SIM_DIRS`) appends sims by resizing `sim` (metadata only, from `simulation.yaml`, no output needed). Both
   re-consolidate the domain group (never the root) under a per-domain `fcntl` lock next to the store; they are run by
   hand on a login node, never from jobs (the user decided against self-registering jobs: concurrent metadata writes are
   too unpredictable). Arrays: data `(sim, lead_time[, bottom_top], y, x)` float32, chunks `(1, 1[, nz], ty, tx)`,
   shards `(1, shard_len[, nz], ceil-to-tile y, x)`, `.` chunk-key separator, fill NaN, codecs from `encoding.py` (attrs
   `encoding` = config, compared at preflight); static `XLAT`/`XLONG`/`static_vars`/`hp_ipix` (order 23); `lead_time`
   (int seconds, xarray decodes timedelta), `time`, `sim_name`, `sim_begin`, `sim_settings` (JSON), `written` mask
   chunked `(1, shard_len)`. `layout.py` holds all names/dims/constants (incl. `SIM_LOCK`, `MANIFEST`), used as
   `L.WRITTEN` etc. (`from ...zarr_store import layout as L`), and the zarr helpers, imported by name (`open_root`,
   `open_domain_group`, `get_data_arrays`, `sim_index`, `check_schema`, locks); `read.py` has the xarray counterparts
   (`open_domain`, `get_data_vars`). `write.py::session` =
   preflight (variables == `variables` minus static/coords, static_vars, tile, encodings, sim allocated, input files on
   the lead grid, after `begin`, aligned with shards, no shard twice) + `fcntl` sim lock in the work dir; `ZarrWriter`
   checks each write (times, variables, dims, `XLAT`/`XLONG`/static of the frames equal to the stored ones), maps frame
   times to lead indices, writes each variable's region and sets `written` last (commit); `is_done` = all input frames
   written. Blosc runs single-threaded in writers (set in `ZarrWriter`, not at import, so readers keep Blosc threads).
   Readers open the domain dir as store (xarray's `group=` wants root consolidated metadata).
   `store/ingest.py::IngestStage(src=NetCDFStore, src_dir, store=ZarrStore)` copies netCDF output into a store (named
   `store` like `PostProcStage.store`, so init-domain/alloc-sims/session/writer are shared; it provides `stored_vars(s)`
   and `output_frame(f, i)` from the files); workers write whole files via `NetCDFStore.read_frames` (lazy, expands the
   scalar `time` of old single-frame files). `NetCDFStore.sims_root` maps to `<sims_root>/<sim name>/<work dir>`.
   `zarr_store/read.py` (`open_domain` sorted by `sim_begin`, restricted to the manifest of a copy; `hp_index`,
   `select_cells`), `verify.py` (`store verify`), `pull.py` (`store pull`: two rclone passes with filter files, then
   re-consolidates the copy and merges `.wrf-massive-pull.json`). `viewer.py` (`store view`, `viewer` extra = `store` +
   streamlit) is a streamlit script; the CLI `os.execv`s `python -m streamlit run <viewer.py> -- PATH` (a long-running
   server, so not `run_cmd_logged`) and finds the file with `find_spec` without importing it (streamlit decorators
   outside a script run warn). Axes are two dims (pcolormesh) or a dim and `(values)` (line); a manual range is a range
   slider computed from the current data only when toggled on; its value is kept in `keep.<key>` in session state
   (slider bounds grow to include it, so it survives other frames and widget resets) and dropped when toggled off;
   `_read` caches slices with `st.cache_data`. `test_viewer` drives it with `streamlit.testing.v1.AppTest`.
   `run_cmd_logged(capture_stdout=True)` returns stdout. `tests/test_zarr_store.py` shares one written store (module
   fixture `written`: 2 sims, serial + parallel, lossy encodings, netCDF reference in an old-workspace layout) for
   writing, ingest, pull, verify and CLI tests; tests that change a store use their own or a copy. Open stores in tests
   with `open_domain(..., chunks=None)` (dask over the tiny test chunks is slow).

`stages/misc/` has small standalone stages: `MarkDone` (writes `.done`), plus `array.py`/`gc.py` helpers.
`StageArray` runs several substages inside one job (one SLURM allocation). It overrides `tmp_work_dir` only:
`tmp_work_root` set on the array applies to its *substages* (never to the array's own `work_dir`, which defaults to
`sim_dir`); a substage without an array-level root falls back to its own `tmp_work_root`, so substages can also be
relocated individually. A `contextlib.ExitStack` enters all of them up front so teardown happens only after *all*
substages have run — a later substage can then consume an earlier one's output while both are still on fast storage
(this is what the production `wrf` → `cn2` array relies on, and it is why the array cannot simply enter each
substage's context around its own `setup`/`run`). The stack also unwinds correctly when a substage raises. Roots are
passed as `tmp_work_dir(root=...)` keyword arguments rather than written onto the substages, because the same stage
instances are shared with other pipelines; per-substage behaviour (`tmp_teardown_globs`, `tmp_skip_teardown`) is
configured on the substages themselves. A substage that cannot be relocated is warned about and left in place.

## Which variables ungrib/WPS actually needs

Determined by the Vtable files linked in `run_wps.sh` — this is the authoritative list for any new forcing-data
source (CDS request `variable` lists, ARCO Zarr variable selection, etc. must cover these):

- **`Vtable.CERRA`** (`stages/wps/Vtable.CERRA`, ships in this repo) — pressure-level profile (level type `100`):
  `T`, `U`, `V`, `RH`, geopotential/height; near-surface single-level (level types `105`/`1`): `T2`, `U10`, `V10`,
  `RH2`, surface pressure, MSL pressure, land-sea mask, orography (`SOILHGT`), skin temperature, snow depth
  (physical + water-equivalent). This maps directly onto CERRA's mirrored file kinds: `PRES` = profile (pressure
  levels), `U10_V10` + `SFC` (+ `soil`, time-invariant/static) = single-level.
- **`Vtable.ERA-interim.pl`** (ships with the WPS submodule, `ungrib/Variable_Tables/`, used unmodified for ERA5) —
  pressure-level profile: `T`, `U`, `V`, `RH`/specific humidity, geopotential; single-level: `U10`, `V10`, `T2`,
  dewpoint/`RH2`, MSL/surface pressure, skin temp, sea ice, SST, snow (depth/density/water-equivalent), land-sea
  mask; plus 4 soil layers of soil temperature and moisture (`ST000007`...`ST100289`, `SM000007`...`SM100289`).

Net takeaway for a new download stage: split any new source into a **profile / pressure-level** request (temp,
u/v wind, humidity, geopotential across levels) and a **single-level** request (2m/10m fields, surface pressure,
MSL pressure, skin temp, snow, soil, land-sea mask, orography) — this split already exists in CERRA's file naming
(`PRES` vs `U10_V10`/`SFC`/`soil`) and lines up with how CDS/ARCO datasets are split (`reanalysis-*-pressure-levels`
vs `reanalysis-*-single-levels`).

## Running things

```bash
uv sync                                           # install/refresh env (installs the `wrf-massive` command)
wrf-massive init /path/to/my_ws && cd /path/to/my_ws   # new workspace from the template; set paths in env_local.yaml
wrf-massive init-sims simulations.py sim_test     # create sim_dir test_1 (in the workspace root) from a Simulation
wrf-massive run test_1                            # run all stages locally
wrf-massive run --stages wps test_1               # run a subset of stages
wrf-massive teardown --stages wps test_1          # force work dirs back from tmp storage (--all ignores globs)
wrf-massive submit test_1                        # submit each stage as its own sbatch job (job_file of env file)
```

`uv sync` installs everything except `wrf-python`; `uv sync --extra postproc` adds it (needs a Fortran compiler).
Without it, `tests/test_postproc_stage.py` is skipped via `pytest.importorskip("wrf")`.

Tests: `uv run pytest`. See `tests/fixtures.py` for the `StageA`/`StageB` test-double pattern and
`simple_simulation` fixture used to exercise `Stage`/`Pipeline` behavior without real WRF/WPS binaries.

## Conventions to follow when extending this codebase

- New stages: subclass `Stage`, implement all four abstract methods, use `TPath`/`TPathExists`/`TPathMkdir` for path
  fields, keep it a `pydantic.BaseModel` (so it's YAML-serializable and CLI/pipeline-composable like existing
  stages), and prefer a `.done`-marker-friendly, idempotent `setup()`/`run()`.
- Keep `wrf_massive` project-agnostic; anything specific to a particular WRF study/domain goes in a workspace
  (created with `wrf-massive init`), not in `src/wrf_massive`.
- `src/wrf_massive/third_party/` holds vendored files that must stay unchanged except for the added copyright
  information: don't edit or format them (black/ruff exclude the dir; attribution also in CITATION.cff). Wrap them
  instead — `plotting.plot_domain_nml` runs `plot_domains.py` via `runpy.run_module(..., run_name="__main__")` with its
  arguments in `sys.argv`, since the script only has a `__main__` block. Our defaults (`-n NAMELIST`, `-s domains.png`)
  go before the user's options, so argparse's last-wins lets those override them.
- Don't hand-roll subprocess calls; use `stages/utils.py::run_cmd_logged` (handles logging + non-zero exit) and
  `render_template`/`load_wps_wrf_namelist_tmpl` for Jinja2 rendering.
- Match the existing `forcing` stage naming/shape (`Pull<Source>Stage`) if adding new forcing-data stages, so they
  drop into `pipeline.py` the same way `PullCerraStage` does today.
