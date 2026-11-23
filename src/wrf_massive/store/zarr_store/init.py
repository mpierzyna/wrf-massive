# SPDX-FileCopyrightText: 2026 Maximilian Pierzyna
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""`init-domain` (create the store and a domain group from one sim's output) and `alloc-sims` (append sims to a
domain). Both write metadata only and know nothing about stages: the CLI hands over the store config, the sims and,
for `init-domain`, the sim's input files and a function returning one output frame as it will be written."""

from __future__ import annotations

import contextlib
import datetime
import importlib.metadata
import json
import math
import pathlib
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import xarray as xr
import zarr

from wrf_massive.store.frames import frame_times
from wrf_massive.store.zarr_store import layout as L
from wrf_massive.store.zarr_store.encoding import Lossless
from wrf_massive.store.zarr_store.layout import (
    check_schema,
    domain_lock_path,
    exclusive_lock,
    get_data_arrays,
    jsonable,
    open_domain_group,
    open_root,
)
from wrf_massive.store.zarr_store.store import ZarrStore

if TYPE_CHECKING:
    from wrf_massive.base import Simulation


_DROP_ATTRS = {"stagger", "coordinates", "projection", "MemoryOrder", "FieldType", "_FillValue", "missing_value"}


def init_domain(
    store: ZarrStore,
    s: Simulation,
    inputs: list[pathlib.Path],
    read_frame: Callable[[pathlib.Path], xr.Dataset],
    dry_run: bool = False,
) -> list[str]:
    """Create domain `store.domain` (and the store if needed) from the output of sim `s`, with no sims yet (add them
    with `alloc_sims`). The input files `inputs` of `s` give the output interval and the frames per file (the shard
    length); `read_frame(inputs[0])`, one output frame as it will be written, gives the variables, dims, attrs, grid
    and static fields. Does nothing if the domain exists. Returns what was (or, with `dry_run`, would be) done.
    """
    path = store.abs_path
    report: list[str] = []
    with _domain_lock(store, "init-domain", dry_run):
        if (path / store.domain / "zarr.json").exists():
            template = open_domain_group(path, store.domain).attrs.get("template")
            return [f"Domain '{store.domain}' exists already (template {template}): nothing to do."]
        store_exists = (path / "zarr.json").exists()
        if store_exists:
            check_schema(open_root(path), f"Store {path}")
        if not inputs:
            raise ValueError(
                f"{s.name} has no output to take the domain's layout from (postproc: wrfout aux files; ingest: netCDF "
                f"output). Give a sim that has."
            )

        interval_s, shard_len = _file_structure(inputs)
        spec = _DomainSpec(store, s, read_frame(inputs[0]), inputs[0], interval_s, shard_len)
        if not store_exists:
            report.append(f"Store {path} does not exist -> creating (schema {L.SCHEMA_VERSION})")
        report.append(f"Domain '{store.domain}' does not exist -> creating from template {inputs[0]}")
        report.append(f"-> {spec.summary()}")
        if spec.unused_encoding:
            report.append(f"-> encoding given for variables not in this domain's output: {spec.unused_encoding}")
        if not dry_run:
            if not store_exists:
                open_root(path, mode="w-").attrs.update(
                    schema_version=L.SCHEMA_VERSION, created_by=f"wrf-massive {_version()}"
                )
            _create_domain(store, spec)
            _consolidate(store)
            report += _encoding_differences(store)
    return report


def alloc_sims(store: ZarrStore, sims: list[Simulation], dry_run: bool = False) -> list[str]:
    """Append the sims not yet in domain `store.domain`. Needs only the sims' configuration, not their output. Returns
    what was (or, with `dry_run`, would be) done."""
    path = store.abs_path
    with _domain_lock(store, "alloc-sims", dry_run):
        if not (path / store.domain / "zarr.json").exists():
            raise ValueError(
                f"Domain '{store.domain}' is not in the store {path}. Create it first with `wrf-massive store "
                f"init-domain -s <stage> <one sim dir with output>`."
            )
        group = open_domain_group(path, store.domain)
        check_schema(group, f"Domain '{store.domain}' of {path}")
        existing = set(group["sim_name"][:])
        n_lead, interval_s = group.attrs["n_lead"], group.attrs["interval_s"]

        sims = list({s.name: s for s in sims}.values())  # unique, in order
        new = [s for s in sims if s.name not in existing]
        for s in new:
            n = (s.end - s.begin).total_seconds() / interval_s + 1
            if n != n_lead:
                raise ValueError(
                    f"{s.name}: {s.begin} .. {s.end} gives {n:g} lead times at {interval_s} s, the domain has {n_lead}."
                )
        skipped = [s.name for s in sims if s.name in existing]
        report = [
            f"Appending {len(new)} sim(s) to domain '{store.domain}'"
            + (f" ({len(skipped)} already present: {', '.join(skipped)})" if skipped else "")
        ]
        if new and not dry_run:
            _append_sims(open_domain_group(path, store.domain, mode="r+"), new)
            _consolidate(store)
    return report


def _file_structure(inputs: list[pathlib.Path]) -> tuple[int, int]:
    """Interval between frames in seconds (from the first file with two frames) and the largest number of frames per
    file of a sim's input files."""
    times = [frame_times(f) for f in inputs]
    steps = [t[1] - t[0] for t in times if len(t) > 1]
    if not steps:
        raise ValueError(f"None of the {len(inputs)} input file(s) has two frames to take the interval from.")
    return int(steps[0] / np.timedelta64(1, "s")), max(len(t) for t in times)


def _domain_lock(store: ZarrStore, what: str, dry_run: bool) -> contextlib.AbstractContextManager:
    """Serializes metadata writes of one domain (none in a dry run, which writes nothing)."""
    if dry_run:
        return contextlib.nullcontext()
    return exclusive_lock(domain_lock_path(store.abs_path, store.domain), f"{what} of '{store.domain}'")


def _consolidate(store: ZarrStore) -> None:
    with warnings.catch_warnings():  # "not part of the Zarr format 3 specification" (yet): known
        warnings.filterwarnings("ignore", message="Consolidated metadata is currently not part")
        zarr.consolidate_metadata(store=str(store.abs_path), path=store.domain)


def _version() -> str:
    try:
        return importlib.metadata.version("wrf_massive")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


class _DomainSpec:
    """Everything a new domain group is created from: the template frame `ds` (taken from file `source` of sim `s`),
    and the shapes, dims and attrs of all arrays derived from it."""

    def __init__(
        self, store: ZarrStore, s: Simulation, ds: xr.Dataset, source: pathlib.Path, interval_s: int, shard_len: int
    ):
        self.ds, self.source, self.warmup_h = ds, source, s.warmup_h
        self.interval_s = interval_s
        self.n_lead = int((s.end - s.begin).total_seconds() // interval_s + 1)
        self.shard_len = shard_len
        self.ny, self.nx = ds.sizes["south_north"], ds.sizes["west_east"]
        self.nz = ds.sizes.get("bottom_top")

        for c in L.COORDS_2D:
            if c not in ds.variables:
                raise ValueError(f"The template has no '{c}' (needed as static coordinate).")
        missing_static = [v for v in store.static_vars if v not in ds.data_vars]
        if missing_static:
            raise ValueError(f"static_vars {missing_static} are not in the stage's output.")
        static_enc = [v for v in store.encoding if v in store.static_vars]
        if static_enc:
            raise ValueError(f"encoding given for static_vars {static_enc}, which are always stored lossless.")
        # A project may share one encoding for the union of its domains' variables: absent ones are only reported
        self.unused_encoding = [v for v in store.encoding if v not in ds.data_vars]

        self.data: dict[str, tuple[str, ...]] = {}  # name -> store dims
        self.static: list[str] = []
        for v in ds.data_vars:
            dims = ds[v].dims
            if v in store.static_vars:
                if dims[-2:] != L.FRAME_STATIC_DIMS or len(dims) > 3:
                    raise ValueError(f"static var '{v}' has dims {dims}, expected (time,) south_north, west_east.")
                self.static.append(v)
            elif dims in L.FRAME_DIMS:
                self.data[v] = L.FRAME_DIMS[dims]
            else:
                raise ValueError(
                    f"'{v}' has dims {dims}; the store holds (time, bottom_top, south_north, west_east) or "
                    f"(time, south_north, west_east). Destagger staggered dims in postproc, e.g. "
                    f"('{v}', '{next((d for d in dims if d.endswith('_stag')), 'bottom_top_stag')}'), or list a "
                    f"time-invariant variable in static_vars."
                )

    def summary(self) -> str:
        n3 = sum(len(d) == 5 for d in self.data.values())
        return (
            f"{len(self.data)} variables ({n3} 3D, {len(self.data) - n3} 2D), {len(self.static)} static, "
            f"grid {self.ny} x {self.nx}, {self.nz} levels, {self.n_lead} lead times every {self.interval_s} s, "
            f"{self.shard_len} per shard"
        )


def _create_domain(store: ZarrStore, spec: _DomainSpec) -> None:
    ds = spec.ds
    group = open_root(store.abs_path, mode="r+").create_group(store.domain)
    group.attrs.update(
        schema_version=L.SCHEMA_VERSION,
        domain=store.domain,
        interval_s=spec.interval_s,
        n_lead=spec.n_lead,
        shard_len=spec.shard_len,
        tile=list(store.tile),
        warmup_h=spec.warmup_h,
        static_vars=list(store.static_vars),
        created_by=f"wrf-massive {_version()}",
        template=str(spec.source),
        wrf_attrs=jsonable(ds.attrs),
    )
    ty, tx = store.tile
    sy, sx = math.ceil(spec.ny / ty) * ty, math.ceil(spec.nx / tx) * tx  # shards must be a multiple of chunks
    coords = "time " + " ".join(L.COORDS_2D)
    for v, dims in spec.data.items():
        enc = store.encoding_of(v)
        three_d = len(dims) == 5
        chunks = (1, 1, spec.nz, ty, tx) if three_d else (1, 1, ty, tx)
        shards = (1, spec.shard_len, spec.nz, sy, sx) if three_d else (1, spec.shard_len, sy, sx)
        shape = (0, spec.n_lead, *chunks[2:-2], spec.ny, spec.nx)
        attrs = {k: a for k, a in jsonable(ds[v].attrs).items() if k not in _DROP_ATTRS}
        group.create_array(
            v,
            shape=shape,
            chunks=chunks,
            shards=shards,
            dtype="float32",
            fill_value=np.nan,
            dimension_names=dims,
            chunk_key_encoding=L.CHUNK_KEYS,
            attributes={**attrs, "coordinates": coords, "encoding": enc.model_dump()},
            **enc.codecs(),
        )

    # Static fields (incl. lat/lon), stored once
    lossless = Lossless()
    for v in [*L.COORDS_2D, *spec.static]:
        values = ds[v].values
        values = values.reshape(values.shape[-2:]) if values.ndim > 2 else values  # first (only) frame
        attrs = {k: a for k, a in jsonable(ds[v].attrs).items() if k not in _DROP_ATTRS}
        group.create_array(
            v, data=values.astype("float32"), dimension_names=L.STATIC_DIMS, attributes=attrs, **lossless.codecs()
        )
    group.create_array(
        "hp_ipix",
        data=_hp_ipix(ds["XLAT"].values, ds["XLONG"].values),
        dimension_names=L.STATIC_DIMS,
        attributes={
            "order": L.HP_ORDER,
            "indexing_scheme": "nested",
            "source": "XLAT/XLONG (float32, cast to float64)",
            "description": "HEALPix cell of each grid point; coarser order o: hp_ipix >> 2 * (order - o)",
        },
        **lossless.codecs(),
    )

    # Coordinates and per-sim metadata
    lead = np.arange(spec.n_lead, dtype="int64") * spec.interval_s
    group.create_array(
        "lead_time",
        data=lead,
        dimension_names=("lead_time",),
        attributes={"units": "seconds", "dtype": "timedelta64[s]"},
    )
    per_sim = dict(dimension_names=("sim",), chunks=(L.SIM_CHUNK,))
    time_attrs = {"units": L.TIME_UNITS, "calendar": "proleptic_gregorian"}
    group.create_array("sim_name", shape=(0,), dtype=str, fill_value="", **per_sim)
    group.create_array("sim_begin", shape=(0,), dtype="int64", fill_value=0, attributes=time_attrs, **per_sim)
    group.create_array("sim_settings", shape=(0,), dtype=str, fill_value="", **per_sim)
    group.create_array(
        "time",
        shape=(0, spec.n_lead),
        chunks=(L.SIM_CHUNK, spec.n_lead),
        dtype="int64",
        fill_value=0,
        dimension_names=("sim", "lead_time"),
        attributes={**time_attrs, "description": "valid time"},
    )
    # One chunk per (sim, shard): owned by the worker that writes the shard, like the data
    group.create_array(
        L.WRITTEN,
        shape=(0, spec.n_lead),
        chunks=(1, spec.shard_len),
        dtype="bool",
        fill_value=False,
        dimension_names=("sim", "lead_time"),
        chunk_key_encoding=L.CHUNK_KEYS,
        attributes={"description": "frame [sim, lead_time] completely written (commit mask)"},
    )


def _hp_ipix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    import healpy

    lat, lon = (a.reshape(a.shape[-2:]).astype("float64") for a in (lat, lon))
    return healpy.ang2pix(2**L.HP_ORDER, lon, lat, nest=True, lonlat=True).astype("uint64")


def _append_sims(group: zarr.Group, sims: list[Simulation]) -> None:
    n0 = group["sim_name"].shape[0]
    n1 = n0 + len(sims)
    for _, arr in group.arrays():
        dims = arr.metadata.dimension_names
        if dims and dims[0] == "sim":
            arr.resize((n1, *arr.shape[1:]))  # metadata only, existing chunks are untouched
    epoch = datetime.datetime(1970, 1, 1)
    begins = np.array([int((s.begin - epoch).total_seconds()) for s in sims], dtype="int64")
    group["sim_name"][n0:n1] = np.array([s.name for s in sims], dtype=object)
    group["sim_begin"][n0:n1] = begins
    group["sim_settings"][n0:n1] = np.array([json.dumps(s.settings, sort_keys=True) for s in sims], dtype=object)
    group["time"][n0:n1] = begins[:, None] + group["lead_time"][:][None, :]


def _encoding_differences(store: ZarrStore) -> list[str]:
    """Warnings for variables another domain of the store encodes differently."""
    root = open_root(store.abs_path)
    mine = open_domain_group(store.abs_path, store.domain)
    messages = []
    for other in sorted(set(root.group_keys()) - {store.domain}):
        group = root[other]
        for v in set(get_data_arrays(mine)) & set(get_data_arrays(group)):
            a, b = mine[v].attrs.get("encoding"), group[v].attrs.get("encoding")
            if a != b:
                messages.append(f"WARNING: '{v}' is encoded as {a} here but as {b} in domain '{other}'.")
    return messages
