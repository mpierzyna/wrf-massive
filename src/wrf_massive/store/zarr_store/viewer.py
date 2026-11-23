# SPDX-FileCopyrightText: 2026 Maximilian Pierzyna
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""`store view`: minimal streamlit app to look at the variables of a store or a copy of it.

Run with `streamlit run viewer.py -- STORE_PATH` (what `wrf-massive store view` does). Each axis of the plot is a dim
of the variable or its values: two dims give a map (pcolormesh), a dim and the values a line. The other dims are fixed
by sliders.
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import xarray as xr

from wrf_massive.store.zarr_store import layout as L
from wrf_massive.store.zarr_store.read import open_domain, read_manifest

VALUES = "(values)"
CMAPS = ["viridis", "magma", "cividis", "turbo", "RdBu_r", "coolwarm", "terrain", "Greys_r"]


def domains(path: pathlib.Path) -> list[str]:
    manifest = read_manifest(path)
    return sorted(
        d.name for d in path.iterdir() if (d / "zarr.json").exists() and (manifest is None or d.name in manifest)
    )


def variables(ds: xr.Dataset) -> list[str]:
    """Data and static variables (everything but coordinates and bookkeeping), case-insensitively sorted."""
    return sorted((v for v in ds.data_vars if v not in L.NON_DATA), key=str.lower)


@st.cache_resource
def _open(path: str, domain: str) -> xr.Dataset:
    return open_domain(path, domain, chunks=None)


@st.cache_data(max_entries=32, show_spinner="Reading...")
def _read(path: str, domain: str, var: str, sel: tuple[tuple[str, int], ...]) -> np.ndarray:
    return _open(path, domain)[var].isel(dict(sel)).values


def _coord(ds: xr.Dataset, dim: str) -> tuple[np.ndarray, str]:
    """Axis values and label of a dim: lead time in hours, indices otherwise."""
    if dim == "lead_time":
        return ds["lead_time"].values / np.timedelta64(1, "h"), "lead time [h]"
    if dim == "sim":
        return np.arange(ds.sizes[dim]), "sim (index, sorted by begin)"
    return np.arange(ds.sizes[dim]), dim


def _label(ds: xr.Dataset, dim: str, i: int, sel: dict[str, int]) -> str:
    """Slider label of index `i` of `dim`: sim name, valid time of the lead time, index otherwise."""
    if dim == "sim":
        return str(ds["sim_name"].values[i])
    if dim == "lead_time":
        h = ds["lead_time"].values[i] / np.timedelta64(1, "h")
        if "sim" not in sel:  # sim on an axis: the valid time differs between sims
            return f"+{h:g} h"
        t = ds["time"].values[sel["sim"], i]
        done = "" if ds[L.WRITTEN].values[sel["sim"], i] else " (not written)"
        return f"+{h:g} h, {np.datetime_as_string(t, unit='m')}{done}"
    return str(i)


def _range_slider(label: str, values: np.ndarray, log: bool, key: str) -> tuple[float | None, float | None]:
    """Two-ended slider over the range of `values` (in log10 if `log`). The range is only computed here, so callers
    only call this when the axis is set manually. Within a session, the chosen range is kept (the slider's bounds grow
    to include it) while `values` change, e.g. when stepping through frames, so frames can be compared."""
    rng = _auto_range(values, log)
    if rng is None:
        st.caption(f"{label}: no finite values" + (" > 0" if log else ""))
        return None, None
    lo, hi = (float(v) for v in (np.log10(rng) if log else rng))
    keep = f"keep.{key}.{'log' if log else 'lin'}"  # survives slider resets when its bounds change
    value = st.session_state.get(keep, (lo, hi))
    lo, hi = min(lo, value[0]), max(hi, value[1])
    hi = hi if hi > lo else lo + 1  # constant field
    fmt = "10^%.2f" if log else "%.4g"
    value = st.slider(label, lo, hi, value=value, step=(hi - lo) / 200, format=fmt, key=f"{keep}.slider")
    st.session_state[keep] = value
    return tuple(10**v for v in value) if log else value


def _auto_range(data: np.ndarray, log: bool) -> tuple[float, float] | None:
    finite = data[np.isfinite(data) & (data > 0 if log else True)]
    return (float(finite.min()), float(finite.max())) if finite.size else None


def main(path: pathlib.Path) -> None:
    st.set_page_config(page_title="wrf-massive store", layout="wide")
    sb = st.sidebar
    sb.caption(str(path))
    domain = sb.selectbox("Domain", domains(path))
    if domain is None:
        st.error(f"No domains in {path}.")
        return
    ds = _open(str(path), domain)
    var = sb.selectbox("Variable", variables(ds))
    da = ds[var]
    dims = list(da.dims)
    units = da.attrs.get("units", "")
    vlabel = f"{var} [{units}]" if units else var

    # Axes: two dims (map) or one dim and the values (line)
    choices = [*dims, VALUES]
    default_x, default_y = ("x", "y") if {"x", "y"} <= set(dims) else (dims[-1], VALUES)
    cx, cy = sb.columns(2)
    xdim = cx.selectbox("x axis", choices, index=choices.index(default_x), key=f"xaxis.{var}")
    ydim = cy.selectbox("y axis", choices, index=choices.index(default_y), key=f"yaxis.{var}")
    if xdim == ydim:
        st.error("x and y axis must differ.")
        return
    if VALUES not in (xdim, ydim) and len(dims) < 2:
        st.error(f"{var} has only one dim; use {VALUES} for the other axis.")
        return

    # The other dims are fixed
    sel: dict[str, int] = {}
    for d in dims:
        if d in (xdim, ydim):
            continue
        n = ds.sizes[d]
        if n == 1:
            sel[d] = 0
            continue
        default = 0
        if d == "lead_time":  # first written frame of the sim
            written = np.flatnonzero(ds[L.WRITTEN].values[sel.get("sim", 0)])
            default = int(written[0]) if written.size else 0
        sel[d] = sb.select_slider(
            d, options=range(n), value=default, format_func=lambda i, d=d: _label(ds, d, i, sel), key=f"sel.{d}"
        )
    if VALUES in (xdim, ydim) and len(dims) - len(sel) != 1:
        st.error("With a line plot, all dims but one must be fixed.")
        return

    data = _read(str(path), domain, var, tuple(sel.items()))

    # Log scales and ranges: automatic unless set manually (only then the data range is computed)
    is_map = VALUES not in (xdim, ydim)
    sb.divider()
    limits, logs = {}, {}
    axes = {"x": xdim, "y": ydim, **({"color": "color"} if is_map else {})}
    for axis, d in axes.items():
        c_log, c_man = sb.columns(2)
        logs[axis] = c_log.checkbox(f"log10 {axis}", key=f"log.{axis}")
        limits[axis] = (None, None)
        key = f"lim.{var}" if d in (VALUES, "color") else f"lim.{d}"
        if c_man.toggle(f"set {axis} range", key=f"manual.{axis}"):
            values = data if d in (VALUES, "color") else _coord(ds, d)[0]
            with sb:
                limits[axis] = _range_slider(f"{axis} range", values, logs[axis], key)
        else:  # turning manual off and on again starts from the full range
            for scale in ("lin", "log"):
                st.session_state.pop(f"keep.{key}.{scale}", None)
    log_x, log_y, log_c = logs["x"], logs["y"], logs.get("color", False)
    if is_map:
        cmap = sb.selectbox("Colormap", CMAPS, key=f"cmap.{var}")
    fig, ax = plt.subplots(figsize=(10, 6.5), layout="constrained")
    if is_map:
        if dims.index(ydim) > dims.index(xdim):
            data = data.T
        (xc, xl), (yc, yl) = _coord(ds, xdim), _coord(ds, ydim)
        vmin, vmax = limits["color"]
        if log_c and vmin is None:  # LogNorm's autoscale would include values <= 0
            vmin, vmax = _auto_range(data, True) or (1.0, 10.0)
        norm = mcolors.LogNorm(vmin, vmax) if log_c else mcolors.Normalize(vmin, vmax)
        plot_data = np.ma.masked_less_equal(data, 0) if log_c else data
        m = ax.pcolormesh(xc, yc, plot_data, norm=norm, cmap=cmap, shading="nearest")
        fig.colorbar(m, ax=ax, label=vlabel)
        if {xdim, ydim} == {"x", "y"} and not (log_x or log_y):
            ax.set_aspect("equal")
    else:
        dim = ydim if xdim == VALUES else xdim
        c, cl = _coord(ds, dim)
        xc, yc, xl, yl = (data, c, vlabel, cl) if xdim == VALUES else (c, data, cl, vlabel)
        ax.plot(xc, yc, ".-", ms=3, lw=1)
        ax.grid(alpha=0.3)
    ax.set(xlabel=xl, ylabel=yl, xscale="log" if log_x else "linear", yscale="log" if log_y else "linear")
    ax.set_xlim(*limits["x"])
    ax.set_ylim(*limits["y"])
    title = ", ".join(f"{d}={_label(ds, d, i, sel)}" for d, i in sel.items())
    ax.set_title(f"{domain}: {var}" + (f"\n{title}" if title else ""), fontsize=10)
    st.pyplot(fig)
    plt.close(fig)

    rng = _auto_range(data, False)
    st.caption(
        f"{var}{f' ({da.attrs[k]})' if (k := 'description') in da.attrs else ''}: "
        + (f"min {rng[0]:.4g}, max {rng[1]:.4g}, " if rng else "all NaN, ")
        + f"{np.isnan(data).sum()} of {data.size} NaN"
    )
    with st.expander("Variable"):
        st.text(repr(da))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]).absolute() if len(sys.argv) > 1 else pathlib.Path.cwd())
