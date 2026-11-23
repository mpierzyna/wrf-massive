# SPDX-FileCopyrightText: 2026 Maximilian Pierzyna
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""NetCDFStore writer semantics on synthetic frames (no wrf-python needed)."""

import pathlib
import types

import numpy as np
import pandas as pd
import pydantic
import pytest
import xarray as xr

from wrf_massive.store.netcdf import NetCDFStore

INPUT = pathlib.Path("wrfout_aux_d01_2025-01-01_00:00:00")
N = 4
SIM = types.SimpleNamespace(sim_dir=pathlib.Path("/sims/sim_1"), name="sim_1")  # work dirs below are absolute


def _frames(n: int = N) -> xr.Dataset:
    rng = np.random.default_rng(0)
    time = pd.date_range("2025-01-01", periods=n, freq="h")
    return xr.Dataset(
        {
            "a": (("time", "bottom_top", "south_north", "west_east"), rng.random((n, 3, 4, 5), dtype=np.float32)),
            "b": (("time", "south_north", "west_east"), rng.random((n, 4, 5), dtype=np.float32)),
            "static": (("south_north", "west_east"), rng.random((4, 5), dtype=np.float32)),
        },
        coords={"time": time},
    )


def _write(store, work_dir, ds, chunks, fail_at=None):
    """Write `ds` through the store's writer in consecutive pieces of the given sizes."""
    with store.writer(SIM, work_dir, INPUT) as w:
        assert w.pending_frames(ds.sizes["time"]) == list(range(ds.sizes["time"]))
        i0 = 0
        for n in chunks:
            if fail_at == i0:
                raise RuntimeError("processing failed")
            w.write(ds.isel(time=slice(i0, i0 + n)), i0)
            i0 += n


@pytest.mark.parametrize("compression", [False, True])
def test_framewise_and_multiframe_writes_give_the_same_file(tmp_path, compression):
    """Single frames and several frames per write (as ingest does) give the dataset back, temp file removed."""
    ds = _frames()
    store = NetCDFStore(compression=compression, file_suffix="x")
    for chunks in ([1, 1, 1, 1], [2, 2], [1, 3], [N]):
        work_dir = tmp_path / "-".join(map(str, chunks))
        _write(store, work_dir, ds, chunks)

        (f_out,) = store.outputs(SIM, work_dir)
        assert f_out.name == "wrfout_aux_d01_2025-01-01_00-00-00_x.nc"
        xr.testing.assert_identical(xr.open_dataset(f_out).load(), ds)
        assert not list(work_dir.glob(".*"))  # temp file renamed
        assert store.is_done(SIM, work_dir, [INPUT])


def test_failed_or_incomplete_writes_leave_no_output(tmp_path):
    """A failure mid-file, leaving the writer with frames missing, or writing frames out of order: an error, and
    neither an output nor a temp file remains, so a re-run starts the file again."""
    store, ds = NetCDFStore(), _frames()
    with pytest.raises(RuntimeError, match="processing failed"):
        _write(store, tmp_path, ds, [1, 1, 1, 1], fail_at=2)
    with pytest.raises(RuntimeError, match="only 2 of 4 frames"), store.writer(SIM, tmp_path, INPUT) as w:
        w.pending_frames(N)
        w.write(ds.isel(time=slice(0, 2)), 0)
    with pytest.raises(ValueError, match="expected frame 0, got 1"), store.writer(SIM, tmp_path, INPUT) as w:
        w.pending_frames(N)
        w.write(ds.isel(time=slice(1, 2)), 1)
    assert not list(tmp_path.iterdir()) and not store.is_done(SIM, tmp_path, [INPUT])


def test_existing_output_is_skipped(tmp_path):
    """An existing output is complete by construction: nothing is pending and the file is left alone."""
    store = NetCDFStore()
    _write(store, tmp_path, _frames(), [N])
    (f_out,) = store.outputs(SIM, tmp_path)
    mtime = f_out.stat().st_mtime_ns
    with store.writer(SIM, tmp_path, INPUT) as w:
        assert w.pending_frames(N) == []
    assert f_out.stat().st_mtime_ns == mtime


def test_unknown_option_raises():
    with pytest.raises(pydantic.ValidationError, match="compresion"):
        NetCDFStore(compresion=False)
