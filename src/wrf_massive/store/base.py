# SPDX-FileCopyrightText: 2026 Maximilian Pierzyna
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Where post-processed output goes, independent of the stage that produces it.

A store model is configuration only: it is validated with the pipeline, serialized to YAML and pickled to the
post-processing workers. A stage hands it plain values: the sim, the stage's `work_dir` (as configured: relative to the
sim dir, or absolute), its input files and the names of its output variables. Runtime state (open files, temp files,
locks) lives in a `Writer`, created per input file inside the worker by `PostProcStore.writer`; checks and locks for
a whole simulation live in `PostProcStore.session`.
"""

from __future__ import annotations

import abc
import contextlib
import pathlib
from collections.abc import Iterator
from typing import TYPE_CHECKING

import pydantic
import xarray as xr

if TYPE_CHECKING:
    from wrf_massive.base import Simulation


class Writer(abc.ABC):
    """Writes the processed frames of one input file. Created by `PostProcStore.writer`, used inside its context."""

    @abc.abstractmethod
    def pending_frames(self, n: int) -> list[int]:
        """Frame indices out of the input file's `n` frames that still have to be processed and written."""

    @abc.abstractmethod
    def write(self, ds: xr.Dataset, i0: int) -> None:
        """Write `ds`, holding one or more consecutive frames that start at frame `i0` of the input file."""


class PostProcStore(pydantic.BaseModel, abc.ABC):
    """Where post-processed frames go. Subclasses set a unique `kind` literal (the discriminator in configs)."""

    model_config = pydantic.ConfigDict(extra="forbid")  # a typo in a store option must not be silently ignored

    kind: str

    @contextlib.contextmanager
    def session(
        self, s: Simulation, work_dir: pathlib.Path, inputs: list[pathlib.Path], variables: list[str]
    ) -> Iterator[None]:
        """Context around processing all `inputs` of simulation `s` into `variables`, entered once in the parent
        process before any input is processed: checks that everything can be written (fail fast) and holds locks for
        the whole run."""
        yield

    @abc.abstractmethod
    def is_done(self, s: Simulation, work_dir: pathlib.Path, inputs: list[pathlib.Path]) -> bool:
        """Whether the output of every input file of simulation `s` is complete."""

    @abc.abstractmethod
    @contextlib.contextmanager
    def writer(self, s: Simulation, work_dir: pathlib.Path, f: pathlib.Path) -> Iterator[Writer]:
        """Context with the `Writer` for input file `f`. Written frames are committed by `Writer.write` (zarr) or
        when the context is left without an exception (netCDF: the temp file is renamed)."""
