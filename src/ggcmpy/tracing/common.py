"""
common.py

State of the rows of a trajectory, shared by the Boris and guiding-center integrators,
and the type of stopping events. The C++ state_type uses the same bits (particle.hxx).

The state is one integer, with the same layout for particle and guiding-center rows and
for snapshot rows:

    bit 0         GCA: 1 for a guiding-center row, 0 for a particle row
    bits 1 and up info: 0 for a valid row. For a particle row, anything else means the
                  trajectory has stopped, and the info is the reason. For a snapshot
                  row, the info is why the row was recorded.

An event is a callable event(t, r) -> state, with r the position in the same units
as the particle positions (not scaled by scale_r). A result with info set stops the
particle, and that result becomes its state. The events are in events.py, with C++
versions in openggcm/tracing/events.hxx.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import IntEnum
from typing import Any

import numpy as np

GCA = 1
INFO_SHIFT = 1


def make_state(code: int = 0, *, gca: bool = False) -> int:
    """The state of a code (0 for a valid row, or a state member), with the GCA bit if gca."""
    return int(code) | (GCA if gca else 0)


def is_valid(code: Any) -> Any:
    """True for a valid row (no info), with or without the GCA bit."""
    return (np.asarray(code, dtype=int) >> INFO_SHIFT) == 0


class state(IntEnum):
    """
    State of a row, for particles and guiding centers alike, and for snapshots. A
    guiding-center row has the GCA bit set as well, e.g. state.VALID | GCA. The values
    are already shifted into place, and unique across the terminal reasons and the
    snapshot reasons.
    """

    VALID = 0  # the trajectory continues
    # B, E or JB is not finite: left the domain, or inside the inner sphere
    FIELD_INVALID = 1 << INFO_SHIFT
    # |E_perp| >= c B, |dX/dt| >= c, or rho / L >= eps_max
    GCA_VIOLATED = 2 << INFO_SHIFT
    SOLVER_FAILED = 3 << INFO_SHIFT  # the ODE solver failed
    OUT_OF_BOUNDS = 4 << INFO_SHIFT  # outside the box of a box_event
    INSIDE_RADIUS = 5 << INFO_SHIFT  # |r| < R, for a radius_event
    SNAPSHOT_INTERVAL = 6 << INFO_SHIFT  # at a fixed interval of steps or time
    SNAPSHOT_EQUATOR = 7 << INFO_SHIFT  # at a crossing of z = 0


def require_state(df: Any, *, gca: bool, who: str) -> None:
    """
    Check the rows of a seed: they need a state column, and its GCA bit must be set
    for guiding centers (gca=True) or clear for particles. who names the caller.
    """
    if "state" not in df:
        msg = f"{who}: rows need a state column"
        raise ValueError(msg)
    is_gca = (np.asarray(df["state"], dtype=int) & GCA) != 0
    if np.any(is_gca != gca):
        kind = "guiding-center (GCA bit set)" if gca else "particle (GCA bit clear)"
        msg = f"{who}: all rows must be {kind} rows"
        raise ValueError(msg)


def mark_snapshot(codes: np.ndarray | int, c: state) -> np.ndarray:
    """
    State of snapshot rows: valid rows get c as info, and keep their GCA bit. Rows
    that have info already (a stopped particle) keep it.
    """
    codes = np.asarray(codes, dtype=int)
    marked = (codes & GCA) | int(c)
    return np.where(is_valid(codes), marked, codes)


Event = Callable[[float, np.ndarray], int]
