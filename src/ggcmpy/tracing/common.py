"""
common.py

State of the rows of a trajectory, shared by the Boris and guiding-center integrators,
and the type of stopping events. The C++ state_type uses the same bits (particle.hxx).

The state is one integer, with the same layout for particle and guiding-center rows and
for stopped and snapshot rows:

    bit 0         GCA: 1 for a guiding-center row, 0 for a particle row
    bit 1         TERMINAL: 1 if the row stops the trajectory (later integration ignores it)
    bits 2 and up info: for a TERMINAL row, the reason (reason); otherwise, the
                  reason that made the row a snapshot (reason), or 0

An event is a callable event(t, r) -> state, with r the position in the same units
as the particle positions (not scaled by scale_r). A result with TERMINAL set stops the
particle, and that result becomes its state. The events are in events.py, with C++
versions in openggcm/tracing/events.hxx.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import IntEnum

import numpy as np

GCA = 1
TERMINAL = 2
INFO_SHIFT = 2


class reason(IntEnum):
    """
    Info of a row, already shifted into place, so the values are state codes: for a
    TERMINAL row, why the trajectory stopped (with TERMINAL set); otherwise, why the
    row was recorded as a snapshot. The values are unique across both uses.
    """

    # B, E or JB is not finite: left the domain, or inside the inner sphere
    FIELD_INVALID = (1 << INFO_SHIFT) | TERMINAL
    # |E_perp| >= c B, |dX/dt| >= c, or rho / L >= eps_max
    GCA_VIOLATED = (2 << INFO_SHIFT) | TERMINAL
    SOLVER_FAILED = (3 << INFO_SHIFT) | TERMINAL  # the ODE solver failed
    OUT_OF_BOUNDS = (4 << INFO_SHIFT) | TERMINAL  # outside the box of a box_event
    INSIDE_RADIUS = (5 << INFO_SHIFT) | TERMINAL  # |r| < R, for a radius_event
    SNAPSHOT_INTERVAL = 6 << INFO_SHIFT  # at a fixed interval of steps or time
    SNAPSHOT_EQUATOR = 7 << INFO_SHIFT  # at a crossing of z = 0


def make_state(code: int = 0, *, gca: bool = False) -> int:
    """The state of a reason (or 0 for a valid row), with the GCA bit if gca."""
    return int(code) | (GCA if gca else 0)


class state(IntEnum):
    """
    State of a particle (Boris) row. A guiding-center row has the GCA bit set as well,
    e.g. state.VALID | GCA.
    """

    VALID = 0  # the trajectory continues
    FIELD_INVALID = int(reason.FIELD_INVALID)
    GCA_VIOLATED = int(reason.GCA_VIOLATED)
    SOLVER_FAILED = int(reason.SOLVER_FAILED)
    OUT_OF_BOUNDS = int(reason.OUT_OF_BOUNDS)
    INSIDE_RADIUS = int(reason.INSIDE_RADIUS)


def mark_snapshot(codes: np.ndarray | int, c: reason) -> np.ndarray:
    """
    State of snapshot rows: TERMINAL rows keep their reason; the others get c as info,
    and keep their GCA bit.
    """
    codes = np.asarray(codes, dtype=int)
    marked = (codes & GCA) | int(c)
    return np.where(codes & TERMINAL, codes, marked)


Event = Callable[[float, np.ndarray], int]
