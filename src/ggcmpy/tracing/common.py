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
    Info of a row: for a TERMINAL row, why the trajectory stopped; otherwise, why the
    row was recorded as a snapshot. The numbers are unique across both uses.
    """

    FIELD_INVALID = (
        1  # B, E or JB is not finite: left the domain, or inside the inner sphere
    )
    GCA_VIOLATED = 2  # |E_perp| >= c B, |dX/dt| >= c, or rho / L >= eps_max
    SOLVER_FAILED = 3  # the ODE solver failed
    OUT_OF_BOUNDS = 4  # outside the box of a box_event
    INSIDE_RADIUS = 5  # |r| < R, for a radius_event
    SNAPSHOT_INTERVAL = 6  # a snapshot at a fixed interval of steps or time
    SNAPSHOT_EQUATOR = 7  # a snapshot at a crossing of z = 0


def make_state(info: int = 0, *, terminal: bool = False, gca: bool = False) -> int:
    """The state integer for the given info, terminal and GCA bits."""
    return (
        (int(info) << INFO_SHIFT) | (TERMINAL if terminal else 0) | (GCA if gca else 0)
    )


class state(IntEnum):
    """
    State of a particle (Boris) row. A guiding-center row has the GCA bit set as well,
    e.g. state.VALID | GCA.
    """

    VALID = make_state()  # the trajectory continues
    FIELD_INVALID = make_state(reason.FIELD_INVALID, terminal=True)
    GCA_VIOLATED = make_state(reason.GCA_VIOLATED, terminal=True)
    SOLVER_FAILED = make_state(reason.SOLVER_FAILED, terminal=True)
    OUT_OF_BOUNDS = make_state(reason.OUT_OF_BOUNDS, terminal=True)
    INSIDE_RADIUS = make_state(reason.INSIDE_RADIUS, terminal=True)


def mark_snapshot(codes: np.ndarray | int, c: reason) -> np.ndarray:
    """
    State of snapshot rows: TERMINAL rows keep their reason; the others get c as info,
    and keep their GCA bit.
    """
    codes = np.asarray(codes, dtype=int)
    marked = (codes & GCA) | (int(c) << INFO_SHIFT)
    return np.where(codes & TERMINAL, codes, marked)


Event = Callable[[float, np.ndarray], int]
