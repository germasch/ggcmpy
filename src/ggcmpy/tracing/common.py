"""
common.py

State of the rows of a trajectory, shared by the Boris and guiding-center integrators,
and the type of stopping events. The C++ state_type uses the same bits (particle.hxx).

The state is one integer, with the same layout for particle and guiding-center rows and
for stopped and snapshot rows:

    bit 0         GCA: 1 for a guiding-center row, 0 for a particle row
    bit 1         TERMINAL: 1 if the row stops the trajectory (later integration ignores it)
    bits 2 and up info: the reason, a state member: for a TERMINAL row, why the
                  trajectory stopped; otherwise, why the row is a snapshot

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


def make_state(code: int = 0, *, gca: bool = False) -> int:
    """The state of a code (0 for a valid row, or a state member), with the GCA bit if gca."""
    return int(code) | (GCA if gca else 0)


class state(IntEnum):
    """
    State of a row, for particles and guiding centers alike, and for snapshots. A
    guiding-center row has the GCA bit set as well, e.g. state.VALID | GCA. The values
    are already shifted into place: a terminal reason has TERMINAL set, a snapshot
    reason does not. The values are unique across both uses.
    """

    VALID = 0  # the trajectory continues
    # B, E or JB is not finite: left the domain, or inside the inner sphere
    FIELD_INVALID = (1 << INFO_SHIFT) | TERMINAL
    # |E_perp| >= c B, |dX/dt| >= c, or rho / L >= eps_max
    GCA_VIOLATED = (2 << INFO_SHIFT) | TERMINAL
    SOLVER_FAILED = (3 << INFO_SHIFT) | TERMINAL  # the ODE solver failed
    OUT_OF_BOUNDS = (4 << INFO_SHIFT) | TERMINAL  # outside the box of a box_event
    INSIDE_RADIUS = (5 << INFO_SHIFT) | TERMINAL  # |r| < R, for a radius_event
    SNAPSHOT_INTERVAL = 6 << INFO_SHIFT  # at a fixed interval of steps or time
    SNAPSHOT_EQUATOR = 7 << INFO_SHIFT  # at a crossing of z = 0


def mark_snapshot(codes: np.ndarray | int, c: state) -> np.ndarray:
    """
    State of snapshot rows: TERMINAL rows keep their reason; the others get c as info,
    and keep their GCA bit.
    """
    codes = np.asarray(codes, dtype=int)
    marked = (codes & GCA) | int(c)
    return np.where(codes & TERMINAL, codes, marked)


Event = Callable[[float, np.ndarray], int]
