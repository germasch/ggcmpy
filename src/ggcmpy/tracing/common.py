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

The columns of a row are id, time, x, y, z, u0, u1, u2, state, for particles and
guiding centers alike, and the GCA bit of state says how to read them:

    particle row        (x, y, z) the position, (u0, u1, u2) = (ux, uy, uz) the
                        normalized momentum u = gamma v / c
    guiding-center row  (x, y, z) the guiding-center position, u0 = u_par = gamma
                        v_par / c, u1 = mu, the magnetic moment in units of m c^2 /
                        scale_B (dimensionless); u2 = phi, the gyrophase
                        (see guiding_center.py). to_guiding_center sets it
                        and gc_integrator advances it; a seed with NaN
                        there stays NaN

particle_u and gca_u read u of a frame, and check the GCA bit.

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

# the columns of u of a particle row: u0, u1, u2 = ux, uy, uz
U_COLUMNS = ["u0", "u1", "u2"]


def make_state(code: int = 0, *, gca: bool = False) -> int:
    """The state of a code (0 for a valid row, or a state member), with the GCA bit if gca."""
    return int(code) | (GCA if gca else 0)


def is_valid(code: Any) -> Any:
    """True for a valid row (no info), with or without the GCA bit."""
    return (np.asarray(code, dtype=int) >> INFO_SHIFT) == 0


def is_gca(code: Any) -> Any:
    """True for a guiding-center row (the GCA bit), False for a particle row."""
    return (np.asarray(code, dtype=int) & GCA) != 0


def info(code: Any) -> Any:
    """
    The info of a state without the GCA bit, to compare with the state members, e.g.
    info(df.state) == state.SNAPSHOT_HANDOFF.
    """
    return np.asarray(code, dtype=int) & ~GCA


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
    SNAPSHOT_HANDOFF = 8 << INFO_SHIFT  # right after a GCA <-> Boris switch


def require_state(df: Any, *, gca: bool, who: str) -> None:
    """
    Check the rows of a seed: they need a state column, and its GCA bit must be set
    for guiding centers (gca=True) or clear for particles. who names the caller.
    """
    if "state" not in df:
        msg = f"{who}: rows need a state column"
        raise ValueError(msg)
    gca_rows = is_gca(df["state"])
    if np.any(gca_rows != gca):
        kind = "guiding-center (GCA bit set)" if gca else "particle (GCA bit clear)"
        msg = f"{who}: all rows must be {kind} rows"
        raise ValueError(msg)


def particle_u(df: Any, who: str = "particle_u") -> np.ndarray:
    """
    u = (ux, uy, uz) = (u0, u1, u2) of particle rows, as an (n, 3) array. The rows need
    a state column with the GCA bit clear; who names the caller in the error.
    """
    require_state(df, gca=False, who=who)
    return np.asarray(df[U_COLUMNS], dtype=float)


def gca_u(df: Any, who: str = "gca_u") -> np.ndarray:
    """
    (u_par, mu) = (u0, u1) of guiding-center rows, as an (n, 2) array. The rows need a
    state column with the GCA bit set; who names the caller in the error. u2 is not
    read.
    """
    require_state(df, gca=True, who=who)
    return np.asarray(df[U_COLUMNS[:2]], dtype=float)


def mark_snapshot(codes: np.ndarray | int, c: state) -> np.ndarray:
    """
    State of snapshot rows: valid rows get c as info, and keep their GCA bit. Rows
    that have info already (a stopped particle) keep it.
    """
    codes = np.asarray(codes, dtype=int)
    marked = (codes & GCA) | int(c)
    return np.where(is_valid(codes), marked, codes)


Event = Callable[[float, np.ndarray], int]
