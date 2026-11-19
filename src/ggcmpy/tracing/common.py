"""
common.py

State codes of test particles, and stopping events, shared by the Boris and
guiding-center integrators. The C++ state_type uses the same values.

An event is a callable event(t, r) -> state, with r the position in the same units
as the particle positions (not scaled by scale_r). Any result other than VALID stops
the particle, and that result becomes its state.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import IntEnum

import numpy as np


class state(IntEnum):
    """State of a particle after integration."""

    VALID = 0  # GCA holds, the particle is within the field data
    FIELD_INVALID = (
        1  # B, E or JB is not finite: left the domain, or inside the inner sphere
    )
    GCA_VIOLATED = 2  # |E_perp| >= c B, |dX/dt| >= c, or rho / L >= eps_max
    SOLVER_FAILED = 3  # the ODE solver failed
    OUT_OF_BOUNDS = 4  # outside the box of a box_event
    INSIDE_RADIUS = 5  # |r| < R, for a radius_event


Event = Callable[[float, np.ndarray], state]


def box_event(lower, upper) -> Event:
    """Event that returns OUT_OF_BOUNDS when r is outside the box [lower, upper]."""
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)

    def event(t: float, r: np.ndarray) -> state:  # noqa: ARG001 pylint: disable=unused-argument
        inside = bool(np.all(lo <= r) and np.all(r <= hi))
        return state.VALID if inside else state.OUT_OF_BOUNDS

    return event


def radius_event(radius: float) -> Event:
    """Event that returns INSIDE_RADIUS when |r| < radius."""

    def event(t: float, r: np.ndarray) -> state:  # noqa: ARG001 pylint: disable=unused-argument
        return state.VALID if np.linalg.norm(r) >= radius else state.INSIDE_RADIUS

    return event
