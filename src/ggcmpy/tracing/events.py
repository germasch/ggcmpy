"""
events.py

Stopping events for test particles. An event is called as event(t, r) and returns a
state code (ggcmpy.tracing.common.state), with r in the units of the particle
positions. Any code other than VALID stops the particle.

Each event comes as a _python class and a _cxx wrapper around the C++ class in
openggcm/tracing/events.hxx. The unsuffixed names are the defaults.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ggcmpy import _openggcm  # type: ignore[attr-defined]
from ggcmpy.tracing.common import state


class box_event_python:
    """
    Returns OUT_OF_BOUNDS when r is outside the box [lower, upper] (inclusive).
    """

    def __init__(self, lower: ArrayLike, upper: ArrayLike):
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)

    def __call__(self, t: float, r: ArrayLike) -> int:  # noqa: ARG002 pylint: disable=unused-argument
        r = np.asarray(r, dtype=float)
        inside = bool(np.all(self.lower <= r) and np.all(r <= self.upper))
        return int(state.VALID if inside else state.OUT_OF_BOUNDS)


class radius_event_python:
    """
    Returns INSIDE_RADIUS when |r| < radius.
    """

    def __init__(self, radius: float):
        self.radius = float(radius)

    def __call__(self, t: float, r: ArrayLike) -> int:  # noqa: ARG002 pylint: disable=unused-argument
        r = np.asarray(r, dtype=float)
        return int(
            state.VALID if np.linalg.norm(r) >= self.radius else state.INSIDE_RADIUS
        )


# The C++ events are used directly. They take numpy arrays, not lists.
box_event_cxx = _openggcm.tracing.box_event
radius_event_cxx = _openggcm.tracing.radius_event


box_event = box_event_python
radius_event = radius_event_python
