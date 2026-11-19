"""
simulation.py

Time-dependent particle tracing: particles are traced frame by frame through a
sequence of field snapshots, with the Boris integrator.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from ggcmpy import _openggcm, constants  # type: ignore[attr-defined]
from ggcmpy.tracing import emfields, guiding_center, integrator


class TraceSimulation:
    """
    Trace particles through a time series of fields, one frame at a time.

    Args:
        ds (xr.Dataset): Fields with a time coordinate. Each frame is converted with
            emfields.prepare_yee_dataset.
        q, m: charge and mass of the particles [C, kg].
        scale_B, scale_E, scale_r: units of the field data, B in units of scale_B, E
            in scale_E, positions in scale_r (m).

    Methods:
        trace_one_frame(prts0, frame, t_final=None, **kwargs):
            Traces particles through one frame, to t_final (default: the time of the
            next frame). Keyword arguments go to boris_cxx.integrate unchanged, e.g.
            snapshot_interval_steps, snapshot_on_equator_crossing or max_steps; the
            integrator's own defaults apply to the rest. Returns (final_state,
            snapshots) as particle DataFrames.

        to_gc(prts):
            Converts particles to guiding centers, with the fields of the current frame.
    """

    def __init__(
        self,
        ds: xr.Dataset,
        q: float = constants.e,
        m: float = constants.m_e,
        scale_B: float = 1e-9,  # pylint: disable=invalid-name
        scale_E: float = 1e-3,  # pylint: disable=invalid-name
        scale_r: float = constants.radius_earth,
        interpolator: Callable[[xr.Dataset], emfields.emfields] = emfields.yee_cic_cxx,
    ):
        """
        Args:
            interpolator: builds the field interpolator from a prepared frame, e.g.
                emfields.yee_tsc_cxx or emfields.yee_tsc_python. The same field object
                is used for Boris and for the guiding centers. C++ interpolators use
                the C++ Boris pusher, Python interpolators the Python one.
        """
        self.ds = ds
        self.q = q
        self.m = m
        self.scale_B = scale_B  # pylint: disable=invalid-name
        self.scale_E = scale_E  # pylint: disable=invalid-name
        self.scale_r = scale_r
        self.interpolator = interpolator
        self.set_frame(0)

    def set_frame(self, frame: int) -> None:
        """Make frame the current field snapshot."""
        self.frame = frame
        self.fields = self.interpolator(
            emfields.prepare_yee_dataset(self.ds.isel(time=frame))
        )
        pusher = (
            integrator.boris_cxx
            if isinstance(self.fields, _openggcm.emfields)
            else integrator.boris_python
        )
        self.boris = pusher(
            self.fields,
            q=self.q,
            m=self.m,
            scale_B=self.scale_B,
            scale_E=self.scale_E,
            scale_r=self.scale_r,
        )

    def trace_one_frame(
        self,
        prts0: pd.DataFrame,
        frame: int,
        t_final: float | None = None,
        **kwargs: Any,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Trace particles through one frame. Times are from the start of the
        simulation, so t_final defaults to the time of the next frame.
        """
        self.set_frame(frame)
        if t_final is None:
            t_final = (self.ds.time[frame + 1] - self.ds.time[0]) / np.timedelta64(
                1, "s"
            )
        return self.boris.integrate(prts0, t_final=t_final, **kwargs)

    def to_gc(self, prts: pd.DataFrame) -> pd.DataFrame:
        """
        Convert particles to guiding centers, using the fields of the current frame
        (set by the last trace_one_frame or set_frame).
        """
        return guiding_center.to_guiding_center(
            prts,
            self.q,
            self.m,
            self.fields,
            scale_B=self.scale_B,
            scale_E=self.scale_E,
            scale_r=self.scale_r,
        )
