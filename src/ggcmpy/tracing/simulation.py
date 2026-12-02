"""
simulation.py

Time-dependent particle tracing: particles are traced frame by frame through a
sequence of field snapshots, with the Boris integrator.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from ggcmpy import _openggcm, constants  # type: ignore[attr-defined]
from ggcmpy.tracing import emfields, guiding_center, integrator
from ggcmpy.tracing.common import GCA, U_COLUMNS
from ggcmpy.tracing.integrator import emfields_jb

# columns a guiding-center state carries from one frame to the next
GC_STATE_COLUMNS = ["id", "time", "x", "y", "z", *U_COLUMNS, "state"]


def _is_gca(df: pd.DataFrame) -> bool:
    """
    Whether the rows are guiding centers: the GCA bit of state, which must be the same
    for all rows. The state column is required.
    """
    if "state" not in df:
        msg = "rows need a state column (its GCA bit says particle or guiding center)"
        raise ValueError(msg)
    gca = (df["state"].to_numpy(dtype=int) & GCA) != 0
    if gca.any() and not gca.all():
        msg = "rows must be all particles or all guiding centers (GCA bit of state)"
        raise ValueError(msg)
    return bool(gca.all()) if len(gca) else False


# frames whose fields are kept: the two ends of the current interval
_FRAMES_CACHED = 2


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
            Traces particles (Boris) or guiding centers (GCA, if the rows of prts0 have the GCA bit set)
            through one frame, to t_final (default: the time of the next frame).
            Keyword arguments go to the integrator unchanged, e.g.
            snapshot_interval_steps or snapshot_on_equator_crossing for Boris. Returns
            (final_state, snapshots) in the integrator's own format.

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
        interpolator: Callable[[xr.Dataset], emfields_jb] = emfields.yee_tsc_cxx,
        interpolate_in_time: bool = False,
        hybrid: bool = False,
    ):
        """
        Args:
            interpolator: builds the field interpolator from a prepared frame, e.g.
                emfields.yee_tsc_cxx or emfields.yee_tsc_python. The same field object
                is used for Boris and for the guiding centers. C++ interpolators use
                the C++ Boris pusher, Python interpolators the Python one.
            interpolate_in_time: if True, the field of interval [t_n, t_{n+1}] is
                linear in time between frames n and n+1; the last frame has no next
                frame, so it cannot be set (with a single frame, construction fails).
                If False, each frame's field is constant over its interval.
            hybrid: if True, trace with the unified integrator (integrator.tracer_cxx)
                instead of Boris or the guiding-center integrator alone: every row
                switches between the two by itself, and seeds may mix particles and
                guiding centers. Needs a C++ interpolator.
        """
        self.ds = ds
        self.q = q
        self.m = m
        self.scale_B = scale_B  # pylint: disable=invalid-name
        self.scale_E = scale_E  # pylint: disable=invalid-name
        self.scale_r = scale_r
        self.interpolator = interpolator
        self.interpolate_in_time = interpolate_in_time
        self.hybrid = hybrid
        # frame times in seconds from the start of the simulation
        ds_time = ds.time.to_numpy()
        self._times = (ds_time - ds_time[0]) / np.timedelta64(1, "s")
        # field objects of the last two frames, so that the next interval reuses one
        self._cache: dict[int, emfields_jb] = {}
        self.set_frame(0)

    def _frame_fields(self, frame: int) -> emfields_jb:
        """The field of one frame, built once and kept while it is among the last two."""
        if frame not in self._cache:
            self._cache[frame] = self.interpolator(
                emfields.prepare_yee_dataset(self.ds.isel(time=frame))
            )
            while len(self._cache) > _FRAMES_CACHED:
                del self._cache[next(iter(self._cache))]
        return self._cache[frame]

    def set_frame(self, frame: int) -> None:
        """Make the field of frame's interval the current field."""
        self.frame = frame
        if self.interpolate_in_time:
            if frame + 1 >= self.ds.sizes["time"]:
                msg = (
                    f"interpolate_in_time needs a next frame; frame {frame} is the last"
                )
                raise ValueError(msg)
            f1 = self._frame_fields(frame)
            f2 = self._frame_fields(frame + 1)
            linear = (
                emfields.linear_in_time_cxx
                if isinstance(f1, _openggcm.emfields)
                else emfields.linear_in_time_python
            )
            fields: emfields_jb = linear(
                f1, f2, float(self._times[frame]), float(self._times[frame + 1])
            )
        else:
            fields = self._frame_fields(frame)
        self.fields = fields
        if self.hybrid:
            if not isinstance(fields, _openggcm.emfields):
                msg = (
                    "hybrid tracing needs a C++ interpolator, e.g. emfields.yee_tsc_cxx"
                )
                raise ValueError(msg)
            self.tracer = integrator.tracer_cxx(
                fields,
                q=self.q,
                m=self.m,
                scale_B=self.scale_B,
                scale_E=self.scale_E,
                scale_r=self.scale_r,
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
        self.gca = integrator.gc_integrator(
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
        backward: bool = False,
        **kwargs: Any,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Trace particles or guiding centers through one frame. Times are from the
        start of the simulation, so t_final defaults to the time of the next frame,
        or, with backward=True, to the time of this frame: the seed then is at the
        end of the interval and is traced back in time (the integrators run to a
        t_final before the time of the seed). Backward tracing needs the C++
        integrators: a C++ interpolator, and hybrid=True or a particle seed.

        With hybrid=True the unified tracer is used, and the seed may mix particles and
        guiding centers; the output rows are of either kind (see the GCA bit).
        Otherwise the integrator follows the seed: guiding centers (rows with the GCA bit set in
        state) go to the guiding-center integrator, particles to Boris. The seed needs
        a state column. Keyword arguments go to the integrator unchanged.
        """
        self.set_frame(frame)
        if backward and not isinstance(self.fields, _openggcm.emfields):
            msg = "backward tracing needs a C++ interpolator"
            raise ValueError(msg)
        if backward and not self.hybrid and _is_gca(prts0):
            msg = "backward tracing of guiding centers needs hybrid=True"
            raise ValueError(msg)
        if t_final is None:
            t_final = float(self._times[frame if backward else frame + 1])
        if not {"x", "y", "z", *U_COLUMNS} <= set(prts0.columns):
            msg = "seed must have the columns x, y, z, u0, u1, u2 (and state)"
            raise ValueError(msg)
        if self.hybrid:
            return self.tracer.integrate(prts0, t_final, **kwargs)
        if _is_gca(prts0):
            return self.gca.integrate(prts0, t_final, **kwargs)
        return self.boris.integrate(prts0, t_final=t_final, **kwargs)

    def trace(
        self,
        prts0: pd.DataFrame,
        frames: Sequence[int] | None = None,
        backward: bool = False,
        **kwargs: Any,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Trace particles or guiding centers through consecutive frames, chaining the
        final state of each frame into the next. With backward=True the frames run
        from the last to the first (the seed is at the end of the last frame's
        interval), see trace_one_frame.

        Args:
            prts0: the seed, as for trace_one_frame.
            frames: consecutive frame indices, ascending (descending if backward);
                default: all frames but the last, which has no next frame to trace
                to.
            kwargs: passed to each trace_one_frame call.

        Returns (final_state, snapshots) of all frames, snapshots concatenated. A
        guiding-center state is reduced to GC_STATE_COLUMNS between frames.
        """
        if frames is None:
            frames = range(self.ds.sizes["time"] - 1)
        frames = list(frames)
        if backward and frames == sorted(frames) and len(frames) > 1:
            frames.reverse()
        step = -1 if backward else 1
        if not frames or any(b != a + step for a, b in itertools.pairwise(frames)):
            msg = "frames must be non-empty and consecutive"
            raise ValueError(msg)

        state = prts0
        snapshots = []
        for frame in frames:
            state, snaps = self.trace_one_frame(
                state, frame=frame, backward=backward, **kwargs
            )
            if not self.hybrid and _is_gca(state):
                state = state[GC_STATE_COLUMNS]
            snapshots.append(snaps)
        return state, pd.concat(snapshots, ignore_index=True)

    def to_gc(self, prts: pd.DataFrame) -> pd.DataFrame:
        """
        Convert particles to guiding centers, using the fields of the current interval
        (set by the last trace_one_frame or set_frame). Convert each frame's snapshots
        right after tracing that frame: with interpolate_in_time, the fields are only
        right for times inside the current interval.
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
