from __future__ import annotations

import numpy as np
import pandas as pd

from ggcmpy import _openggcm  # type: ignore[attr-defined]
from ggcmpy.tracing.boris_push import boris_push_python
from ggcmpy.tracing.common import state


class wall_fields:
    """Uniform B along z, NaN for x > 1, as fields are outside their grid."""

    def B(self, r):
        if np.asarray(r, dtype=float)[0] > 1.0:
            return np.full(3, np.nan)
        return np.array([0.0, 0.0, 1.0e-6])

    def E(self, r):
        if np.asarray(r, dtype=float)[0] > 1.0:
            return np.full(3, np.nan)
        return np.zeros(3)


def test_boris_python_stops_at_nan_field():
    prts_df = pd.DataFrame(
        {
            "time": [0.0],
            "x": [0.0],
            "y": [0.0],
            "z": [0.0],
            "ux": [1.0],
            "uy": [0.0],
            "uz": [0.0],
            "id": [0],
        }
    )
    pusher = boris_push_python(wall_fields())

    # Without the finiteness check this loop would never end: time becomes NaN
    # and t_final is never reached.
    out, _ = pusher.push(prts_df, t_final=1e6, max_steps=1000, dt_max=1e-3)

    assert np.all(np.isfinite(out[["x", "y", "z", "ux", "uy", "uz"]].to_numpy()))
    assert out["time"].to_numpy(dtype=float)[0] < 1e6
    assert out["x"].to_numpy(dtype=float)[0] <= 1.0
    assert out["state"].to_numpy()[0] == state.FIELD_INVALID


class uniform_fields:
    """Uniform B along z, no E, valid everywhere."""

    def B(self, r):  # noqa: ARG002 pylint: disable=unused-argument
        return np.array([0.0, 0.0, 1.0e-6])

    def E(self, r):  # noqa: ARG002 pylint: disable=unused-argument
        return np.zeros(3)


def _one_particle(x: list[float], u: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time": [0.0],
            "x": [x[0]],
            "y": [x[1]],
            "z": [x[2]],
            "ux": [u[0]],
            "uy": [u[1]],
            "uz": [u[2]],
            "id": [0],
        }
    )


def test_boris_python_box_event_stops_at_start():
    pusher = boris_push_python(uniform_fields())
    # The first step moves the particle far outside the box, so it stops at its start.
    prts_df = _one_particle([0.0, 0.0, 0.0], [0.5, 0.0, 0.0])
    box = _openggcm.tracing.box_event(
        np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0])
    )
    out, _ = pusher.push(
        prts_df,
        t_final=1e6,
        max_steps=1000,
        dt_max=1e-3,
        events=[box],
    )

    assert out.loc[0, "state"] == state.OUT_OF_BOUNDS
    assert out.loc[0, "x"] == 0.0
    assert out.loc[0, "time"] == 0.0


def test_boris_python_radius_event_stops_inside_radius():
    pusher = boris_push_python(uniform_fields())
    # Starts inside the radius, so the event fires before the first step.
    prts_df = _one_particle([1.0, 0.0, 0.0], [0.5, 0.0, 0.0])
    out, _ = pusher.push(
        prts_df,
        t_final=1e6,
        max_steps=1000,
        dt_max=1e-3,
        events=[_openggcm.tracing.radius_event(2.0)],
    )

    assert out.loc[0, "state"] == state.INSIDE_RADIUS
    assert out.loc[0, "x"] == 1.0
