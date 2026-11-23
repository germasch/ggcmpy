from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ggcmpy import constants
from ggcmpy.tracing import emfields
from ggcmpy.tracing.boris_push import boris_push_cxx, boris_push_python
from ggcmpy.tracing.common import make_state, state
from ggcmpy.tracing.events import (
    box_event_cxx,
    box_event_python,
    radius_event_cxx,
    radius_event_python,
)


class wall_fields:
    """Uniform B along z, NaN for x > 1, as fields are outside their grid."""

    def B(self, _t, r):
        if np.asarray(r, dtype=float)[0] > 1.0:
            return np.full(3, np.nan)
        return np.array([0.0, 0.0, 1.0e-6])

    def E(self, _t, r):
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
            "state": [make_state()],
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

    def B(self, _t, _r):
        return np.array([0.0, 0.0, 1.0e-6])

    def E(self, _t, _r):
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
            "state": [make_state()],
        }
    )


@pytest.mark.parametrize("box_cls", [box_event_python, box_event_cxx])
def test_boris_box_event_stops_at_start(box_cls):
    pusher = boris_push_python(uniform_fields())
    # The first step moves the particle far outside the box, so it stops at its start.
    prts_df = _one_particle([0.0, 0.0, 0.0], [0.5, 0.0, 0.0])
    box = box_cls(np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0]))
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


@pytest.mark.parametrize("radius_cls", [radius_event_python, radius_event_cxx])
def test_boris_radius_event_stops_inside_radius(radius_cls):
    pusher = boris_push_python(uniform_fields())
    # Starts inside the radius, so the event fires before the first step.
    prts_df = _one_particle([1.0, 0.0, 0.0], [0.5, 0.0, 0.0])
    out, _ = pusher.push(
        prts_df,
        t_final=1e6,
        max_steps=1000,
        dt_max=1e-3,
        events=[radius_cls(2.0)],
    )

    assert out.loc[0, "state"] == state.INSIDE_RADIUS
    assert out.loc[0, "x"] == 1.0


def _cxx_pusher() -> boris_push_cxx:
    fields = emfields.uniform_cxx(B_0=np.array([0.0, 0.0, 1.0e-6]))
    return boris_push_cxx(fields, constants.e, constants.m_e)


def test_boris_cxx_box_event_stops_at_start():
    # The first step moves the particle far outside the box, so it stops at its start.
    prts_df = _one_particle([0.0, 0.0, 0.0], [0.5, 0.0, 0.0])
    box = box_event_cxx(np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0]))
    out, _ = _cxx_pusher().push(
        prts_df, t_final=1e6, max_steps=1000, dt_max=1e-3, events=[box]
    )

    assert out.loc[0, "state"] == state.OUT_OF_BOUNDS
    assert out.loc[0, "x"] == 0.0


def test_boris_cxx_radius_event_stops_inside_radius():
    # Starts inside the radius, so the event fires before the first step.
    prts_df = _one_particle([1.0, 0.0, 0.0], [0.5, 0.0, 0.0])
    out, _ = _cxx_pusher().push(
        prts_df,
        t_final=1e6,
        max_steps=1000,
        dt_max=1e-3,
        events=[radius_event_cxx(2.0)],
    )

    assert out.loc[0, "state"] == state.INSIDE_RADIUS
    assert out.loc[0, "x"] == 1.0


def test_boris_cxx_rejects_python_event():
    prts_df = _one_particle([1.0, 0.0, 0.0], [0.5, 0.0, 0.0])
    with pytest.raises(TypeError):
        _cxx_pusher().push(
            prts_df,
            t_final=1e6,
            max_steps=1000,
            dt_max=1e-3,
            events=[radius_event_python(2.0)],
        )


def test_boris_cxx_second_event_fires():
    # The box is large enough to be valid, so the radius event (second) stops the particle.
    prts_df = _one_particle([1.0, 0.0, 0.0], [0.5, 0.0, 0.0])
    big_box = box_event_cxx(
        np.array([-10.0, -10.0, -10.0]), np.array([10.0, 10.0, 10.0])
    )
    out, _ = _cxx_pusher().push(
        prts_df,
        t_final=1e6,
        max_steps=1000,
        dt_max=1e-3,
        events=[big_box, radius_event_cxx(2.0)],
    )

    assert out.loc[0, "state"] == state.INSIDE_RADIUS


def test_boris_cxx_keeps_fields_alive():
    import gc

    from ggcmpy import constants
    from ggcmpy.tracing import emfields
    from ggcmpy.tracing.boris_push import boris_push_cxx

    # The pusher must hold on to the field, so dropping the only other reference is safe.
    pusher = boris_push_cxx(
        emfields.uniform_cxx(B_0=np.array([0.0, 0.0, 1.0e-6])),
        constants.e,
        constants.m_e,
    )
    gc.collect()
    prts_df = _one_particle([0.0, 0.0, 0.0], [0.5, 0.0, 0.0])
    out, _ = pusher.push(prts_df, t_final=1e-9, max_steps=10, dt_max=1e-12)

    assert np.all(np.isfinite(out[["x", "y", "z"]].to_numpy()))


@pytest.mark.parametrize("pusher_cls", [boris_push_python, boris_push_cxx])
def test_push_checks_the_seed_state(pusher_cls):
    fields = emfields.uniform_cxx(B_0=[0.0, 0.0, 1.0e-6])
    pusher = pusher_cls(fields, constants.e, constants.m_e)
    prts_df = _one_particle([0.0, 0.0, 0.0], [0.5, 0.0, 0.0])
    with pytest.raises(ValueError, match="state column"):
        pusher.push(prts_df.drop(columns="state"), t_final=1e-9, max_steps=1)
    gca_df = prts_df.assign(state=make_state(gca=True))
    with pytest.raises(ValueError, match="particle"):
        pusher.push(gca_df, t_final=1e-9, max_steps=1)
