from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ggcmpy import constants
from ggcmpy.tracing import TraceSimulation, emfields, guiding_center, integrator
from ggcmpy.tracing.simulation import GC_STATE_COLUMNS

R_E = constants.radius_earth
N = 9
FIELD_NAMES = ["bx1", "by1", "bz1", "eflx", "efly", "eflz"]


def make_dataset(bz_grid: float = 10.0) -> xr.Dataset:
    """Two frames of a uniform field along z (bz_grid in units of scale_B = 1e-9 T)."""
    x = y = z = np.linspace(-2.0, 2.0, N)  # [R_E]
    times = np.array(
        ["2000-01-01T00:00:00", "2000-01-01T00:00:01", "2000-01-01T00:00:02"],
        dtype="datetime64[ns]",
    )
    shape = (len(times), N, N, N)  # (time, z, y, x)
    data = {name: np.zeros(shape) for name in FIELD_NAMES}
    data["bz1"][...] = bz_grid
    return xr.Dataset(
        {name: (("time", "z", "y", "x"), arr) for name, arr in data.items()},
        coords={"x": x, "y": y, "z": z, "time": times},
    )


def make_prts(z0: float = -0.01) -> pd.DataFrame:
    """One electron at z0 [R_E], moving along B (z) and gyrating in the x-y plane."""
    v0 = np.array([0.0, 1e6, 3e5])  # [m/s]
    gamma = 1.0 / np.sqrt(1.0 - (np.linalg.norm(v0) / constants.c) ** 2)
    u0 = gamma * v0 / constants.c
    return pd.DataFrame(
        [[0.0, 0.0, 0.0, 0.0, z0, *u0]],
        columns=["id", "time", "x", "y", "z", "ux", "uy", "uz"],
    )


@pytest.fixture
def sim() -> TraceSimulation:
    return TraceSimulation(make_dataset(), -constants.e, constants.m_e)


def test_trace_one_frame_passes_options_and_traces_to_next_frame(sim):
    """snapshots on the equator are only recorded when asked for, and the particle is traced to the next frame"""
    prts0, snaps = sim.trace_one_frame(
        make_prts(), frame=0, snapshot_on_equator_crossing=True
    )

    assert len(snaps) >= 1
    # the particle crosses z = 0 once, at about 0.21 s
    assert np.allclose(snaps.z, 0.0, atol=1e-9)
    # Boris steps are whole steps, so the particle ends within one step past 1 s
    assert 1.0 <= prts0.time.iloc[0] < 1.001


def test_to_gc_converts_snapshots_with_the_current_frame(sim):
    """to_gc uses the simulation's q, m and scales, and the fields of the current frame"""
    _, snaps = sim.trace_one_frame(
        make_prts(), frame=0, snapshot_on_equator_crossing=True
    )
    gcs = sim.to_gc(snaps)
    expected = guiding_center.to_guiding_center(
        snaps,
        sim.q,
        sim.m,
        sim.fields,
        scale_B=sim.scale_B,
        scale_E=sim.scale_E,
        scale_r=sim.scale_r,
    )
    assert {"x_gc", "y_gc", "z_gc", "u_par", "mu"} <= set(gcs.columns)
    pd.testing.assert_frame_equal(gcs, expected)


def test_guiding_center_seed_uses_the_gc_integrator():
    """a seed with x_gc is traced by the guiding-center integrator, to the next frame"""
    # the guiding-center integrator needs the field Jacobian JB, which the TSC interpolators give
    sim = TraceSimulation(
        make_dataset(),
        -constants.e,
        constants.m_e,
        interpolator=emfields.yee_tsc_cxx,
    )
    gcs = sim.to_gc(make_prts())
    final, snaps = sim.trace_one_frame(gcs, frame=0, snapshot_on_equator_crossing=True)

    assert {"x_gc", "y_gc", "z_gc", "u_par", "mu", "state"} <= set(final.columns)
    assert final.time.iloc[0] == pytest.approx(1.0)
    assert len(snaps) >= 1

    direct = integrator.gc_integrator(
        sim.fields,
        sim.q,
        sim.m,
        scale_B=sim.scale_B,
        scale_E=sim.scale_E,
        scale_r=sim.scale_r,
    )
    expected_final, expected_snaps = direct.integrate(
        gcs, 1.0, snapshot_on_equator_crossing=True
    )
    pd.testing.assert_frame_equal(final, expected_final)
    pd.testing.assert_frame_equal(snaps, expected_snaps)


def test_unknown_seed_columns_raise(sim):
    """a seed that is neither particles nor guiding centers is an error"""
    with pytest.raises(ValueError, match="seed must be particles"):
        sim.trace_one_frame(pd.DataFrame({"a": [1.0]}), frame=0)


def test_trace_one_frame_integrator_defaults_record_no_snapshots(sim):
    """without options, the integrator's defaults apply: no snapshots"""
    _, snaps = sim.trace_one_frame(make_prts(), frame=0)
    assert len(snaps) == 0


def test_trace_one_frame_options_are_passed_through(sim):
    """keyword arguments override the defaults and reach the integrator"""
    _, snaps = sim.trace_one_frame(
        make_prts(),
        frame=0,
        snapshot_interval_steps=100,
    )

    # regular snapshots, not only the crossings: z changes along the orbit
    assert len(snaps) > 10
    assert np.abs(snaps.z).max() > 1e-4


def test_frame_switch_uses_the_next_field(sim):
    """the fields follow the frame: the next frame is the one set by trace_one_frame"""
    sim.trace_one_frame(make_prts(), frame=1, t_final=1.5)
    assert sim.frame == 1
    assert sim.fields is not None


@pytest.mark.parametrize(
    ("interpolator", "pusher"),
    [
        (emfields.yee_tsc_cxx, integrator.boris_cxx),
        (emfields.yee_tsc_python, integrator.boris_python),
    ],
)
def test_interpolator_is_used_for_fields_and_pusher(interpolator, pusher):
    """the given interpolator is used for the fields, and its type picks the pusher"""
    sim = TraceSimulation(
        make_dataset(), -constants.e, constants.m_e, interpolator=interpolator
    )
    assert isinstance(sim.fields, interpolator)
    assert isinstance(sim.boris, pusher)


def test_tsc_cxx_and_python_give_the_same_trace():
    """the same interpolation in C++ and Python gives the same particle end state"""

    def trace_with(interpolator: Callable[[xr.Dataset], Any]) -> np.ndarray:
        sim = TraceSimulation(
            make_dataset(), -constants.e, constants.m_e, interpolator=interpolator
        )
        prts0, _ = sim.trace_one_frame(make_prts(), frame=0, t_final=0.05)
        return prts0[["x", "y", "z", "ux", "uy", "uz"]].to_numpy()

    np.testing.assert_allclose(
        trace_with(emfields.yee_tsc_cxx),
        trace_with(emfields.yee_tsc_python),
        rtol=1e-6,
        atol=1e-12,
    )


def test_trace_chains_frames_for_particles(sim):
    """trace runs all frames, each from the final state of the one before"""
    final, snaps = sim.trace(make_prts(), snapshot_on_equator_crossing=True)

    # the dataset has three frames, so the trace runs from 0 s to 2 s
    assert 2.0 <= final.time.iloc[0] < 2.001

    f0, s0 = sim.trace_one_frame(
        make_prts(), frame=0, snapshot_on_equator_crossing=True
    )
    f1, s1 = sim.trace_one_frame(f0, frame=1, snapshot_on_equator_crossing=True)
    pd.testing.assert_frame_equal(final, f1)
    pd.testing.assert_frame_equal(snaps, pd.concat([s0, s1], ignore_index=True))


def test_trace_chains_frames_for_guiding_centers(sim):
    """the guiding-center state is carried between frames in GC_STATE_COLUMNS"""
    gcs = sim.to_gc(make_prts())
    final, snaps = sim.trace(gcs, snapshot_on_equator_crossing=True, rtol=1e-6)

    assert final.time.iloc[0] == pytest.approx(2.0)
    assert list(final.columns) == GC_STATE_COLUMNS
    assert "x_gc" in snaps.columns

    f0, s0 = sim.trace_one_frame(
        gcs, frame=0, snapshot_on_equator_crossing=True, rtol=1e-6
    )
    f1, s1 = sim.trace_one_frame(
        f0[GC_STATE_COLUMNS], frame=1, snapshot_on_equator_crossing=True, rtol=1e-6
    )
    pd.testing.assert_frame_equal(final, f1[GC_STATE_COLUMNS])
    pd.testing.assert_frame_equal(snaps, pd.concat([s0, s1], ignore_index=True))


def test_trace_frames_must_be_consecutive(sim):
    """skipping a frame would trace over the wrong time span"""
    with pytest.raises(ValueError, match="consecutive"):
        sim.trace(make_prts(), frames=[0, 2])
