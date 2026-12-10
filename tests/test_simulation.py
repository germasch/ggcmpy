from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ggcmpy import constants
from ggcmpy.tracing import TraceSimulation, emfields, guiding_center, integrator
from ggcmpy.tracing.common import GCA, make_state
from ggcmpy.tracing.simulation import GC_STATE_COLUMNS, _is_gca

R_E = constants.radius_earth
N = 9
FIELD_NAMES = ["bx1", "by1", "bz1", "eflx", "efly", "eflz"]


def make_dataset(
    bz_grid: float | Sequence[float] = 10.0,
    ex_grid: Sequence[float] | None = None,
) -> xr.Dataset:
    """
    Three frames at 0, 1, 2 s of a uniform field along z. bz_grid (in units of
    scale_B = 1e-9 T) and ex_grid (E_x in units of scale_E = 1e-3 V/m) are one value
    for all frames, or one per frame. The data are like openggcm's, where eflx is -E.
    """
    x = y = z = np.linspace(-2.0, 2.0, N)  # [R_E]
    times = np.array(
        ["2000-01-01T00:00:00", "2000-01-01T00:00:01", "2000-01-01T00:00:02"],
        dtype="datetime64[ns]",
    )
    shape = (len(times), N, N, N)  # (time, z, y, x)
    data = {name: np.zeros(shape) for name in FIELD_NAMES}
    n_frames = len(times)
    data["bz1"][...] = np.broadcast_to(np.asarray(bz_grid, float), (n_frames,))[
        :, None, None, None
    ]
    if ex_grid is not None:
        data["eflx"][...] = -np.broadcast_to(np.asarray(ex_grid, float), (n_frames,))[
            :, None, None, None
        ]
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
        [[0.0, 0.0, 0.0, 0.0, z0, *u0, make_state()]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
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
    assert {"x", "y", "z", "u0", "u1"} <= set(gcs.columns)
    pd.testing.assert_frame_equal(gcs, expected)


def test_guiding_center_seed_uses_the_gc_integrator():
    """a seed with the GCA bit is traced by the guiding-center integrator, to the next frame"""
    # the guiding-center integrator needs the field Jacobian JB, which the TSC interpolators give
    sim = TraceSimulation(
        make_dataset(),
        -constants.e,
        constants.m_e,
        interpolator=emfields.yee_tsc_cxx,
    )
    gcs = sim.to_gc(make_prts())
    final, snaps = sim.trace_one_frame(gcs, frame=0, snapshot_on_equator_crossing=True)

    assert {"x", "y", "z", "u0", "u1", "state"} <= set(final.columns)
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
    """a seed without the columns of the common layout is an error"""
    with pytest.raises(ValueError, match="seed must have the columns"):
        sim.trace_one_frame(pd.DataFrame({"a": [1.0], "state": [0]}), frame=0)


def test_seed_without_state_raises(sim):
    """the state column says particle or guiding center, so every seed needs it"""
    seed = make_prts().drop(columns="state")
    with pytest.raises(ValueError, match="state column"):
        sim.trace_one_frame(seed, frame=0)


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
        return prts0[["x", "y", "z", "u0", "u1", "u2"]].to_numpy()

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
    assert (snaps.state.to_numpy() & GCA).all()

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


def make_particle_at_rest() -> pd.DataFrame:
    return pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, make_state()]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )


def test_interpolate_in_time_is_off_by_default():
    sim = TraceSimulation(make_dataset(), -constants.e, constants.m_e)
    sim.set_frame(2)  # the last frame: fine when not interpolating
    assert not isinstance(sim.fields, emfields.linear_in_time_cxx)


@pytest.mark.parametrize(
    ("interpolator", "fields_cls", "pusher"),
    [
        (emfields.yee_tsc_cxx, emfields.linear_in_time_cxx, integrator.boris_cxx),
        (
            emfields.yee_tsc_python,
            emfields.linear_in_time_python,
            integrator.boris_python,
        ),
    ],
)
def test_interpolated_fields_and_pusher_types(interpolator, fields_cls, pusher):
    sim = TraceSimulation(
        make_dataset(),
        -constants.e,
        constants.m_e,
        interpolator=interpolator,
        interpolate_in_time=True,
    )
    assert isinstance(sim.fields, fields_cls)
    assert isinstance(sim.boris, pusher)


def test_interpolated_field_values():
    """the field of an interval is linear between its two frames"""
    sim = TraceSimulation(
        make_dataset(bz_grid=[10.0, 20.0, 40.0]),
        -constants.e,
        constants.m_e,
        interpolate_in_time=True,
    )
    p = np.array([0.1, 0.2, 0.3])
    sim.set_frame(0)
    assert sim.fields.B(0.0, p)[2] == pytest.approx(10.0)
    assert sim.fields.B(0.5, p)[2] == pytest.approx(15.0)
    assert sim.fields.B(1.0, p)[2] == pytest.approx(20.0)
    sim.set_frame(1)
    assert sim.fields.B(1.5, p)[2] == pytest.approx(30.0)


def test_last_frame_cannot_be_set_when_interpolating():
    sim = TraceSimulation(
        make_dataset(), -constants.e, constants.m_e, interpolate_in_time=True
    )
    with pytest.raises(ValueError, match="next frame"):
        sim.set_frame(2)


def test_interpolated_boris_in_a_linearly_ramped_field():
    """
    E(t) = E0 t (E0 = 1e-3 V/m, one frame per second with E_x = 0, 1, 2 in units of
    scale_E): u(2) = (q/m) E0 * 2 / c with interpolation, and half of that without,
    where the field stays at the frame's value over each interval.
    """
    q, m = -constants.e, constants.m_e
    # E0 = 1e-6 V/m, so the particle stays inside the grid (about 2 R_E) over 2 s
    E0 = 1.0e-6
    # bz ~ 0 so that no gyration matters over 2 s
    ds = make_dataset(bz_grid=1.0e-12, ex_grid=[0.0, 1.0e-3, 2.0e-3])
    expected = (q / m) * E0 * 2.0 / constants.c

    sim = TraceSimulation(ds, q, m, interpolate_in_time=True)
    final, _ = sim.trace(make_particle_at_rest(), dt_max=0.01)
    assert final.time.iloc[0] == pytest.approx(2.0, abs=0.01)
    assert final.u0.iloc[0] == pytest.approx(expected, rel=1e-5)

    sim = TraceSimulation(ds, q, m)
    final, _ = sim.trace(make_particle_at_rest(), dt_max=0.01)
    assert final.u0.iloc[0] == pytest.approx(expected / 2.0, rel=1e-5)


def test_interpolated_gc_drift_in_a_linearly_ramped_field():
    """
    E x B drift with E(t) = E0 t and B0 along z: y_gc(T) = -E0 T^2 / (2 B0), T = 2 s.
    """
    E_slope, B0 = 1.0e-3, 1.0e-7
    ds = make_dataset(bz_grid=100.0, ex_grid=[0.0, 1.0, 2.0])  # 100 * 1e-9 T = B0
    # positions are in units of R_E (the TraceSimulation default scale_r)
    sim = TraceSimulation(
        ds,
        -constants.e,
        constants.m_e,
        interpolator=emfields.yee_tsc_cxx,
        interpolate_in_time=True,
    )
    seed = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, make_state(gca=True)]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )
    final, _ = sim.trace(seed)
    expected_m = -E_slope * 2.0**2 / (2.0 * B0)
    assert final.y.iloc[0] == pytest.approx(
        expected_m / constants.radius_earth, rel=1e-3
    )


def test_is_gca_follows_the_state_bit():
    """the GCA bit decides, mixed rows are an error, and the state column is required"""
    cols = ["id", "time", "x", "y", "z"]
    assert _is_gca(pd.DataFrame([[0, 0.0, 0.0, 0.0, 0.0, 1]], columns=[*cols, "state"]))
    assert not _is_gca(
        pd.DataFrame([[0, 0.0, 0.0, 0.0, 0.0, 0]], columns=[*cols, "state"])
    )
    with pytest.raises(ValueError, match="state column"):
        _is_gca(pd.DataFrame([[0, 0.0, 0.0, 0.0, 0.0, 1.0]], columns=[*cols, "u0"]))
    mixed = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, 1], [1, 0.0, 0.0, 0.0, 0.0, 0]],
        columns=[*cols, "state"],
    )
    with pytest.raises(ValueError, match="GCA bit"):
        _is_gca(mixed)


def test_hybrid_needs_a_cxx_interpolator():
    with pytest.raises(ValueError, match="C\\+\\+ interpolator"):
        TraceSimulation(
            make_dataset(), -constants.e, constants.m_e,
            interpolator=emfields.yee_tsc_python, hybrid=True,
        )  # fmt: skip


def test_hybrid_traces_particles_and_guiding_centers_over_frames():
    """in a uniform field the particle becomes a guiding center after the dwell time,
    and ends where the guiding-center seed does"""
    sim = TraceSimulation(make_dataset(), -constants.e, constants.m_e, hybrid=True)
    prts = make_prts()
    gcs = sim.to_gc(prts).assign(id=1.0)
    seed = pd.concat([prts, gcs], ignore_index=True)
    final, _ = sim.trace(seed, rtol=1e-6)

    assert (final["state"].to_numpy() & GCA).all()
    cols = ["x", "y", "z", "u0", "u1"]
    by_id = final.set_index("id")[cols]
    np.testing.assert_allclose(by_id.loc[0.0], by_id.loc[1.0], rtol=1e-3, atol=1e-7)
    ref, _ = TraceSimulation(make_dataset(), -constants.e, constants.m_e).trace(
        gcs, rtol=1e-6
    )
    np.testing.assert_allclose(by_id.loc[1.0], ref[cols].iloc[0], rtol=1e-6, atol=1e-9)


def _gamma(df: pd.DataFrame) -> np.ndarray:
    return np.sqrt(1 + (df[["u0", "u1", "u2"]].to_numpy() ** 2).sum(axis=1))


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("interpolate", [False, True])
def test_backward_trace_returns_to_the_seed(hybrid, interpolate):
    """forward over all frames, then backward from there, gets back to the seed"""
    sim = TraceSimulation(
        make_dataset(bz_grid=[10.0, 20.0, 40.0], ex_grid=[0.0, 1.0, 3.0]),
        -constants.e,
        constants.m_e,
        interpolate_in_time=interpolate,
        hybrid=hybrid,
    )
    seed = make_prts()
    final, _ = sim.trace(seed, dt_max=1e-5)
    assert final.time.iloc[0] >= 2.0

    back, _ = sim.trace(final, backward=True, dt_max=1e-5)
    assert back.time.iloc[0] <= 1e-4
    if back.state.iloc[0] & GCA:  # the hybrid tracer switched: compare guiding centers
        sim.set_frame(0)
        back, seed = (
            back[["x", "y", "z", "u0", "u1"]],
            sim.to_gc(seed)[["x", "y", "z", "u0", "u1"]],
        )
        np.testing.assert_allclose(back.iloc[0], seed.iloc[0], rtol=1e-3, atol=1e-6)
        return
    # the end is past t = 0 by up to a step, so compare with the seed loosely
    np.testing.assert_allclose(
        back[["x", "y", "z"]].iloc[0], seed[["x", "y", "z"]].iloc[0], atol=2e-6
    )
    np.testing.assert_allclose(_gamma(back), _gamma(seed), rtol=1e-3)


def test_backward_guiding_center_returns_to_the_seed():
    sim = TraceSimulation(
        make_dataset(bz_grid=[10.0, 20.0, 40.0], ex_grid=[0.0, 1.0, 3.0]),
        -constants.e,
        constants.m_e,
        interpolate_in_time=True,
        hybrid=True,
    )
    seed = sim.to_gc(make_prts())
    final, _ = sim.trace(seed, rtol=1e-8)
    assert final.time.iloc[0] == pytest.approx(2.0)
    back, _ = sim.trace(final, backward=True, rtol=1e-8)
    assert back.time.iloc[0] == pytest.approx(0.0, abs=1e-12)
    cols = ["x", "y", "z", "u0", "u1"]
    np.testing.assert_allclose(
        back[cols].iloc[0], seed[cols].iloc[0], rtol=1e-5, atol=1e-9
    )


def test_backward_needs_the_cxx_integrators():
    sim = TraceSimulation(
        make_dataset(),
        -constants.e,
        constants.m_e,
        interpolator=emfields.yee_tsc_python,
    )
    with pytest.raises(ValueError, match="C\\+\\+"):
        sim.trace_one_frame(make_prts(), frame=0, backward=True)
    sim = TraceSimulation(make_dataset(), -constants.e, constants.m_e)
    with pytest.raises(ValueError, match="hybrid"):
        sim.trace_one_frame(sim.to_gc(make_prts()), frame=0, backward=True)
