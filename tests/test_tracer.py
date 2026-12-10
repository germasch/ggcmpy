"""The unified integrator, which switches between Boris and the guiding-center
integrator for each particle, in the current sheet of test_gca_breakdown.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ggcmpy import constants
from ggcmpy.tracing import emfields, guiding_center, integrator, state
from ggcmpy.tracing.common import make_state

Q, M = -constants.e, constants.m_e
B0, BN, L = 20e-9, 5e-9, 1e5  # kappa^2 ~ 0.5 at the center of the sheet
GCA = 1


def sheet() -> emfields.harris_sheet_cxx:
    return emfields.harris_sheet_cxx(B0, BN, L)


def seed_far_from_the_sheet() -> pd.DataFrame:
    """a 10 keV electron at z = 8 L, going towards the sheet along the field"""
    B = sheet().B(0.0, np.array([0.0, 0.0, 8 * L]))
    u = -0.14 * B / np.linalg.norm(B) + 0.14 * np.array([0.0, 1.0, 0.0])
    return pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 8 * L, *u, make_state()]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )


def gamma(rows: pd.DataFrame) -> np.ndarray:
    """gamma of particle rows from u, of guiding-center rows from u_par and mu"""
    is_gca = (rows.state.to_numpy() & GCA) != 0
    u2 = rows.u0**2 + rows.u1**2 + rows.u2**2
    B = np.array(
        [np.linalg.norm(sheet().B(0.0, r)) for r in rows[["x", "y", "z"]].to_numpy()]
    )
    return np.sqrt(1.0 + np.where(is_gca, rows.u0**2 + 2.0 * rows.u1 * B, u2))


def test_particle_becomes_guiding_center_and_back_around_a_thin_sheet():
    tracer = integrator.tracer_cxx(sheet(), Q, M)
    final, snaps = tracer.integrate(
        seed_far_from_the_sheet(), 0.5, snapshot_interval_steps=1
    )
    bits = snaps.state.to_numpy() & GCA
    changes = np.flatnonzero(np.diff(bits))
    # particle -> GC far away, GC -> particle before the sheet, particle -> GC after
    assert bits[0] == 0
    assert list(bits[changes + 1]) == [1, 0, 1]
    t_switch = snaps.time.to_numpy()[changes + 1]
    z_switch = snaps.z.to_numpy()[changes + 1] / L
    assert z_switch[0] > 5.0  # the first switch is far from the sheet
    assert 0.3 < z_switch[1] < 2.0  # the guiding center is violated near the sheet
    assert z_switch[2] > 0.5  # and the particle is let go again after it
    assert t_switch[1] < t_switch[2] < 0.5

    assert final.state.iloc[0] == make_state(gca=True)
    assert final.time.iloc[0] == pytest.approx(0.5)
    # the switches keep the energy
    g = gamma(snaps)
    assert np.abs(g - g[0]).max() < 1e-3 * (g[0] - 1.0)


def test_switch_to_guiding_center_follows_boris():
    """before the sheet, the guiding center is where Boris's is"""
    seed = seed_far_from_the_sheet()
    _, snaps = integrator.tracer_cxx(sheet(), Q, M).integrate(
        seed, 0.05, snapshot_interval_steps=1
    )
    gca_rows = snaps[(snaps.state.to_numpy() & GCA) != 0]
    assert len(gca_rows) > 5

    _, boris = integrator.boris_cxx(sheet(), Q, M).integrate(
        seed, t_final=0.05, dt_max_gyro=0.02, snapshot_interval_steps=1
    )
    ref = guiding_center.to_guiding_center(boris, Q, M, sheet())
    for col in ["x", "z"]:
        interp = np.interp(gca_rows.time, ref.time, ref[col])
        assert np.abs(gca_rows[col] - interp).max() < 0.03 * L


def test_guiding_center_at_the_center_of_a_thin_sheet_becomes_a_particle():
    """kappa^2 < 10 at z = 0: the GCA is refused at once, so the row goes on as a
    particle, with the same energy"""
    gcs = guiding_center.to_guiding_center(
        seed_far_from_the_sheet().assign(z=0.0), Q, M, sheet()
    )
    assert gcs.state.iloc[0] & GCA
    g0 = gamma(gcs)[0]
    final, snaps = integrator.tracer_cxx(sheet(), Q, M).integrate(
        gcs, 1e-3, snapshot_interval_steps=1
    )
    assert final.state.iloc[0] & GCA == 0
    # Boris steps past t_final, by less than a step
    assert 1e-3 <= final.time.iloc[0] < 1e-3 + 1e-3
    assert (snaps.state.to_numpy() & GCA == 0).all()
    assert abs(gamma(final)[0] - g0) < 1e-3 * (g0 - 1.0)


def test_rows_of_both_kinds_in_one_call():
    particle = seed_far_from_the_sheet()
    gc = guiding_center.to_guiding_center(particle, Q, M, sheet()).assign(id=1)
    rows = pd.concat([particle, gc], ignore_index=True)
    final, _ = integrator.tracer_cxx(sheet(), Q, M).integrate(rows, 0.01)
    assert list(final.id) == [0, 1]
    assert (final.time >= 0.01).all()
    assert (final.time < 0.012).all()
    assert (final.state.to_numpy() & ~GCA == 0).all()  # all valid


def test_a_stopped_row_keeps_its_reason():
    """a box event stops particles and guiding centers alike"""
    from ggcmpy.tracing import events

    box = events.box_event_cxx(np.array([-1e9, -1e9, 3 * L]), np.array([1e9, 1e9, 1e9]))
    final, _ = integrator.tracer_cxx(sheet(), Q, M).integrate(
        seed_far_from_the_sheet(), 0.5, events=[box]
    )
    assert final.state.iloc[0] & ~GCA == int(state.OUT_OF_BOUNDS)
    assert final.time.iloc[0] < 0.5
    assert final.z.iloc[0] >= 3 * L  # the last position inside


def test_handoff_snapshots_mark_each_switch():
    """one row per switch, in the new mode, at the switch time; off by default"""
    tracer = integrator.tracer_cxx(sheet(), Q, M)
    seed = seed_far_from_the_sheet()
    _, none = tracer.integrate(seed, 0.5)
    assert len(none) == 0

    _, snaps = tracer.integrate(
        seed, 0.5, snapshot_interval_steps=1, snapshot_on_handoff=True
    )
    marked = snaps[(snaps.state.to_numpy() >> 1) == (state.SNAPSHOT_HANDOFF >> 1)]
    assert list(marked.state.to_numpy() & GCA) == [1, 0, 1]
    # each marked row lies between the last row of the old mode and the first of the
    # new mode among the other rows, and has the energy of the rows around it
    others = snaps.drop(marked.index)
    bits = others.state.to_numpy() & GCA
    changes = np.flatnonzero(np.diff(bits))
    assert len(changes) == len(marked)
    t_other = others.time.to_numpy()
    g_other = gamma(others)
    g0 = g_other[0]
    g_marked = gamma(marked)
    for k, t in enumerate(marked.time.to_numpy()):
        assert t_other[changes[k]] <= t <= t_other[changes[k] + 1]
        assert abs(g_marked[k] - g0) < 1e-3 * (g0 - 1.0)


def test_many_rows_in_one_call_are_as_one_at_a_time():
    """the particles are pushed in parallel: neither the rows nor the order of the
    snapshots may depend on that"""
    seed = seed_far_from_the_sheet()
    rows = pd.concat(
        [seed.assign(id=i, z=(6 + 0.25 * i) * L) for i in range(16)],
        ignore_index=True,
    )
    tracer = integrator.tracer_cxx(sheet(), Q, M)
    kwargs = {"snapshot_interval_steps": 10, "snapshot_on_equator_crossing": True}
    final, snaps = tracer.integrate(rows, 0.1, **kwargs)
    singles = [tracer.integrate(rows.iloc[[i]], 0.1, **kwargs) for i in range(16)]
    for got, parts in zip((final, snaps), zip(*singles, strict=True), strict=True):
        pd.testing.assert_frame_equal(
            got.reset_index(drop=True),
            pd.concat(parts, ignore_index=True),
            check_exact=True,
        )
