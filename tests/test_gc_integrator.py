from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from numpy.typing import ArrayLike

from ggcmpy import constants
from ggcmpy.tracing import emfields, guiding_center, integrator, state
from ggcmpy.tracing.common import GCA, make_state
from ggcmpy.tracing.events import (
    box_event_cxx,
    box_event_python,
)

R_E = constants.radius_earth


class emfields_gradient:
    """
    Analytic fields with a gradient and E x B drift, in SI units:

        B(x) = (-Gz x, 0, B_0 + G x + Gz z), divergence-free, with a mirror force for Gz != 0
        E(x) = (0, E_0, 0)         (E x B drift along x, with v_E = E_0 / B_0)

    JB[i, j] = dB_i / dx_j is exact.
    """

    def __init__(self, B_0: float, G: float, E_0: float, Gz: float = 0.0):
        self.B_0 = B_0
        self.G = G
        self.E_0 = E_0
        self.Gz = Gz

    def B(self, _t, r: ArrayLike) -> np.ndarray:
        r = np.asarray(r, dtype=float)
        return np.array(
            [-self.Gz * r[0], 0.0, self.B_0 + self.G * r[0] + self.Gz * r[2]]
        )

    def E(self, _t, _r: ArrayLike) -> np.ndarray:
        return np.array([0.0, self.E_0, 0.0])

    def JB(self, _t, _r: ArrayLike) -> np.ndarray:
        JB = np.zeros((3, 3))
        JB[0, 0] = -self.Gz
        JB[2, 0] = self.G
        JB[2, 2] = self.Gz
        return JB


class emfields_grid_units(emfields_gradient):
    """The same fields, taking positions in units of R_E, as ggcmpy.tracing fields do."""

    def B(self, _t, r: ArrayLike) -> np.ndarray:
        return super().B(0.0, R_E * np.asarray(r, dtype=float))

    def E(self, _t, r: ArrayLike) -> np.ndarray:
        return super().E(0.0, R_E * np.asarray(r, dtype=float))

    def JB(self, _t, r: ArrayLike) -> np.ndarray:
        return R_E * super().JB(0.0, R_E * np.asarray(r, dtype=float))


def make_prts_df(x0: np.ndarray, v0: np.ndarray, id: float = 0.0) -> pd.DataFrame:
    """Single particle at time 0, with u = gamma v / c."""
    gamma = 1.0 / np.sqrt(1.0 - (np.linalg.norm(v0) / constants.c) ** 2)
    u0 = gamma * v0 / constants.c
    return pd.DataFrame(
        [[id, 0.0, *x0, *u0, make_state()]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )


def boris_gc(
    fields: emfields_gradient,
    q: float,
    m: float,
    x0: np.ndarray,
    v0: np.ndarray,
    t_final: float,
    dt_max_gyro: float = 1.0 / 50.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Boris trajectory and the guiding centers derived from it, in SI units."""
    boris = integrator.boris_python(fields, q, m)
    _, df = boris.integrate(
        make_prts_df(x0, v0),
        t_final=t_final,
        dt_max_gyro=dt_max_gyro,
        snapshot_interval_steps=1,
    )
    return df, guiding_center.to_guiding_center(df, q, m, fields)


def interp_to(df_ref: pd.DataFrame, t: np.ndarray, columns: list[str]) -> pd.DataFrame:
    """Linearly interpolate the reference columns onto the times t."""
    return pd.DataFrame(
        {c: np.interp(t, df_ref.time.to_numpy(), df_ref[c].to_numpy()) for c in columns}
    )


@pytest.mark.parametrize("n_gyro", [5, 20])
def test_gc_integrator_matches_boris_guiding_center(n_gyro):
    """
    gc_integrator agrees with the guiding centers derived from a Boris trajectory
    in a field with a gradient and an E x B drift.
    """
    q = -constants.e  # [C]
    m = constants.m_e  # [kg]
    B_0 = 1e-8  # [T]
    G = B_0 / 1e5  # [T/m], gradient length scale 100 km
    E_0 = 1e-4  # [V/m], E x B drift speed 1e4 m/s
    fields = emfields_gradient(B_0, G, E_0)

    x0 = np.zeros(3)  # [m]
    v0 = np.array([0.0, 1e6, 3e5])  # [m/s]: gyration plus parallel motion
    rho = m * np.linalg.norm(v0[:2]) / (abs(q) * B_0)  # gyroradius [m]
    omega = abs(q) * B_0 / m  # gyrofrequency [rad/s]
    t_final = n_gyro * 2 * np.pi / omega

    df, df_boris_gc = boris_gc(fields, q, m, x0, v0, t_final)
    gcs = guiding_center.to_guiding_center(make_prts_df(x0, v0), q, m, fields)

    gc = integrator.gc_integrator(fields, q, m)
    _, df_gc = gc.integrate(gcs, df.time.iloc[-1], snapshot_interval=t_final / 200)
    ref = interp_to(df_boris_gc, df_gc.time.to_numpy(), ["x", "y", "z", "u1"])

    # the guiding centers agree to 1% of the gyroradius
    pos_err = np.abs(
        df_gc[["x", "y", "z"]].to_numpy() - ref[["x", "y", "z"]].to_numpy()
    )
    assert pos_err.max() < 1e-2 * rho
    # mu is conserved exactly by the integrator. The value agrees with the mean of
    # the Boris-derived mu: that varies by a few percent along the orbit, because E
    # does work during the gyration, so the instantaneous values are not constant.
    assert np.all(df_gc.u1 == df_gc.u1.iloc[0])
    assert np.isclose(df_gc.u1.iloc[0], df_boris_gc.u1.mean(), rtol=1e-3, atol=0.0)


@pytest.mark.parametrize(
    ("q", "m"),
    [(-constants.e, constants.m_e), (constants.e, constants.m_p)],
    ids=["electron", "proton"],
)
def test_gc_integrator_exb_drift(q, m):
    """
    With uniform B and E perpendicular to B, the guiding center drifts at
    E x B / B^2 = (E_0 / B_0) x_hat, for either sign of charge. The parallel
    motion is unaffected by E, and mu is conserved.
    """
    B_0 = 1e-8  # [T]
    E_0 = 1e-4  # [V/m]
    fields = emfields_gradient(B_0, 0.0, E_0)
    gc = integrator.gc_integrator(fields, q, m)

    x0 = np.zeros(3)  # [m]
    v0 = np.array([0.0, 1e5, 2e5])  # [m/s]
    omega = abs(q) * B_0 / m  # [rad/s], the slower species has the longer period
    t_final = 3 * 2 * np.pi / omega
    gcs = guiding_center.to_guiding_center(make_prts_df(x0, v0), q, m, fields)

    _, df = gc.integrate(gcs, t_final, snapshot_interval=t_final / 199)

    drift = E_0 / B_0  # [m/s]
    slope_x = np.polyfit(df.time, df.x, 1)[0]
    assert np.isclose(slope_x, drift, rtol=1e-6, atol=0.0)
    # no drift along y (the direction of E), and u_par is constant
    assert np.allclose(df.y, df.y.iloc[0], rtol=0.0, atol=1e-6 * drift * t_final)
    assert np.allclose(df.u0, df.u0.iloc[0], rtol=1e-8, atol=0.0)
    assert np.all(df.u1 == df.u1.iloc[0])


def test_gc_integrator_stops_at_field_boundary():
    """a particle stops where the field becomes invalid, with state FIELD_INVALID"""

    class emfields_bounded(emfields_gradient):
        def B(self, _t, r: ArrayLike) -> np.ndarray:
            r = np.asarray(r, dtype=float)
            if r[0] > 1.0:  # [m]
                return np.full(3, np.nan)
            return super().B(0.0, r)

    fields = emfields_bounded(1e-8, 0.0, 1e-4)
    q, m = -constants.e, constants.m_e
    gcs = guiding_center.to_guiding_center(
        make_prts_df(np.zeros(3), np.array([0.0, 1e5, 2e5])), q, m, fields
    )
    gc = integrator.gc_integrator(fields, q, m)
    # the E x B drift takes the guiding center past x = 1 m within this time
    final, _ = gc.integrate(gcs, 1e-2)

    assert final.state.iloc[0] == state.FIELD_INVALID | GCA
    assert final.time.iloc[0] < 1e-2
    np.testing.assert_allclose(final.x.iloc[0], 1.0, rtol=1e-6)


def test_gc_integrator_converged_in_tolerance():
    """the result does not depend on the solver tolerance, in a field with a gradient"""
    q = -constants.e
    m = constants.m_e
    B_0 = 1e-8
    fields = emfields_gradient(B_0, B_0 / 1e5, 1e-4)
    gc = integrator.gc_integrator(fields, q, m)

    x0 = np.zeros(3)
    v0 = np.array([0.0, 1e6, 3e5])
    rho = m * np.linalg.norm(v0[:2]) / (abs(q) * B_0)
    omega = abs(q) * B_0 / m
    t_final = 20 * 2 * np.pi / omega
    gcs = guiding_center.to_guiding_center(make_prts_df(x0, v0), q, m, fields)

    _, loose = gc.integrate(gcs, t_final, snapshot_interval=t_final / 399, rtol=1e-6)
    _, tight = gc.integrate(gcs, t_final, snapshot_interval=t_final / 399, rtol=1e-11)
    err = np.abs(loose[["x", "y", "z"]].to_numpy() - tight[["x", "y", "z"]].to_numpy())
    assert err.max() < 1e-9 * rho


@pytest.mark.parametrize("n_gyro", [5, 20])
def test_gc_integrator_matches_boris_at_high_energy(n_gyro):
    """
    At gamma ~ 20 (10 MeV electrons), gc_integrator agrees with the relativistic
    guiding centers derived from a Boris trajectory. eps = rho / L ~ 1e-3.
    """
    q = -constants.e
    m = constants.m_e
    B_0 = 2.5e-4  # [T]
    L = 1e5  # [m], gradient length scale
    fields = emfields_gradient(B_0, B_0 / L, 1.0, Gz=B_0 / L)

    x0 = np.zeros(3)
    E_kin = 1e7 * constants.e  # [J], 10 MeV
    gamma_kin = 1.0 + E_kin / (m * constants.c**2)
    speed = constants.c * np.sqrt(1.0 - 1.0 / gamma_kin**2)
    v0 = speed * np.array([0.0, 1.0, 0.5]) / np.linalg.norm([1.0, 0.5])
    gamma = 1.0 / np.sqrt(1.0 - np.dot(v0, v0) / constants.c**2)
    rho = gamma * m * np.linalg.norm(v0[:2]) / (abs(q) * B_0)
    omega = abs(q) * B_0 / (gamma * m)
    t_final = n_gyro * 2 * np.pi / omega

    df, df_boris_gc = boris_gc(fields, q, m, x0, v0, t_final)
    gcs = guiding_center.to_guiding_center(make_prts_df(x0, v0), q, m, fields)

    gc = integrator.gc_integrator(fields, q, m)
    _, df_gc = gc.integrate(gcs, df.time.iloc[-1], snapshot_interval=t_final / 200)
    ref = interp_to(df_boris_gc, df_gc.time.to_numpy(), ["x", "y", "z", "u0", "u1"])

    pos_err = np.abs(
        df_gc[["x", "y", "z"]].to_numpy() - ref[["x", "y", "z"]].to_numpy()
    )
    assert pos_err.max() < 2e-3 * rho
    # u_par = gamma v_par / c, and the mirror force changes it along the orbit
    assert np.abs(df_gc.u0 - ref.u0).max() < 2e-3 * np.abs(ref.u0).max()
    assert np.all(df_gc.u1 == df_gc.u1.iloc[0])
    assert np.isclose(df_gc.u1.iloc[0], df_boris_gc.u1.mean(), rtol=1e-5, atol=0.0)


def test_gc_integrator_stops_at_start_if_gca_violated():
    """a particle that violates the GCA at its starting position stops at once"""

    class emfields_strong_E(emfields_gradient):
        def E(self, _t, _r: ArrayLike) -> np.ndarray:
            return np.array([0.0, 2 * constants.c * self.B_0, 0.0])

    fields = emfields_strong_E(1e-8, 0.0, 0.0)
    q, m = -constants.e, constants.m_e
    gcs = guiding_center.to_guiding_center(
        make_prts_df(np.zeros(3), np.array([0.0, 1e6, 0.0])), q, m, fields
    )
    gc = integrator.gc_integrator(fields, q, m)
    final, _ = gc.integrate(gcs, 1e-6)

    assert final.state.iloc[0] == state.GCA_VIOLATED | GCA
    assert final.time.iloc[0] == 0.0


def test_gc_integrator_eps_criterion_stops_at_start():
    """rho / L above eps_max is a GCA violation"""
    q, m = -constants.e, constants.m_e
    B_0 = 1e-8
    fields = emfields_gradient(B_0, B_0 / 1e5, 1e-4)
    gcs = guiding_center.to_guiding_center(
        make_prts_df(np.zeros(3), np.array([0.0, 1e6, 3e5])), q, m, fields
    )
    gc = integrator.gc_integrator(fields, q, m)
    final, _ = gc.integrate(gcs, 1e-3, eps_max=1e-4)
    assert final.state.iloc[0] == state.GCA_VIOLATED | GCA
    final_ok, _ = gc.integrate(gcs, 1e-3)
    assert final_ok.state.iloc[0] == state.VALID | GCA


def test_gc_integrator_particles_are_independent_and_keep_id():
    """each row is integrated on its own, and the id is preserved"""
    q, m = -constants.e, constants.m_e
    B_0 = 1e-8
    fields = emfields_gradient(B_0, B_0 / 1e5, 1e-4)
    gc = integrator.gc_integrator(fields, q, m)
    omega = abs(q) * B_0 / m
    t_final = 2 * 2 * np.pi / omega

    v_a = np.array([0.0, 1e6, 3e5])
    v_b = np.array([0.0, 5e5, -1e5])
    gcs_a = guiding_center.to_guiding_center(
        make_prts_df(np.zeros(3), v_a, id=7.0), q, m, fields
    )
    gcs_b = guiding_center.to_guiding_center(
        make_prts_df(np.array([10.0, 0, 0]), v_b, id=3.0), q, m, fields
    )
    gcs = pd.concat([gcs_a, gcs_b], ignore_index=True)

    final, _ = gc.integrate(gcs, t_final)
    final_a, _ = gc.integrate(gcs_a, t_final)
    final_b, _ = gc.integrate(gcs_b, t_final)

    assert list(final.id) == [7.0, 3.0]
    np.testing.assert_allclose(
        final.iloc[0].to_numpy(), final_a.iloc[0].to_numpy(), rtol=1e-12
    )
    np.testing.assert_allclose(
        final.iloc[1].to_numpy(), final_b.iloc[0].to_numpy(), rtol=1e-12
    )


def test_gc_integrator_snapshot_grid_and_columns():
    """snapshots are on a regular grid including start and t_final, with the input columns"""
    q, m = -constants.e, constants.m_e
    B_0 = 1e-8
    fields = emfields_gradient(B_0, B_0 / 1e5, 1e-4)
    gc = integrator.gc_integrator(fields, q, m)
    gcs = guiding_center.to_guiding_center(
        make_prts_df(np.zeros(3), np.array([0.0, 1e6, 3e5])), q, m, fields
    )
    t_final = 1e-3
    interval = 1e-4

    final, snaps = gc.integrate(gcs, t_final, snapshot_interval=interval)

    np.testing.assert_allclose(snaps.time.to_numpy()[0], 0.0)
    np.testing.assert_allclose(snaps.time.to_numpy()[-1], t_final)
    np.testing.assert_allclose(np.diff(snaps.time.to_numpy()[:-1]), interval, rtol=1e-9)
    expected = ["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"]
    assert list(final.columns) == expected
    assert list(snaps.columns) == expected
    assert set(expected) - {"state"} <= set(gcs.columns)


def test_gc_integrator_continues_from_output():
    """integrating to T/2 and then from the output to T equals one run to T"""
    q, m = -constants.e, constants.m_e
    B_0 = 1e-8
    fields = emfields_gradient(B_0, B_0 / 1e5, 1e-4)
    gc = integrator.gc_integrator(fields, q, m)
    gcs = guiding_center.to_guiding_center(
        make_prts_df(np.zeros(3), np.array([0.0, 1e6, 3e5])), q, m, fields
    )
    omega = abs(q) * B_0 / m
    t_final = 4 * 2 * np.pi / omega
    rho = m * 1e6 / (abs(q) * B_0)

    half, _ = gc.integrate(gcs, t_final / 2)
    continued, _ = gc.integrate(half, t_final)
    full, _ = gc.integrate(gcs, t_final)

    err = np.abs(
        continued[["x", "y", "z"]].to_numpy() - full[["x", "y", "z"]].to_numpy()
    )
    assert err.max() < 1e-6 * rho


def test_gc_integrator_scale_r_matches_si():
    """positions in R_E with scale_r = R_E give the same result as SI positions"""
    q, m = -constants.e, constants.m_e
    B_0 = 1e-8
    x0 = np.zeros(3)
    v0 = np.array([0.0, 1e6, 3e5])
    omega = abs(q) * B_0 / m
    t_final = 3 * 2 * np.pi / omega

    fields_si = emfields_gradient(B_0, B_0 / 1e5, 1e-4)
    gc_si = integrator.gc_integrator(fields_si, q, m)
    gcs_si = guiding_center.to_guiding_center(make_prts_df(x0, v0), q, m, fields_si)
    final_si, _ = gc_si.integrate(gcs_si, t_final)

    fields_grid = emfields_grid_units(B_0, B_0 / 1e5, 1e-4)
    gc_grid = integrator.gc_integrator(fields_grid, q, m, scale_r=R_E)
    gcs_grid = guiding_center.to_guiding_center(
        make_prts_df(x0 / R_E, v0), q, m, fields_grid, scale_r=R_E
    )
    final_grid, _ = gc_grid.integrate(gcs_grid, t_final)

    np.testing.assert_allclose(
        final_grid[["x", "y", "z"]].to_numpy(),
        final_si[["x", "y", "z"]].to_numpy() / R_E,
        rtol=1e-9,
    )
    np.testing.assert_allclose(final_grid.u0, final_si.u0, rtol=1e-9)
    np.testing.assert_allclose(final_grid.u1, final_si.u1, rtol=1e-9)


def test_gc_integrator_snapshot_on_equator_crossing():
    """
    In a uniform B along z, the guiding center moves along z at u_par. It crosses
    z = 0 once, at a known time, and that state is reported as a snapshot. The
    final state does not depend on the flag.
    """
    q, m = -constants.e, constants.m_e
    B_0 = 1e-8
    fields = emfields_gradient(B_0, 0.0, 0.0)
    gc = integrator.gc_integrator(fields, q, m)
    z0, vz = 1.0, -3e5  # [m], [m/s]: crosses z = 0 at t = z0 / |vz|
    gcs = guiding_center.to_guiding_center(
        make_prts_df(np.array([0.0, 0.0, z0]), np.array([0.0, 1e5, vz])), q, m, fields
    )
    t_final = 1e-5

    final, snaps = gc.integrate(gcs, t_final, snapshot_on_equator_crossing=True)
    final_plain, _ = gc.integrate(gcs, t_final)

    crossings = snaps  # no snapshot_interval, so only the crossings
    assert len(crossings) == 1
    np.testing.assert_allclose(crossings.z.iloc[0], 0.0, atol=1e-9)
    np.testing.assert_allclose(crossings.time.iloc[0], z0 / abs(vz), rtol=1e-9)
    np.testing.assert_allclose(
        final.drop(columns="state").to_numpy(),
        final_plain.drop(columns="state").to_numpy(),
    )


@pytest.mark.parametrize("box_cls", [box_event_python, box_event_cxx])
def test_gc_integrator_box_event_stops_at_crossing(box_cls):
    """a user event stops the guiding center where it leaves the box, with its state"""
    fields = emfields_gradient(1e-8, 0.0, 1e-4)
    q, m = -constants.e, constants.m_e
    gcs = guiding_center.to_guiding_center(
        make_prts_df(np.zeros(3), np.array([0.0, 1e5, 2e5])), q, m, fields
    )
    # the guiding center starts near x = -57 m and drifts in +x, so the box's upper
    # bound at x = -10 m is crossed at about 5 ms. z is left open: the parallel motion
    # along B would reach any finite z bound first.
    box = box_cls(np.array([-100.0, -100.0, -1.0e9]), np.array([-10.0, 100.0, 1.0e9]))
    gc = integrator.gc_integrator(fields, q, m)
    final, _ = gc.integrate(gcs, 1e-2, events=[box])

    assert final.state.iloc[0] == state.OUT_OF_BOUNDS | GCA
    np.testing.assert_allclose(final.x.iloc[0], -10.0, rtol=1e-6)


def test_gc_integrator_unreached_event_does_not_stop():
    """an event that is never reached leaves the guiding center VALID"""
    fields = emfields_gradient(1e-8, 0.0, 1e-4)
    q, m = -constants.e, constants.m_e
    gcs = guiding_center.to_guiding_center(
        make_prts_df(np.zeros(3), np.array([0.0, 1e5, 2e5])), q, m, fields
    )
    box = box_event_python(
        np.array([-100.0, -100.0, -100.0]), np.array([100.0, 100.0, 100.0])
    )
    gc = integrator.gc_integrator(fields, q, m)
    final, _ = gc.integrate(gcs, 1e-4, events=[box])

    assert final.state.iloc[0] == state.VALID | GCA


def test_gyrophase_advances_with_the_gyrofrequency_and_wraps():
    """phi' = -q B / (gamma m) in a uniform field, and phi is wrapped to (-pi, pi]"""
    q, m = -constants.e, constants.m_e
    B_0, u_par, mu_hat = 1e-8, 0.1, 0.5 * 0.2**2 / 1e-8
    fields = emfields_gradient(B_0, 0.0, 0.0)
    gamma = np.sqrt(1.0 + u_par**2 + 2.0 * mu_hat * B_0)
    om = -q * B_0 / (gamma * m)
    seed = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, u_par, mu_hat, 0.5, make_state(gca=True)]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )
    gc = integrator.gc_integrator(fields, q, m)
    t_final = 7.3 * 2 * np.pi / om
    _, snaps = gc.integrate(seed, t_final, snapshot_interval=t_final / 50)
    expected = np.angle(np.exp(1j * (0.5 + om * snaps.time)))
    dphi = np.angle(np.exp(1j * (snaps.u2 - expected)))
    np.testing.assert_allclose(dphi, 0.0, atol=1e-5)
    assert snaps.u2.abs().max() <= np.pi


def test_a_seed_without_a_gyrophase_comes_out_without_one():
    fields = emfields_gradient(1e-8, 0.0, 0.0)
    seed = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, 0.1, 1e3, np.nan, make_state(gca=True)]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )
    gc = integrator.gc_integrator(fields, -constants.e, constants.m_e)
    final, _ = gc.integrate(seed, 1e-4)
    assert np.isnan(final.u2.iloc[0])
    assert np.isfinite(final.x.iloc[0])


def test_gyrophase_follows_a_boris_orbit_in_a_dipole():
    """over ~20 gyrations in a dipole the GCA phase stays within the O(rho/L) error"""
    q, m = -constants.e, constants.m_e
    fields = emfields.dipole_python(np.array([0.0, 0.0, -8.0e22]))
    x0 = np.array([5.0 * constants.radius_earth, 0.0, 0.0])
    u0 = 0.8 * np.array([0.0, 1.0, 1.0]) / np.sqrt(2.0)
    prts = pd.DataFrame(
        [[0, 0.0, *x0, *u0, make_state()]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )
    om = abs(q) * np.linalg.norm(fields.B(0.0, x0)) / (np.sqrt(1.0 + u0 @ u0) * m)
    t_final = 20 * 2 * np.pi / om
    _, df = integrator.boris_python(fields, q, m).integrate(
        prts, t_final=t_final, dt_max_gyro=0.02, snapshot_interval_steps=20
    )
    ref = guiding_center.to_guiding_center(df, q, m, fields)

    gc = integrator.gc_integrator(fields, q, m)
    _, snaps = gc.integrate(ref.iloc[[0]], t_final, snapshot_interval=t_final / 20)
    # compare at the Boris snapshot nearest to each GCA snapshot, as the phase
    # advances ~ om per second: use the GCA phase at the Boris times via om * dt
    idx = np.searchsorted(ref.time.to_numpy(), snaps.time.to_numpy()).clip(
        0, len(ref) - 1
    )
    dt = snaps.time.to_numpy() - ref.time.to_numpy()[idx]
    dphi = np.angle(
        np.exp(1j * (snaps.u2.to_numpy() - dt * om - ref.u2.to_numpy()[idx]))
    )
    # 20 gyrations at rho/L ~ 1e-3 is about 0.1 rad
    assert np.abs(dphi).max() < 0.3


def _dipole_seed(
    u: float = 0.4, alpha: float = np.pi / 3, r: float = 5.0
) -> pd.DataFrame:
    """a guiding center on the x axis in an Earth dipole, from a particle there"""
    x0 = np.array([r * constants.radius_earth, 0.0, 0.0])
    u0 = u * np.array([0.0, np.sin(alpha), np.cos(alpha)])
    return pd.DataFrame(
        [[0, 0.0, *x0, *u0, make_state()]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )


@pytest.mark.parametrize(("q", "m", "u"), [(-constants.e, constants.m_e, 0.4)])
def test_gc_integrator_cxx_matches_python(q, m, u):
    """the same method and tolerances as the Python integrator: a bounce in a dipole
    gives the same final state and the same equator crossings"""
    moment = np.array([0.0, 0.0, -8.0e22])
    py, cxx = emfields.dipole_python(moment), emfields.dipole_cxx(moment)
    gcs = guiding_center.to_guiding_center(_dipole_seed(u), q, m, py)
    om = abs(q) * np.linalg.norm(py.B(0.0, gcs[["x", "y", "z"]].to_numpy()[0])) / m
    t_final = 2.0  # s, about one bounce of a 100 keV electron at L = 5

    final_py, snaps_py = integrator.gc_integrator(py, q, m).integrate(
        gcs, t_final, snapshot_on_equator_crossing=True
    )
    final_cxx, snaps_cxx = integrator.gc_integrator_cxx(cxx, q, m).integrate(
        gcs, t_final, snapshot_on_equator_crossing=True
    )
    assert om > 0
    assert final_cxx.state.iloc[0] == final_py.state.iloc[0] == make_state(gca=True)
    assert final_cxx.time.iloc[0] == pytest.approx(t_final)
    for col in ["x", "y", "z"]:
        assert final_cxx[col].iloc[0] == pytest.approx(final_py[col].iloc[0], abs=1.0)
    assert final_cxx.u0.iloc[0] == pytest.approx(final_py.u0.iloc[0], rel=1e-7)
    assert final_cxx.u1.iloc[0] == pytest.approx(final_py.u1.iloc[0], rel=1e-9)
    dphi = np.angle(np.exp(1j * (final_cxx.u2.iloc[0] - final_py.u2.iloc[0])))
    assert abs(dphi) < 1e-4

    assert len(snaps_cxx) == len(snaps_py) > 0
    np.testing.assert_allclose(snaps_cxx.time, snaps_py.time, rtol=1e-9)
    np.testing.assert_allclose(snaps_cxx.x, snaps_py.x, atol=1.0)


def test_gc_integrator_cxx_snapshots_every_n_steps_and_needs_gca_rows():
    moment = np.array([0.0, 0.0, -8.0e22])
    cxx = emfields.dipole_cxx(moment)
    q, m = -constants.e, constants.m_e
    prts = _dipole_seed()
    gc = integrator.gc_integrator_cxx(cxx, q, m)
    with pytest.raises(ValueError, match="guiding-center"):
        gc.integrate(prts, 1.0)

    gcs = guiding_center.to_guiding_center(prts, q, m, cxx)
    final, snaps = gc.integrate(gcs, 0.5, snapshot_interval_steps=2)
    assert len(final) == 1
    assert len(snaps) >= 2
    assert (snaps.state == make_state(state.SNAPSHOT_INTERVAL, gca=True)).all()
    assert snaps.time.is_monotonic_increasing
