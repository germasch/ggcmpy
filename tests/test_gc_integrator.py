from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from numpy.typing import ArrayLike

from ggcmpy import constants
from ggcmpy.tracing import guiding_center, integrator


class emfields_gradient:
    """
    Analytic fields with a gradient and E x B drift, in SI units:

        B(x) = (-Gz x, 0, B_0 + G x + Gz z), divergence-free, with a mirror force for Gz != 0
        E(x) = (0, E_0, 0)         (E x B drift along x, with v_E = E_0 / B_0)

    JB[i, j] = dB_i / dx_j is exact. Grid units are not used (scale_* = 1).
    """

    def __init__(self, B_0: float, G: float, E_0: float, Gz: float = 0.0):
        self.B_0 = B_0
        self.G = G
        self.E_0 = E_0
        self.Gz = Gz

    def B(self, r: ArrayLike) -> np.ndarray:
        r = np.asarray(r, dtype=float)
        return np.array(
            [-self.Gz * r[0], 0.0, self.B_0 + self.G * r[0] + self.Gz * r[2]]
        )

    def E(self, r: ArrayLike) -> np.ndarray:  # noqa: ARG002
        return np.array([0.0, self.E_0, 0.0])

    def JB(self, r: ArrayLike) -> np.ndarray:  # noqa: ARG002
        JB = np.zeros((3, 3))
        JB[0, 0] = -self.Gz
        JB[2, 0] = self.G
        JB[2, 2] = self.Gz
        return JB


def make_prts_df(x0: np.ndarray, v0: np.ndarray) -> pd.DataFrame:
    """Single particle (id 0) at time 0, with u = gamma v / c."""
    gamma = 1.0 / np.sqrt(1.0 - (np.linalg.norm(v0) / constants.c) ** 2)
    u0 = gamma * v0 / constants.c
    return pd.DataFrame(
        [[0.0, 0.0, *x0, *u0]],
        columns=["id", "time", "x", "y", "z", "ux", "uy", "uz"],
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
    v_perp = np.linalg.norm(v0[:2])
    rho = m * v_perp / (abs(q) * B_0)  # gyroradius [m]
    omega = abs(q) * B_0 / m  # gyrofrequency [rad/s]
    t_final = n_gyro * 2 * np.pi / omega

    boris = integrator.boris_python(fields, q, m)
    _, df = boris.integrate(
        make_prts_df(x0, v0),
        t_final=t_final,
        dt_max_gyro=1.0 / 50.0,
        snapshot_interval_steps=1,
    )
    df_boris_gc = guiding_center.to_guiding_center(df, q, m, fields)

    gc = integrator.gc_integrator(fields, q, m)
    df_gc = gc(gc.initial_state(x0, v0), df.time.to_numpy())

    assert len(df_gc) == len(df)
    # the guiding centers agree to 1% of the gyroradius
    pos_err = np.abs(
        df_gc[["x_gc", "y_gc", "z_gc"]].to_numpy()
        - df_boris_gc[["x_gc", "y_gc", "z_gc"]].to_numpy()
    )
    assert pos_err.max() < 1e-2 * rho
    # mu is conserved exactly by the integrator. The value agrees with the mean of
    # the Boris-derived mu: that varies by a few percent along the orbit, because E
    # does work during the gyration, so the instantaneous values are not constant.
    assert np.all(df_gc.mu == df_gc.mu.iloc[0])
    assert np.isclose(df_gc.mu.iloc[0], df_boris_gc.mu.mean(), rtol=1e-3, atol=0.0)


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
    t = np.linspace(0.0, 3 * 2 * np.pi / omega, 200)

    df = gc(gc.initial_state(x0, v0), t)

    drift = E_0 / B_0  # [m/s]
    slope_x = np.polyfit(df.time, df.x_gc, 1)[0]
    assert np.isclose(slope_x, drift, rtol=1e-6, atol=0.0)
    # no drift along y (the direction of E), and u_par is constant
    assert np.allclose(df.y_gc, df.y_gc.iloc[0], rtol=0.0, atol=1e-6 * drift * t[-1])
    assert np.allclose(df.u_par, df.u_par.iloc[0], rtol=1e-8, atol=0.0)
    assert np.all(df.mu == df.mu.iloc[0])


def test_gc_integrator_raises_outside_field():
    """the integration fails if the guiding center leaves the region where B is defined"""

    class emfields_bounded(emfields_gradient):
        def B(self, r: ArrayLike) -> np.ndarray:
            r = np.asarray(r, dtype=float)
            if r[0] > 1.0:  # [m]
                return np.full(3, np.nan)
            return super().B(r)

    B_0 = 1e-8
    fields = emfields_bounded(B_0, 0.0, 1e-4)
    gc = integrator.gc_integrator(fields, -constants.e, constants.m_e)
    x0 = np.zeros(3)
    v0 = np.array([0.0, 1e5, 2e5])
    # the E x B drift takes the guiding center past x = 1 m within this time
    t = np.linspace(0.0, 1e-2, 50)
    with pytest.raises(RuntimeError, match="failed"):
        gc(gc.initial_state(x0, v0), t)


def test_gc_integrator_converged_in_tolerance():
    """the result does not depend on the solver tolerance, in a field with a gradient"""
    q = -constants.e
    m = constants.m_e
    B_0 = 1e-8
    G = B_0 / 1e5
    fields = emfields_gradient(B_0, G, 1e-4)
    gc = integrator.gc_integrator(fields, q, m)

    x0 = np.zeros(3)
    v0 = np.array([0.0, 1e6, 3e5])
    rho = m * np.linalg.norm(v0[:2]) / (abs(q) * B_0)
    omega = abs(q) * B_0 / m
    t = np.linspace(0.0, 20 * 2 * np.pi / omega, 400)
    y0 = gc.initial_state(x0, v0)

    loose = gc(y0, t, rtol=1e-6)
    tight = gc(y0, t, rtol=1e-11)
    err = np.abs(
        loose[["x_gc", "y_gc", "z_gc"]].to_numpy()
        - tight[["x_gc", "y_gc", "z_gc"]].to_numpy()
    )
    assert err.max() < 1e-9 * rho


@pytest.mark.parametrize("n_gyro", [5, 20])
def test_gc_relativistic_matches_boris_guiding_center(n_gyro):
    """
    At gamma ~ 20 (10 MeV electrons), the relativistic integrator agrees with the
    relativistic guiding centers derived from a Boris trajectory. eps = rho / L ~ 1e-3.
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

    boris = integrator.boris_python(fields, q, m)
    _, df = boris.integrate(
        make_prts_df(x0, v0),
        t_final=t_final,
        dt_max_gyro=1.0 / 50.0,
        snapshot_interval_steps=1,
    )
    df_boris_gc = guiding_center.to_guiding_center(df, q, m, fields)

    gc = integrator.gc_relativistic_integrator(fields, q, m)
    df_gc = gc(gc.initial_state(x0, v0), df.time.to_numpy())

    pos_err = np.abs(
        df_gc[["x_gc", "y_gc", "z_gc"]].to_numpy()
        - df_boris_gc[["x_gc", "y_gc", "z_gc"]].to_numpy()
    )
    assert pos_err.max() < 2e-3 * rho
    # u_par = gamma v_par / c, and the mirror force changes it along the orbit
    assert (
        np.abs(df_gc.u_par - df_boris_gc.u_par).max()
        < 2e-3 * np.abs(df_boris_gc.u_par).max()
    )
    assert np.all(df_gc.mu == df_gc.mu.iloc[0])
    assert np.isclose(df_gc.mu.iloc[0], df_boris_gc.mu.mean(), rtol=1e-5, atol=0.0)


def test_gc_relativistic_reduces_to_nonrelativistic():
    """for gamma -> 1 the relativistic integrator agrees with the nonrelativistic one"""
    q = -constants.e
    m = constants.m_e
    B_0 = 1e-8
    fields = emfields_gradient(B_0, B_0 / 1e5, 1e-4)
    x0 = np.zeros(3)
    v0 = np.array([0.0, 1e6, 3e5])
    rho = m * np.linalg.norm(v0[:2]) / (abs(q) * B_0)
    omega = abs(q) * B_0 / m
    t = np.linspace(0.0, 5 * 2 * np.pi / omega, 200)

    nr = integrator.gc_integrator(fields, q, m)
    rl = integrator.gc_relativistic_integrator(fields, q, m)
    df_nr = nr(nr.initial_state(x0, v0), t)
    df_rl = rl(rl.initial_state(x0, v0), t)

    err = np.abs(
        df_rl[["x_gc", "y_gc", "z_gc"]].to_numpy()
        - df_nr[["x_gc", "y_gc", "z_gc"]].to_numpy()
    )
    assert err.max() < 1e-4 * rho


@pytest.mark.parametrize(
    ("q", "m"),
    [(-constants.e, constants.m_e), (constants.e, constants.m_p)],
    ids=["electron", "proton"],
)
def test_gc_relativistic_exb_drift(q, m):
    """the E x B drift is E_0 / B_0 along x, as in the nonrelativistic case"""
    B_0 = 1e-8
    E_0 = 1e-4
    fields = emfields_gradient(B_0, 0.0, E_0)
    gc = integrator.gc_relativistic_integrator(fields, q, m)

    x0 = np.zeros(3)
    v0 = np.array([0.0, 1e5, 2e5])
    omega = abs(q) * B_0 / m
    t = np.linspace(0.0, 3 * 2 * np.pi / omega, 200)

    df = gc(gc.initial_state(x0, v0), t)

    drift = E_0 / B_0
    slope_x = np.polyfit(df.time, df.x_gc, 1)[0]
    assert np.isclose(slope_x, drift, rtol=1e-6, atol=0.0)
    assert np.allclose(df.y_gc, df.y_gc.iloc[0], rtol=0.0, atol=1e-6 * drift * t[-1])


def test_gc_relativistic_rejects_e_above_b():
    """the initial state is refused if E_perp >= c B"""

    class emfields_strong_E(emfields_gradient):
        def E(self, r: ArrayLike) -> np.ndarray:  # noqa: ARG002
            return np.array([0.0, 2 * constants.c * self.B_0, 0.0])

    fields = emfields_strong_E(1e-8, 0.0, 0.0)
    gc = integrator.gc_relativistic_integrator(fields, -constants.e, constants.m_e)
    with pytest.raises(ValueError, match="guiding-center approximation fails"):
        gc.initial_state(np.zeros(3), np.array([0.0, 1e6, 0.0]))
