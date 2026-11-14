from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from ggcmpy import constants
from ggcmpy.tracing import guiding_center, integrator


class emfields_gradient:
    """
    Analytic fields with a gradient and E x B drift, in SI units:

        B(x) = (0, 0, B_0 + G x)   (so grad |B| is along x and curl B != 0)
        E(x) = (0, E_0, 0)         (E x B drift along x, with v_E = E_0 / B_0)

    JB[i, j] = dB_i / dx_j is exact. Grid units are not used (scale_* = 1).
    """

    def __init__(self, B_0: float, G: float, E_0: float):
        self.B_0 = B_0
        self.G = G
        self.E_0 = E_0

    def B(self, r: ArrayLike) -> np.ndarray:
        r = np.asarray(r, dtype=float)
        return np.array([0.0, 0.0, self.B_0 + self.G * r[0]])

    def E(self, r: ArrayLike) -> np.ndarray:  # noqa: ARG002
        return np.array([0.0, self.E_0, 0.0])

    def JB(self, r: ArrayLike) -> np.ndarray:  # noqa: ARG002
        JB = np.zeros((3, 3))
        JB[2, 0] = self.G
        return JB


def make_prts_df(x0: np.ndarray, v0: np.ndarray) -> pd.DataFrame:
    """Single particle (id 0) at time 0, with u = gamma v / c."""
    gamma = 1.0 / np.sqrt(1.0 - (np.linalg.norm(v0) / constants.c) ** 2)
    u0 = gamma * v0 / constants.c
    return pd.DataFrame(
        [[0.0, 0.0, *x0, *u0]],
        columns=["id", "time", "x", "y", "z", "ux", "uy", "uz"],
    )


def test_gc_integrator_matches_boris_guiding_center():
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
    t_final = 5 * 2 * np.pi / omega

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
