"""
Where the guiding-center approximation breaks down: a Harris-like current sheet,

    B = (B0 tanh(z / L), 0, Bn),

traced with Boris as the reference. At the center of the sheet the field lines have
radius of curvature R_c = L Bn / B0, and the gyroradius there is rho = m c u_perp /
(|q| Bn). The adiabaticity parameter kappa^2 = R_c / rho (Buechner and Zelenyi 1989)
decides whether the magnetic moment is conserved: for kappa^2 >> 1 it is, for
kappa^2 ~ 1 and below the particle meanders (Speiser orbit) and mu is not an invariant.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ggcmpy import constants
from ggcmpy.tracing import guiding_center, integrator, state
from ggcmpy.tracing.common import make_state

Q, M = -constants.e, constants.m_e
B0, BN = 20e-9, 5e-9  # T
U, ALPHA = 0.2, np.pi / 4  # 10 keV electron, pitch angle at the center of the sheet
RHO = M * constants.c * U * np.sin(ALPHA) / (abs(Q) * BN)  # m
U_PAR = U * np.cos(ALPHA)


class Sheet:
    """B = (B0 tanh(z / L), 0, Bn), E = 0, in SI units"""

    def __init__(self, L: float) -> None:
        self.L = L

    def B(self, _t: float, r: np.ndarray) -> np.ndarray:
        return np.array([B0 * np.tanh(r[2] / self.L), 0.0, BN])

    def E(self, _t: float, _r: np.ndarray) -> np.ndarray:
        return np.zeros(3)

    def JB(self, _t: float, r: np.ndarray) -> np.ndarray:
        JB = np.zeros((3, 3))
        JB[0, 2] = B0 / self.L / np.cosh(r[2] / self.L) ** 2
        return JB


def kappa2(L: float) -> float:
    return float(L * BN / B0 / RHO)


def seed() -> pd.DataFrame:
    """at the center of the sheet, where B is along z: u_par along z"""
    return pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, U * np.sin(ALPHA), 0.0, U_PAR, make_state()]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )


def trace(L: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float]:
    """Boris reference (as guiding centers), and the GCA from the same start, for two
    transit times through the sheet. Returns (boris_gc, gca_final, gca_snapshots, T)."""
    fields = Sheet(L)
    t_final = 2.0 * L / (U_PAR * constants.c)
    _, df = integrator.boris_python(fields, Q, M).integrate(
        seed(), t_final=t_final, dt_max_gyro=0.05, snapshot_interval_steps=1
    )
    boris_gc = guiding_center.to_guiding_center(df, Q, M, fields)
    gcs = guiding_center.to_guiding_center(seed(), Q, M, fields)
    final, snaps = integrator.gc_integrator(fields, Q, M).integrate(
        gcs, t_final, snapshot_interval=t_final / 40
    )
    return boris_gc, final, snaps, t_final


def test_kappa2_of_the_cases():
    """the cases below sit at kappa^2 ~ 10, 3 and 0.5"""
    assert kappa2(2e6) == pytest.approx(10.4, rel=0.01)
    assert kappa2(6e5) == pytest.approx(3.1, rel=0.01)
    assert kappa2(1e5) == pytest.approx(0.52, rel=0.01)


def test_adiabatic_sheet_conserves_mu_and_gca_follows_boris():
    """kappa^2 ~ 10: mu comes back to its initial value after the sheet (it dips by
    ~20% inside, where the first-order gyro-gradient correction is missing in the
    guiding-center map), and the GCA runs to the end and agrees with Boris"""
    L = 2e6
    boris_gc, final, snaps, t_final = trace(L)
    mu = boris_gc.u1.to_numpy() / boris_gc.u1.iloc[0]
    assert abs(mu[-1] - 1.0) < 0.01
    assert np.abs(mu - 1.0).max() < 0.3

    assert final.state.iloc[0] == make_state(gca=True)
    assert final.time.iloc[0] == pytest.approx(t_final)
    # the guiding centers agree, in units of the sheet thickness
    for col in ["x", "z"]:
        ref = np.interp(snaps.time, boris_gc.time, boris_gc[col])
        assert np.abs(snaps[col] - ref).max() < 0.03 * L


@pytest.mark.parametrize("L", [6e5, 1e5])
def test_gca_stops_before_the_sheet_is_too_thin(L):
    """kappa^2 ~ 3 and below: the GCA reports GCA_VIOLATED, well before it has crossed
    the sheet"""
    _, final, _, t_final = trace(L)
    assert final.state.iloc[0] == make_state(state.GCA_VIOLATED, gca=True)
    assert final.time.iloc[0] < 0.1 * t_final
    assert abs(final.z.iloc[0]) < 0.2 * L


@pytest.mark.parametrize(("L", "starts"), [(1e5, False), (6e5, False), (4e6, True)])
def test_gca_is_refused_at_the_center_of_a_thin_sheet(L, starts):
    """|grad B| = 0 at the center, so the bend of the field line is what tells: the GCA
    does not start where kappa^2 < 10 (rho / R_c > eps_max = 0.1), though it is
    at z = 0"""
    fields = Sheet(L)
    gcs = guiding_center.to_guiding_center(seed(), Q, M, fields)
    final, _ = integrator.gc_integrator(fields, Q, M).integrate(gcs, 1e-6)
    assert (final.state.iloc[0] == make_state(gca=True)) == starts
    if not starts:
        assert final.state.iloc[0] == make_state(state.GCA_VIOLATED, gca=True)
        assert final.time.iloc[0] == 0.0


def test_mu_is_not_conserved_in_a_thin_sheet():
    """the reference for the stops above: at kappa^2 ~ 0.5, Boris's mu ends far from
    its initial value, with the same seed, so a GCA that carried on would be wrong"""
    boris_gc, _, _, _ = trace(1e5)
    mu = boris_gc.u1.to_numpy() / boris_gc.u1.iloc[0]
    assert np.abs(mu - 1.0).max() > 0.5
