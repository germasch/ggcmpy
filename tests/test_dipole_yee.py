"""
A 100 keV electron in an analytic dipole field, traced with the Boris pusher and the
guiding-center approximation (GCA), and the same trace in the dipole discretized onto
a Yee grid and interpolated with TSC.

The dipole is divergence-free, so this tests the trace without a div B error. The
mirror time from Boris and from the GCA agree closely, both in the analytic field
and in the Yee-TSC version. This is the reference against which the mirror gap in the
MHD field (tracing_gc notebook) can be compared.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import constants  # type: ignore[import-untyped]

from ggcmpy.tracing import (
    discretize_emfields_yee,
    emfields,
    guiding_center,
    integrator,
)
from ggcmpy.tracing.common import make_state

R_E = 6.371e6  # m
Q, M_E = -constants.e, constants.m_e
DIPOLE = np.array([0.0, 0.0, -8.0e22])  # Earth-like dipole moment [A m^2]
T_FINAL = 0.4  # s, covers the first mirror point (about 0.17 s)


def seed_100keV() -> pd.DataFrame:
    """Electron at x = -5 R_E on the equator, 45 degree pitch angle, 100 keV."""
    E_kin = 100e3 * constants.e
    gamma = 1.0 + E_kin / (M_E * constants.c**2)
    v = constants.c * np.sqrt(1.0 - 1.0 / gamma**2)
    u = gamma * v / np.sqrt(2.0) / constants.c
    return pd.DataFrame(
        [[0, 0.0, -5.0 * R_E, 0.0, 0.0, 0.0, u, u, make_state()]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )


def yee_tsc_dipole() -> emfields.yee_tsc_cxx:
    """The dipole sampled on a Yee grid of [-8, 8] R_E with spacing 0.25 R_E."""
    h = 0.25 * R_E
    nodes = np.arange(-8 * R_E, 8 * R_E + 0.5 * h, h)
    coords = {f"{d}_nc": nodes for d in "xyz"}
    coords |= dict.fromkeys("xyz", 0.5 * (nodes[:-1] + nodes[1:]))
    ds = discretize_emfields_yee(coords, emfields.dipole_cxx(DIPOLE))
    return emfields.yee_tsc_cxx(ds)


def mirror_time(df: pd.DataFrame) -> float:
    """Time of the first sign change of u_par, interpolated linearly."""
    t = df.time.to_numpy()
    s = np.sign(df.u_par.to_numpy())
    idx = np.where(s[1:] * s[:-1] < 0)[0]
    assert len(idx) > 0, "no mirror point within T_FINAL"
    i = idx[0]
    return float(t[i] + (t[i + 1] - t[i]) * s[i] / (s[i] - s[i + 1]))


def trace_boris_and_gca(fields: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Boris trace of the seed and the GCA from the same seed, in the same field."""
    scales = {"scale_B": 1.0, "scale_E": 1.0, "scale_r": 1.0}  # SI
    prts0 = seed_100keV()
    _, snaps = integrator.boris_cxx(fields, Q, M_E, **scales).integrate(
        prts0.copy(), t_final=T_FINAL, snapshot_interval_steps=5
    )
    gc_boris = guiding_center.to_guiding_center(snaps, Q, M_E, fields, **scales)
    gcs_seed = guiding_center.to_guiding_center(prts0, Q, M_E, fields, **scales)
    _, gc_gca = integrator.gc_integrator(fields, Q, M_E, **scales).integrate(
        gcs_seed, T_FINAL, snapshot_interval=T_FINAL / 2000
    )
    return gc_boris, gc_gca


@pytest.fixture(scope="module")
def analytic_trace() -> tuple[pd.DataFrame, pd.DataFrame]:
    return trace_boris_and_gca(emfields.dipole_cxx(DIPOLE))


@pytest.fixture(scope="module")
def yee_trace() -> tuple[pd.DataFrame, pd.DataFrame]:
    return trace_boris_and_gca(yee_tsc_dipole())


def test_analytic_dipole_mirror_gca_matches_boris(analytic_trace):
    gc_boris, gc_gca = analytic_trace
    t_boris = mirror_time(gc_boris)
    t_gca = mirror_time(gc_gca)
    # measured: relative gap 1e-4
    assert abs(t_gca - t_boris) / t_boris < 1e-3


def test_analytic_dipole_conserves_mu(analytic_trace):
    gc_boris, _ = analytic_trace
    mu = gc_boris.mu.to_numpy()
    # measured: 1.2e-3 max relative deviation
    assert np.abs(mu / mu[0] - 1).max() < 5e-3


def test_yee_tsc_dipole_mirror_gca_matches_boris(yee_trace):
    gc_boris, gc_gca = yee_trace
    t_boris = mirror_time(gc_boris)
    t_gca = mirror_time(gc_gca)
    # measured: relative gap 1e-4
    assert abs(t_gca - t_boris) / t_boris < 1e-3


def test_yee_tsc_dipole_matches_analytic_mirror_time(analytic_trace, yee_trace):
    # discretizing the dipole onto the Yee grid does not move the mirror point
    t_analytic = mirror_time(analytic_trace[0])
    t_yee = mirror_time(yee_trace[0])
    # measured: 1e-4 relative
    assert abs(t_yee - t_analytic) / t_analytic < 1e-3


def test_yee_tsc_dipole_conserves_mu(yee_trace):
    gc_boris, _ = yee_trace
    mu = gc_boris.mu.to_numpy()
    # measured: 1.2e-3 max relative deviation
    assert np.abs(mu / mu[0] - 1).max() < 5e-3
