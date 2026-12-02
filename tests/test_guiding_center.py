from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ggcmpy import constants
from ggcmpy.tracing import emfields, guiding_center, integrator
from ggcmpy.tracing.common import make_state


def test_guiding_center_uniform_gyration():
    """guiding center stays fixed while a particle gyrates in a uniform B field"""
    q = constants.e  # [C]
    m = constants.m_e  # [kg]
    B_0 = 1e-8  # [T]
    v_0 = 0.5 * constants.c
    steps = 100

    fields = emfields.uniform_cxx(B_0=np.array([0.0, 0.0, B_0]))
    u0 = np.array([0.0, v_0, 0.0]) / constants.c
    gamma = np.sqrt(1.0 + np.linalg.norm(u0) ** 2)
    om_ce = q * B_0 / (gamma * m)
    r_ce = np.linalg.norm(u0) * constants.c / abs(om_ce)

    prts_df = pd.DataFrame(
        [
            {
                "id": 0.0,
                "time": 0.0,
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "u0": u0[0],
                "u1": u0[1],
                "u2": u0[2],
                "state": make_state(),
            }
        ]
    )
    t_final = 2 * np.pi / abs(om_ce)
    boris = integrator.boris_cxx(fields, q, m)
    _, df = boris.integrate(
        prts_df, t_final=t_final, dt_max_gyro=1.0 / steps, snapshot_interval_steps=1
    )

    df_gc = guiding_center.to_guiding_center(df, q, m, fields)

    assert len(df_gc) == len(df)
    # the guiding center should not move while the particle gyrates
    assert np.std(df_gc.x) < 1e-2 * r_ce
    assert np.std(df_gc.y) < 1e-2 * r_ce
    assert np.allclose(df_gc.z, 0.0)
    # parallel velocity is zero, and the magnetic moment is conserved
    assert np.allclose(df_gc.u0, 0.0, atol=1e-2 * np.linalg.norm(u0))
    assert np.std(df_gc.u1) < 1e-2 * np.mean(df_gc.u1)


def test_mu_is_in_units_of_mc2_over_scale_B():
    """mu = 0.5 u_perp^2 scale_B / B_SI = 0.5 u_perp^2 / B in units of scale_B"""
    scale_B = 1e-9
    fields = emfields.uniform_cxx(B_0=np.array([0.0, 0.0, 50.0]))  # 50 nT
    prts = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.3, make_state()]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )
    gc = guiding_center.to_guiding_center(
        prts, -constants.e, constants.m_e, fields, scale_B=scale_B
    )
    assert gc.u0.iloc[0] == pytest.approx(0.3)
    assert gc.u1.iloc[0] == pytest.approx(0.5 * 0.1**2 / 50.0)


def test_gc_integrator_keeps_mu_in_its_units():
    """the SI conversion of mu inside the integrator is undone in the output"""
    scale_B = 1e-9
    fields = emfields.uniform_cxx(B_0=np.array([0.0, 0.0, 50.0]))
    gc = integrator.gc_integrator(
        fields, -constants.e, constants.m_e, scale_B=scale_B, scale_r=1.0
    )
    mu = 1.0e-4
    seed = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, 0.2, mu, 0.0, make_state(gca=True)]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )
    final, _ = gc.integrate(seed, 1.0e-3)
    assert final.u1.iloc[0] == pytest.approx(mu, rel=1e-12)
    assert final.u0.iloc[0] == pytest.approx(0.2, rel=1e-9)


R_E = constants.radius_earth


def _dipole_particles(n: int = 20, seed: int = 0, speed: float = 0.8) -> pd.DataFrame:
    """particles at 4-8 R_E in an Earth dipole, |u| = speed, SI units"""
    rng = np.random.default_rng(seed)
    r = rng.uniform(4.0, 8.0, n) * R_E
    th = rng.uniform(0.5, np.pi - 0.5, n)
    ph = rng.uniform(0.0, 2.0 * np.pi, n)
    x = np.column_stack(
        (r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph), r * np.cos(th))
    )
    u = rng.normal(size=(n, 3))
    u *= speed / np.linalg.norm(u, axis=1)[:, None]
    df = pd.DataFrame(np.column_stack((np.arange(n), np.zeros(n), x, u)))
    df.columns = ["id", "time", "x", "y", "z", "u0", "u1", "u2"]
    df["state"] = make_state()
    return df


def test_from_guiding_center_inverts_to_guiding_center():
    """particle -> guiding center -> particle recovers x and u, though B differs
    between the particle and the guiding center"""
    fields = emfields.dipole_python(np.array([0.0, 0.0, -8.0e22]))
    q, m = -constants.e, constants.m_e
    prts = _dipole_particles()
    gc = guiding_center.to_guiding_center(prts, q, m, fields)
    assert (gc.state & 1 == 1).all()
    back = guiding_center.from_guiding_center(gc, q, m, fields)

    cols = ["x", "y", "z", "u0", "u1", "u2"]
    assert (back.state == prts.state).all()
    assert (back[["id", "time"]] == prts[["id", "time"]]).all().all()
    # the gyroradius is ~ 1e4 m here, positions are ~ 1e7 m
    np.testing.assert_allclose(back[cols[:3]], prts[cols[:3]], rtol=0, atol=1e-6)
    np.testing.assert_allclose(back[cols[3:]], prts[cols[3:]], rtol=0, atol=1e-12)


def test_to_guiding_center_inverts_from_guiding_center():
    """guiding center -> particle -> guiding center recovers the row, phase included"""
    fields = emfields.dipole_python(np.array([0.0, 0.0, -8.0e22]))
    q, m = constants.e, constants.m_p
    # protons need a lower speed than electrons for the same gyroradius
    gc = guiding_center.to_guiding_center(
        _dipole_particles(seed=1, speed=0.005), q, m, fields
    )
    gc_back = guiding_center.to_guiding_center(
        guiding_center.from_guiding_center(gc, q, m, fields), q, m, fields
    )
    np.testing.assert_allclose(gc_back[["x", "y", "z"]], gc[["x", "y", "z"]], atol=1e-6)
    np.testing.assert_allclose(gc_back.u0, gc.u0, atol=1e-12)
    np.testing.assert_allclose(gc_back.u1, gc.u1, rtol=1e-10)
    dphi = np.angle(np.exp(1j * (gc_back.u2 - gc.u2)))
    np.testing.assert_allclose(dphi, 0.0, atol=1e-10)


@pytest.mark.parametrize("q", [constants.e, -constants.e])
def test_gyrophase_advances_with_the_gyrofrequency(q):
    """phi' = -q B / (gamma m): electrons gyrate the other way round than ions"""
    m = constants.m_e
    B_0 = 1e-8
    fields = emfields.uniform_cxx(B_0=np.array([0.0, 0.0, B_0]))
    u0 = np.array([0.1, 0.0, 0.05])
    gamma = np.sqrt(1.0 + u0 @ u0)
    om = -q * B_0 / (gamma * m)
    prts = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, *u0, make_state()]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )
    boris = integrator.boris_cxx(fields, q, m)
    _, df = boris.integrate(
        prts,
        t_final=2.5 * 2 * np.pi / abs(om),
        dt_max_gyro=0.01,
        snapshot_interval_steps=1,
    )
    gc = guiding_center.to_guiding_center(df, q, m, fields)
    phi = np.unwrap(gc.u2.to_numpy())
    slope = np.polyfit(gc.time, phi, 1)[0]
    assert slope == pytest.approx(om, rel=1e-3)


def test_from_guiding_center_needs_a_gyrophase_and_gca_rows():
    fields = emfields.uniform_cxx(B_0=np.array([0.0, 0.0, 1e-8]))
    columns = ["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"]
    no_phase = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, 0.1, 1e-3, np.nan, make_state(gca=True)]],
        columns=columns,
    )
    with pytest.raises(ValueError, match="gyrophase"):
        guiding_center.from_guiding_center(
            no_phase, -constants.e, constants.m_e, fields
        )
    particle = no_phase.assign(u2=0.0, state=make_state())
    with pytest.raises(ValueError, match="from_guiding_center"):
        guiding_center.from_guiding_center(
            particle, -constants.e, constants.m_e, fields
        )


def test_gyrophase_is_not_defined_for_b_along_x():
    fields = emfields.uniform_cxx(B_0=np.array([1e-8, 0.0, 0.0]))
    prts = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, make_state()]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )
    with pytest.raises(ValueError, match="parallel to the x axis"):
        guiding_center.to_guiding_center(prts, -constants.e, constants.m_e, fields)


class _DipoleWithE:
    """a dipole B with a uniform E, in SI"""

    def __init__(self, E_0: list[float]) -> None:
        self._dipole = emfields.dipole_python(np.array([0.0, 0.0, -8.0e22]))
        self._E_0 = np.asarray(E_0)

    def B(self, t: float, r: np.ndarray) -> np.ndarray:
        return np.asarray(self._dipole.B(t, r))

    def E(self, _t: float, _r: np.ndarray) -> np.ndarray:
        return self._E_0


@pytest.mark.parametrize("q", [constants.e, -constants.e])
def test_from_guiding_center_inverts_to_guiding_center_with_E(q):
    """the round trip also holds with an E x B drift, which makes gamma implicit"""
    fields = _DipoleWithE([2e-2, -1e-2, 5e-3])  # V/m, beta_E ~ 1e-3 .. 1e-2
    m = constants.m_e if q < 0 else constants.m_p
    speed = 0.8 if q < 0 else 0.005
    prts = _dipole_particles(seed=2, speed=speed)
    gc = guiding_center.to_guiding_center(prts, q, m, fields)
    back = guiding_center.from_guiding_center(gc, q, m, fields)
    np.testing.assert_allclose(back[["x", "y", "z"]], prts[["x", "y", "z"]], atol=1e-6)
    np.testing.assert_allclose(
        back[["u0", "u1", "u2"]], prts[["u0", "u1", "u2"]], atol=1e-12
    )
    gc_back = guiding_center.to_guiding_center(back, q, m, fields)
    np.testing.assert_allclose(gc_back[["x", "y", "z"]], gc[["x", "y", "z"]], atol=1e-6)
    np.testing.assert_allclose(gc_back.u1, gc.u1, rtol=1e-10)


def test_mu_and_drift_of_a_particle_in_crossed_fields():
    """mu does not oscillate with the gyrophase once the E x B drift is taken out of
    u_perp, and the guiding center moves with the E x B velocity"""
    q, m = constants.e, constants.m_p
    B_0 = 1e-8
    E_0 = 0.01 * constants.c * B_0  # beta_E = 0.01, along -y for E along x
    fields = emfields.uniform_cxx(
        B_0=np.array([0.0, 0.0, B_0]), E_0=np.array([E_0, 0.0, 0.0])
    )
    u0 = np.array([0.0, 0.05, 0.0])  # u_gyro / beta_E = 5
    om = q * B_0 / m
    n_gyro = 10
    prts = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, *u0, make_state()]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )
    _, df = integrator.boris_cxx(fields, q, m).integrate(
        prts,
        t_final=n_gyro * 2 * np.pi / om,
        dt_max_gyro=0.01,
        snapshot_interval_steps=1,
    )
    gc = guiding_center.to_guiding_center(df, q, m, fields)

    u_perp = np.linalg.norm(df[["u0", "u1"]].to_numpy(), axis=1)
    mu_naive = 0.5 * u_perp**2 / B_0
    assert np.std(mu_naive) / np.mean(mu_naive) > 0.1
    assert np.std(gc.u1) / np.mean(gc.u1) < 5e-3

    v_E = E_0 / B_0  # m/s, along -y
    assert np.polyfit(gc.time, gc.y, 1)[0] == pytest.approx(-v_E, rel=2e-2)
    assert np.std(gc.x) < 0.05 * np.linalg.norm(u0) * constants.c / om


def _assert_rows_close(a: pd.DataFrame, b: pd.DataFrame) -> None:
    # the C++ dipole's mu0 differs from scipy's by ~1e-10, so positions (offsets
    # ~ 1e4 m) differ by ~ 1e-6 m
    np.testing.assert_allclose(
        a[["x", "y", "z"]], b[["x", "y", "z"]], rtol=0, atol=1e-4
    )
    np.testing.assert_allclose(a.u0, b.u0, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(a.u1, b.u1, rtol=1e-9, atol=1e-12)
    # u2 is a gyrophase for guiding-center rows (compare modulo 2 pi), else a momentum
    if (a.state.to_numpy() & 1).all():
        dphi = np.angle(np.exp(1j * (a.u2 - b.u2)))
        np.testing.assert_allclose(dphi, 0.0, atol=1e-9)
    else:
        np.testing.assert_allclose(a.u2, b.u2, rtol=1e-9, atol=1e-12)
    assert (a.state == b.state).all()


@pytest.mark.parametrize("q", [constants.e, -constants.e])
def test_cxx_conversions_match_python_in_a_dipole(q):
    m = constants.m_e if q < 0 else constants.m_p
    speed = 0.8 if q < 0 else 0.005
    moment = np.array([0.0, 0.0, -8.0e22])
    prts = _dipole_particles(seed=4, speed=speed)
    py, cxx = emfields.dipole_python(moment), emfields.dipole_cxx(moment)

    gc_py = guiding_center.to_guiding_center(prts, q, m, py)
    gc_cxx = guiding_center.to_guiding_center(prts, q, m, cxx)
    _assert_rows_close(gc_cxx, gc_py)
    back_py = guiding_center.from_guiding_center(gc_py, q, m, py)
    back_cxx = guiding_center.from_guiding_center(gc_cxx, q, m, cxx)
    _assert_rows_close(back_cxx, back_py)
    _assert_rows_close(back_cxx, prts)


def test_cxx_conversions_match_python_with_E_and_scales():
    """uniform fields with an E x B drift, in grid units (nT, mV/m, R_E)"""
    scales = {"scale_B": 1e-9, "scale_E": 1e-3, "scale_r": constants.radius_earth}
    B_0, E_0 = np.array([10.0, -20.0, 60.0]), np.array([3.0, 5.0, -1.0])
    py = emfields.uniform_python(B_0=B_0, E_0=E_0)
    cxx = emfields.uniform_cxx(B_0=B_0, E_0=E_0)
    q, m = -constants.e, constants.m_e
    rng = np.random.default_rng(5)
    u = 0.3 * rng.normal(size=(10, 3))
    prts = pd.DataFrame(
        np.column_stack((np.arange(10), np.zeros(10), rng.normal(size=(10, 3)), u)),
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2"],
    )
    prts["state"] = make_state()
    gc_py = guiding_center.to_guiding_center(prts, q, m, py, **scales)
    gc_cxx = guiding_center.to_guiding_center(prts, q, m, cxx, **scales)
    _assert_rows_close(gc_cxx, gc_py)
    back = guiding_center.from_guiding_center(gc_cxx, q, m, cxx, **scales)
    # x is in R_E here and the offset is ~ 1e-5 R_E, so compare to 1e-12 R_E
    np.testing.assert_allclose(back[["x", "y", "z"]], prts[["x", "y", "z"]], atol=1e-12)
    np.testing.assert_allclose(back[["u0", "u1", "u2"]], u, atol=1e-12)


@pytest.mark.parametrize(
    "fields",
    [
        emfields.uniform_python(B_0=np.array([0.0, 0.0, 1e-8])),
        emfields.uniform_cxx(B_0=np.array([0.0, 0.0, 1e-8])),
    ],
)
def test_conversions_of_no_rows(fields):
    """an empty frame converts to an empty frame, both ways"""
    columns = ["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"]
    empty = pd.DataFrame(columns=columns, dtype=float).astype({"state": int})
    q, m = -constants.e, constants.m_e
    gc = guiding_center.to_guiding_center(empty, q, m, fields)
    assert len(gc) == 0
    assert list(gc.columns) == columns
    prts = guiding_center.from_guiding_center(gc, q, m, fields)
    assert len(prts) == 0
    assert list(prts.columns) == columns
