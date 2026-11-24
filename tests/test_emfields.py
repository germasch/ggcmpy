from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.constants  # type: ignore[import-untyped]
from numpy.typing import ArrayLike

import ggcmpy.constants
import ggcmpy.tracing
from ggcmpy.tracing.common import make_state

R_E = ggcmpy.constants.radius_earth
m_E = ggcmpy.constants.dipole_moment_earth


def make_coords() -> dict[str, np.ndarray]:
    coords = {f"{dir}_nc": np.linspace(-1.0, 1.0, 11) for dir in ["x", "y", "z"]}
    coords |= {
        dir: 0.5 * (coords[f"{dir}_nc"][:-1] + coords[f"{dir}_nc"][1:])
        for dir in ["x", "y", "z"]
    }
    return coords


class emfields_test:
    def B(self, _t, r: ArrayLike) -> np.ndarray:
        r = np.asarray(r)
        return np.array(
            [
                2 * r[0] + 3 * r[1] + 5 * r[2],
                3 * r[0] + 5 * r[1] + 7 * r[2],
                5 * r[0] + 7 * r[1] + 11 * r[2],
            ]
        )

    def E(self, _t, r: ArrayLike) -> np.ndarray:
        r = np.asarray(r)
        return np.array(
            [
                7 * r[0] + 11 * r[1] + 13 * r[2],
                11 * r[0] + 13 * r[1] + 17 * r[2],
                13 * r[0] + 17 * r[1] + 19 * r[2],
            ]
        )


@pytest.mark.parametrize(
    "emfields_uniform",
    [
        ggcmpy.tracing.emfields.uniform_python,
        ggcmpy.tracing.emfields.uniform_cxx,
    ],
)
def test_emfields_uniform(emfields_uniform):
    emfields = emfields_uniform(E_0=[1.0, 2.0, 3.0], B_0=[4.0, 5.0, 6.0])
    pos = [6.0, 7.0, 8.0]
    assert np.allclose(emfields.E(0.0, pos), [1.0, 2.0, 3.0])
    assert np.allclose(emfields.B(0.0, pos), [4.0, 5.0, 6.0])


@pytest.mark.parametrize(
    "emfields_dipole",
    [
        ggcmpy.tracing.emfields.dipole_python,
        ggcmpy.tracing.emfields.dipole_cxx,
    ],
)
def test_emfields_dipole(emfields_dipole):
    emfields = emfields_dipole(m=m_E)
    r = np.array([R_E, 0.0, 0.0])
    r_hat = r / np.linalg.norm(r)
    B_expected = (
        scipy.constants.mu_0
        / (4.0 * np.pi)
        * (3 * r_hat * np.dot(r_hat, m_E) - m_E)
        / (np.linalg.norm(r) ** 3)
    )
    assert np.allclose(emfields.E(0.0, r), [0.0, 0.0, 0.0])
    assert np.allclose(emfields.B(0.0, r), B_expected)


@pytest.mark.parametrize(
    "emfields_dipole",
    [
        ggcmpy.tracing.emfields.dipole_python,
        ggcmpy.tracing.emfields.dipole_cxx,
    ],
)
def test_emfields_dipole_jb_matches_finite_difference(emfields_dipole):
    emfields = emfields_dipole(m=m_E)
    rng = np.random.default_rng(0)
    h = 1e-3 * R_E
    for r in rng.uniform(-4, 4, size=(10, 3)) * R_E:
        jb_fd = np.zeros((3, 3))
        for j in range(3):
            dr = np.zeros(3)
            dr[j] = h
            jb_fd[:, j] = (
                np.asarray(emfields.B(0.0, r + dr))
                - np.asarray(emfields.B(0.0, r - dr))
            ) / (2 * h)
        jb = np.asarray(emfields.JB(0.0, r))
        assert jb.shape == (3, 3)
        np.testing.assert_allclose(
            jb, jb_fd, rtol=1e-5, atol=1e-5 * np.abs(jb_fd).max()
        )


def test_emfields_dipole_jb_cxx_matches_python():
    py = ggcmpy.tracing.emfields.dipole_python(m=m_E)
    cxx = ggcmpy.tracing.emfields.dipole_cxx(m=m_E)
    r = np.array([3.0 * R_E, -2.0 * R_E, 1.5 * R_E])
    # C++ uses mu0 = 4 pi 1e-7, scipy the CODATA value: they differ by 1.3e-10
    jb_py = py.JB(0.0, r)
    np.testing.assert_allclose(
        np.asarray(cxx.JB(0.0, r)), jb_py, rtol=0, atol=1e-9 * np.abs(jb_py).max()
    )


@pytest.mark.parametrize(
    "interpolator",
    [
        ggcmpy.tracing.emfields.interpolator_python,
        ggcmpy.tracing.legacy.FieldInterpolator_f2py,
    ],
)
def test_emfields_interpolator(interpolator):
    emfields = emfields_test()

    coords = make_coords()
    emfields_cc = ggcmpy.tracing.discretize_emfields_cc(coords, emfields)

    emfields_ip = interpolator(emfields_cc)
    point = (0.1, 0.25, 0.3)
    # since the original field is linear, the interpolation should be exact
    assert np.allclose(emfields_ip.B(0.0, point), emfields.B(0.0, point))
    assert np.allclose(emfields_ip.E(0.0, point), emfields.E(0.0, point))


@pytest.mark.parametrize(
    "interpolator",
    [
        ggcmpy.tracing.emfields.yee_cic_python,
        ggcmpy.tracing.emfields.yee_cic_cxx,
        ggcmpy.tracing.emfields.yee_tsc_python,  # since the original field is linear, TSC interpolation should still be exact
        ggcmpy.tracing.emfields.yee_tsc_cxx,  # since the original field is linear, TSC interpolation should still be exact
        ggcmpy.tracing.legacy.FieldInterpolatorYee_f2py,
    ],
)
def test_emfields_yee(interpolator):
    emfields = emfields_test()

    coords = make_coords()
    emfields_yee = ggcmpy.tracing.discretize_emfields_yee(coords, emfields)

    emfields_ip = interpolator(emfields_yee)
    point = np.array([0.1, 0.25, 0.3])
    # since the original field is linear, the interpolation should be exact
    assert np.allclose(emfields_ip.B(0.0, point), emfields.B(0.0, point), atol=1e-7)
    assert np.allclose(emfields_ip.E(0.0, point), emfields.E(0.0, point), atol=1e-7)

    emfields_ip = interpolator(emfields_yee)
    point = np.array([0.1, 0.25, 0.3])
    # since the original field is linear, the interpolation should be exact
    assert np.allclose(emfields_ip.B(0.0, point), emfields.B(0.0, point), atol=1e-7)
    assert np.allclose(emfields_ip.E(0.0, point), emfields.E(0.0, point), atol=1e-7)


@pytest.mark.parametrize("t", [-1.0, 0.0, 1.0e3])
def test_constant_fields_ignore_time(t):
    """fields that do not depend on time give the same values at every t"""
    point = [2.0 * R_E, -1.0 * R_E, 0.5 * R_E]
    uniform = ggcmpy.tracing.emfields.uniform_cxx(
        E_0=[1.0, 2.0, 3.0], B_0=[4.0, 5.0, 6.0]
    )
    dipole = ggcmpy.tracing.emfields.dipole_cxx(m=m_E)
    dipole_py = ggcmpy.tracing.emfields.dipole_python(m=m_E)
    for field in (uniform, dipole, dipole_py):
        np.testing.assert_array_equal(
            np.asarray(field.B(t, point)), np.asarray(field.B(0.0, point))
        )
        np.testing.assert_array_equal(
            np.asarray(field.E(t, point)), np.asarray(field.E(0.0, point))
        )


def test_yee_cic_has_no_jacobian():
    """a field without a Jacobian gives NaN for JB, not an error"""
    ds = ggcmpy.tracing.discretize_emfields_yee(make_coords(), emfields_test())
    ip = ggcmpy.tracing.emfields.yee_cic_cxx(ds)
    assert np.isnan(np.asarray(ip.JB(0.0, np.array([0.1, 0.25, 0.3])))).all()


LINEAR_IN_TIME = [
    ggcmpy.tracing.emfields.linear_in_time_cxx,
    ggcmpy.tracing.emfields.linear_in_time_python,
]


@pytest.mark.parametrize("linear_in_time", LINEAR_IN_TIME)
def test_linear_in_time_interpolates_and_extrapolates(linear_in_time):
    f1 = ggcmpy.tracing.emfields.uniform_cxx(B_0=[1.0, 2.0, 3.0])
    f2 = ggcmpy.tracing.emfields.uniform_cxx(B_0=[3.0, 2.0, 1.0])
    lin = linear_in_time(f1, f2, 0.0, 2.0)
    r = [0.0, 0.0, 0.0]
    np.testing.assert_allclose(lin.B(0.0, r), [1.0, 2.0, 3.0])
    np.testing.assert_allclose(lin.B(1.0, r), [2.0, 2.0, 2.0])
    np.testing.assert_allclose(lin.B(2.0, r), [3.0, 2.0, 1.0])
    # a = 1.5 outside the interval: linear extrapolation, not clamping
    np.testing.assert_allclose(lin.B(3.0, r), [4.0, 2.0, 0.0])


@pytest.mark.parametrize("linear_in_time", LINEAR_IN_TIME)
def test_linear_in_time_jb_blends(linear_in_time):
    # the second dipole is twice the first, so JB(t) = (1 + a) JB_1
    f1 = ggcmpy.tracing.emfields.dipole_cxx(m=m_E)
    f2 = ggcmpy.tracing.emfields.dipole_cxx(m=2.0 * np.asarray(m_E, dtype=float))
    lin = linear_in_time(f1, f2, 0.0, 1.0)
    r = np.array([3.0 * R_E, -2.0 * R_E, 1.5 * R_E])
    jb1 = np.asarray(f1.JB(0.0, r))
    np.testing.assert_allclose(np.asarray(lin.JB(0.5, r)), 1.5 * jb1, rtol=1e-12)


@pytest.mark.parametrize("linear_in_time", LINEAR_IN_TIME)
def test_linear_in_time_rejects_equal_times(linear_in_time):
    f = ggcmpy.tracing.emfields.uniform_cxx(B_0=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="differ"):
        linear_in_time(f, f, 1.0, 1.0)


@pytest.mark.parametrize(
    "pusher",
    [ggcmpy.tracing.integrator.boris_cxx, ggcmpy.tracing.integrator.boris_python],
)
def test_boris_in_a_linearly_ramped_field(pusher):
    """du/dt = (q/m) E(t) / c with E(t) = E0 t / T, from rest: u(T) = (q/m) E0 T / (2c)"""
    E0, T = 1.0e-3, 1.0
    q, m = -ggcmpy.constants.e, ggcmpy.constants.m_e
    # B is negligible, so the field is effectively a pure E-field ramp
    f1 = ggcmpy.tracing.emfields.uniform_cxx(B_0=[0.0, 0.0, 1.0e-30])
    f2 = ggcmpy.tracing.emfields.uniform_cxx(
        E_0=[E0, 0.0, 0.0], B_0=[0.0, 0.0, 1.0e-30]
    )
    fields = ggcmpy.tracing.emfields.linear_in_time_cxx(f1, f2, 0.0, T)
    boris = pusher(fields, q=q, m=m)
    prts0 = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, make_state()]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )
    prts, _ = boris.integrate(prts0, t_final=T, dt_max=1.0e-3)
    expected = (q / m) * E0 * T / (2.0 * ggcmpy.constants.c)
    assert prts.u0.iloc[0] == pytest.approx(expected, rel=1e-6)


def test_gc_drift_in_a_linearly_ramped_electric_field():
    """E x B drift with E(t) = E0 t / T: y_gc(T) = -E0 T / (2 B0), from the origin"""
    E0, T, B0 = 1.0e-3, 1.0, 1.0e-7
    f1 = ggcmpy.tracing.emfields.uniform_cxx(B_0=[0.0, 0.0, B0])
    f2 = ggcmpy.tracing.emfields.uniform_cxx(E_0=[E0, 0.0, 0.0], B_0=[0.0, 0.0, B0])
    fields = ggcmpy.tracing.emfields.linear_in_time_cxx(f1, f2, 0.0, T)
    gc = ggcmpy.tracing.integrator.gc_integrator(
        fields,
        q=-ggcmpy.constants.e,
        m=ggcmpy.constants.m_e,
        scale_B=1.0,
        scale_E=1.0,
        scale_r=1.0,
    )
    gcs = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, make_state(gca=True)]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )
    final, _ = gc.integrate(gcs, T)
    # the drift is E x B / B^2 with the instantaneous E, so it is exact here;
    # the polarization drift, which the GCA omits, is small for slow changes
    assert final.y.iloc[0] == pytest.approx(-E0 * T / (2.0 * B0), rel=1e-3)
