from __future__ import annotations

import numpy as np
import pytest
import scipy.constants  # type: ignore[import-untyped]
from numpy.typing import ArrayLike

import ggcmpy.constants
import ggcmpy.tracing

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
