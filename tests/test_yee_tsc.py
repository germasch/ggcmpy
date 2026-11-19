from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import ArrayLike

import ggcmpy.tracing

# Linear test field: B_i = sum_j A[i, j] x_j, so the exact Jacobian is A.
A_LINEAR = np.array(
    [
        [2.0, 3.0, 5.0],
        [3.0, 5.0, 7.0],
        [5.0, 7.0, 11.0],
    ]
)


class emfields_linear:
    def B(self, _t, r: ArrayLike) -> np.ndarray:
        return np.asarray(A_LINEAR @ np.asarray(r), dtype=float)

    def E(self, _t, r: ArrayLike) -> np.ndarray:
        r = np.asarray(r)
        return np.array(
            [
                7 * r[0] + 11 * r[1] + 13 * r[2],
                11 * r[0] + 13 * r[1] + 17 * r[2],
                13 * r[0] + 17 * r[1] + 19 * r[2],
            ]
        )


class emfields_nonlinear:
    def B(self, _t, r: ArrayLike) -> np.ndarray:
        x, y, z = np.asarray(r)
        return np.array(
            [
                np.sin(x) + y * z,
                np.cos(y) * x + z**2,
                np.exp(0.5 * z) + x * y,
            ]
        )

    def E(self, _t, r: ArrayLike) -> np.ndarray:
        x, y, z = np.asarray(r)
        return np.array(
            [
                x * y + np.cos(z),
                np.sin(x + y) - z,
                x * z + y**2,
            ]
        )


def make_coords(uniform: bool = True) -> dict[str, np.ndarray]:
    """Node coordinates (``*_nc``) and cell centers, on a uniform or non-uniform grid."""
    if uniform:
        nodes = {dir: np.linspace(-1.0, 1.0, 11) for dir in ["x", "y", "z"]}
    else:
        # uneven spacing, as in a stretched grid
        nodes = {
            dir: np.concatenate(
                [np.linspace(-1.0, -0.2, 6)[:-1], np.linspace(-0.2, 1.0, 6)]
            )
            for dir in ["x", "y", "z"]
        }
    coords = {f"{dir}_nc": nodes[dir] for dir in ["x", "y", "z"]}
    coords |= {
        dir: 0.5 * (coords[f"{dir}_nc"][:-1] + coords[f"{dir}_nc"][1:])
        for dir in ["x", "y", "z"]
    }
    return coords


def random_points(n: int = 20, seed: int = 0, extent: float = 0.9) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(-extent, extent, size=(n, 3))


def test_yee_tsc_python_linear_field_exact():
    # Only on uniform grids: the weights use the fractional position within a cell
    # (as in the C++ version), which does not reproduce linear fields on a
    # stretched grid. Non-uniform grids are checked against C++ instead.
    coords = make_coords(uniform=True)
    emfields = emfields_linear()
    ip = ggcmpy.tracing.emfields.yee_tsc_python(
        ggcmpy.tracing.discretize_emfields_yee(coords, emfields)
    )
    # stay inside the grid: the stencil is NaN outside it (as in the C++ version)
    for point in random_points(5, extent=0.5):
        np.testing.assert_allclose(ip.B(0.0, point), emfields.B(0.0, point), atol=1e-7)
        np.testing.assert_allclose(ip.E(0.0, point), emfields.E(0.0, point), atol=1e-7)
        # TSC reproduces linear fields exactly, so the gradient must be exact too
        np.testing.assert_allclose(ip.JB(0.0, point), A_LINEAR, atol=1e-7)


@pytest.mark.parametrize("uniform", [True, False])
@pytest.mark.parametrize("point", random_points(5, seed=1))
def test_yee_tsc_python_jacobian_matches_finite_difference(uniform, point):
    coords = make_coords(uniform)
    ip = ggcmpy.tracing.emfields.yee_tsc_python(
        ggcmpy.tracing.discretize_emfields_yee(coords, emfields_nonlinear())
    )
    h = 1e-6
    jb_fd = np.zeros((3, 3))
    for j in range(3):
        dr = np.zeros(3)
        dr[j] = h
        jb_fd[:, j] = (ip.B(0.0, point + dr) - ip.B(0.0, point - dr)) / (2 * h)

    np.testing.assert_allclose(ip.JB(0.0, point), jb_fd, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("uniform", [True, False])
def test_yee_tsc_python_matches_cxx_for_nonlinear_field(uniform):
    coords = make_coords(uniform)
    emfields_yee = ggcmpy.tracing.discretize_emfields_yee(coords, emfields_nonlinear())

    ip_py = ggcmpy.tracing.emfields.yee_tsc_python(emfields_yee)
    ip_cxx = ggcmpy.tracing.emfields.yee_tsc_cxx(emfields_yee)
    # Away from the edges: near the boundary the C++ version returns NaN where the
    # stencil leaves the grid, and the Python version does the same.
    for point in random_points(20, seed=2, extent=0.5):
        np.testing.assert_allclose(
            ip_py.B(0.0, point), ip_cxx.B(0.0, point), rtol=1e-10, atol=1e-12
        )
        np.testing.assert_allclose(
            ip_py.E(0.0, point), ip_cxx.E(0.0, point), rtol=1e-10, atol=1e-12
        )


@pytest.mark.parametrize("uniform", [True, False])
def test_yee_tsc_cxx_jb_matches_python(uniform):
    coords = make_coords(uniform)
    emfields_yee = ggcmpy.tracing.discretize_emfields_yee(coords, emfields_nonlinear())

    ip_py = ggcmpy.tracing.emfields.yee_tsc_python(emfields_yee)
    ip_cxx = ggcmpy.tracing.emfields.yee_tsc_cxx(emfields_yee)
    for point in random_points(20, seed=3, extent=0.5):
        jb_cxx = np.asarray(ip_cxx.JB(0.0, point))
        assert jb_cxx.shape == (3, 3)
        np.testing.assert_allclose(jb_cxx, ip_py.JB(0.0, point), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("uniform", [True, False])
def test_yee_tsc_cxx_jb_matches_finite_difference(uniform):
    coords = make_coords(uniform)
    ip_cxx = ggcmpy.tracing.emfields.yee_tsc_cxx(
        ggcmpy.tracing.discretize_emfields_yee(coords, emfields_nonlinear())
    )
    h = 1e-6
    for point in random_points(5, seed=4, extent=0.5):
        jb_fd = np.zeros((3, 3))
        for j in range(3):
            dr = np.zeros(3)
            dr[j] = h
            B_plus = np.asarray(ip_cxx.B(0.0, point + dr))
            B_minus = np.asarray(ip_cxx.B(0.0, point - dr))
            jb_fd[:, j] = (B_plus - B_minus) / (2 * h)
        np.testing.assert_allclose(ip_cxx.JB(0.0, point), jb_fd, rtol=1e-4, atol=1e-6)


def test_yee_tsc_cxx_returns_numpy_arrays():
    # to_guiding_center multiplies B by a scale, which fails for a plain list
    ip_cxx = ggcmpy.tracing.emfields.yee_tsc_cxx(
        ggcmpy.tracing.discretize_emfields_yee(make_coords(), emfields_nonlinear())
    )
    point = random_points(1, extent=0.5)[0]
    assert isinstance(ip_cxx.B(0.0, point), np.ndarray)
    assert isinstance(ip_cxx.E(0.0, point), np.ndarray)
    assert isinstance(ip_cxx.JB(0.0, point), np.ndarray)


def test_yee_tsc_cxx_jb_exact_for_linear_field():
    # TSC reproduces linear fields exactly, so the C++ gradient must give A_LINEAR
    ip_cxx = ggcmpy.tracing.emfields.yee_tsc_cxx(
        ggcmpy.tracing.discretize_emfields_yee(make_coords(), emfields_linear())
    )
    for point in random_points(5, extent=0.5):
        np.testing.assert_allclose(ip_cxx.JB(0.0, point), A_LINEAR, atol=1e-7)


def test_yee_tsc_cxx_jb_nan_outside_grid():
    # Outside the grid, both versions return NaN, as for B and E
    coords = make_coords()
    emfields_yee = ggcmpy.tracing.discretize_emfields_yee(coords, emfields_nonlinear())
    ip_py = ggcmpy.tracing.emfields.yee_tsc_python(emfields_yee)
    ip_cxx = ggcmpy.tracing.emfields.yee_tsc_cxx(emfields_yee)
    point = np.array([1.5, 0.0, 0.0])
    assert np.isnan(np.asarray(ip_cxx.JB(0.0, point))).all()
    assert np.isnan(ip_py.JB(0.0, point)).all()


@pytest.mark.parametrize("uniform", [True, False])
def test_yee_tsc_python_continuous_across_nodes(uniform):
    coords = make_coords(uniform)
    ip = ggcmpy.tracing.emfields.yee_tsc_python(
        ggcmpy.tracing.discretize_emfields_yee(coords, emfields_nonlinear())
    )
    eps = 1e-9
    # interior nodes only, so that every stencil stays inside the grid
    crossings = np.concatenate([coords["x"][2:-2], coords["x_nc"][2:-2]])
    for node in crossings:
        point = np.array([node, 0.1, 0.2])
        dr = np.array([eps, 0.0, 0.0])
        jump = ip.B(0.0, point + dr) - ip.B(0.0, point - dr)
        assert np.abs(jump).max() < 1e-6


def test_yee_tsc_cxx_repr():
    ds = ggcmpy.tracing.discretize_emfields_yee(make_coords(), emfields_linear())
    assert repr(ggcmpy.tracing.emfields.yee_tsc_cxx(ds)) == "emfields_yee_tsc()"
