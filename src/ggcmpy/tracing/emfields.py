from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import scipy.constants  # type: ignore[import-untyped]
import xarray as xr
from numpy.typing import ArrayLike

from ggcmpy import _openggcm  # type: ignore[attr-defined]

# pylint: disable=C0103


class emfields(Protocol):
    """
    A protocol representing an electromagnetic field.

    Methods:
        B(r: np.ndarray) -> np.ndarray:
            Returns the magnetic field vector at position r.
        E(r: np.ndarray) -> np.ndarray:
            Returns the electric field vector at position r.
    """

    def B(self, t: float, r: np.ndarray) -> np.ndarray: ...

    def E(self, t: float, r: np.ndarray) -> np.ndarray: ...


class uniform_python:
    """
    A class representing a uniform electromagnetic field.

    Methods:
        B(x: np.ndarray) -> np.ndarray:
            Returns the uniform magnetic field vector, independent of position x.
        E(x: np.ndarray) -> np.ndarray:
            Returns the uniform electric field vector, independent of position x.
    """

    def __init__(
        self,
        B_0: ArrayLike | None = None,
        E_0: ArrayLike | None = None,
    ) -> None:
        self.B_0 = np.asarray(B_0) if B_0 is not None else np.array([0.0, 0.0, 0.0])
        self.E_0 = np.asarray(E_0) if E_0 is not None else np.array([0.0, 0.0, 0.0])

    def B(self, _t: float, _r: ArrayLike) -> np.ndarray:
        return self.B_0

    def E(self, _t: float, _r: ArrayLike) -> np.ndarray:
        return self.E_0


class uniform_cxx(_openggcm.emfields_uniform):  # type: ignore[misc]
    """
    A class representing a uniform electromagnetic field using C++ implementation.

    Methods:
        B(x: np.ndarray) -> np.ndarray:
            Returns the uniform magnetic field vector, independent of position x.
        E(x: np.ndarray) -> np.ndarray:
            Returns the uniform electric field vector, independent of position x.
    """

    def B(self, t: float, r: ArrayLike) -> np.ndarray:
        return np.asarray(super().B(t, r))

    def E(self, t: float, r: ArrayLike) -> np.ndarray:
        return np.asarray(super().E(t, r))


class dipole_python:
    """
    Represents a magnetic dipole field.

    Methods:
        B(r):
            Calculate the magnetic field vector at position r due to the dipole.

        E(r):
            Return the electric field vector at position r (always zero for static dipole).
    """

    def __init__(self, m: ArrayLike):
        self.m = m

    def B(self, _t: float, r: ArrayLike):
        r = np.asarray(r)
        rhat = r / np.linalg.norm(r)
        return (
            scipy.constants.mu_0
            / (4 * np.pi)
            * (3 * np.dot(self.m, rhat) * rhat - self.m)
            / np.linalg.norm(r) ** 3
        )

    def E(self, _t: float, _r: ArrayLike):
        return np.array([0.0, 0.0, 0.0])

    def JB(self, _t: float, r: ArrayLike) -> np.ndarray:
        """Analytic Jacobian of B, with JB[i, j] = dB_i / dx_j."""
        r = np.asarray(r, dtype=float)
        m = np.asarray(self.m, dtype=float)
        rn = np.linalg.norm(r)
        mr = np.dot(m, r)
        k = scipy.constants.mu_0 / (4 * np.pi)
        return np.asarray(
            k
            * (
                3 * np.outer(r, m) / rn**5
                + 3 * np.outer(m, r) / rn**5
                + 3 * mr / rn**5 * np.eye(3)
                - 15 * mr / rn**7 * np.outer(r, r)
            )
        )


class dipole_cxx(_openggcm.emfields_dipole):  # type: ignore[misc]
    """
    A class representing a magnetic dipole field using C++ implementation.
    """

    def B(self, t: float, r: ArrayLike) -> np.ndarray:
        return np.asarray(super().B(t, r))

    def E(self, t: float, r: ArrayLike) -> np.ndarray:
        return np.asarray(super().E(t, r))


class harris_sheet_python:
    """
    A Harris-like current sheet, B = (B0 tanh(z / L), 0, Bn), E = 0, with the Jacobian.
    At the center of the sheet the field line has the radius of curvature
    R_c = L Bn / B0.
    """

    def __init__(self, B0: float, Bn: float, L: float) -> None:
        self.B0, self.Bn, self.L = B0, Bn, L

    def B(self, _t: float, r: ArrayLike) -> np.ndarray:
        return np.array([self.B0 * np.tanh(np.asarray(r)[2] / self.L), 0.0, self.Bn])

    def E(self, _t: float, _r: ArrayLike) -> np.ndarray:
        return np.zeros(3)

    def JB(self, _t: float, r: ArrayLike) -> np.ndarray:
        JB = np.zeros((3, 3))
        JB[0, 2] = self.B0 / self.L / np.cosh(np.asarray(r)[2] / self.L) ** 2
        return JB


class harris_sheet_cxx(_openggcm.emfields_harris_sheet):  # type: ignore[misc]
    """The Harris-like current sheet of harris_sheet_python, in C++."""

    def B(self, t: float, r: ArrayLike) -> np.ndarray:
        return np.asarray(super().B(t, r))

    def E(self, t: float, r: ArrayLike) -> np.ndarray:
        return np.asarray(super().E(t, r))


class interpolator_python:
    """
    A class for interpolating electromagnetic field components from a xarray.Dataset.
    """

    def __init__(self, ds: xr.Dataset) -> None:
        assert {"bx", "by", "bz", "ex", "ey", "ez"} <= ds.data_vars.keys()
        self._ds = ds

    def B(self, _t: float, point: np.ndarray) -> np.ndarray:
        return np.array(
            [self._interpolate(self._ds[fld], point) for fld in ["bx", "by", "bz"]]
        )

    def E(self, _t: float, point: np.ndarray) -> np.ndarray:
        return np.array(
            [self._interpolate(self._ds[fld], point) for fld in ["ex", "ey", "ez"]]
        )

    def _interpolate(self, da: xr.DataArray, point: np.ndarray) -> float:
        val = da.interp(dict(zip(da.dims, point, strict=True))).to_numpy()
        return float(val)


class yee_cic_python:
    """
    A class for interpolating electromagnetic field components from a xarray.Dataset on a Yee grid.
    """

    def __init__(self, ds: xr.Dataset) -> None:
        assert {"bx1", "by1", "bz1", "eflx", "efly", "eflz"} <= ds.data_vars.keys()
        self._ds = ds

    def B(self, _t: float, point: np.ndarray) -> np.ndarray:
        return np.array(
            [self._interpolate(self._ds[fld], point) for fld in ["bx1", "by1", "bz1"]]
        )

    def E(self, _t: float, point: np.ndarray) -> np.ndarray:
        return np.array(
            [
                self._interpolate(self._ds[fld], point)
                for fld in ["eflx", "efly", "eflz"]
            ]
        )

    def _interpolate(self, da: xr.DataArray, point: np.ndarray) -> float:
        val = da.interp(dict(zip(da.dims, point, strict=True))).to_numpy()
        return float(val)


class yee_cic_cxx(_openggcm.emfields_yee_cic):  # type: ignore[misc]
    """
    A class representing a Yee grid interpolator assuming CIC (Cloud in Cell) using C++.
    """

    def __init__(self, ds: xr.Dataset) -> None:
        super().__init__(
            ds["eflx"].to_numpy(),
            ds["efly"].to_numpy(),
            ds["eflz"].to_numpy(),
            ds["bx1"].to_numpy(),
            ds["by1"].to_numpy(),
            ds["bz1"].to_numpy(),
            ds["x"].to_numpy(),
            ds["y"].to_numpy(),
            ds["z"].to_numpy(),
            ds["x_nc"].to_numpy(),
            ds["y_nc"].to_numpy(),
            ds["z_nc"].to_numpy(),
        )

    def B(self, t: float, r: np.ndarray) -> np.ndarray:
        return np.asarray(super().B(t, r))

    def E(self, t: float, r: np.ndarray) -> np.ndarray:
        return np.asarray(super().E(t, r))


class yee_tsc_cxx(_openggcm.emfields_yee_tsc):  # type: ignore[misc]
    """
    A class representing a Yee grid interpolator assuming TSC (Triangular Shaped Cloud) using C++.
    """

    def __init__(self, ds: xr.Dataset) -> None:
        super().__init__(
            ds["eflx"].to_numpy(),
            ds["efly"].to_numpy(),
            ds["eflz"].to_numpy(),
            ds["bx1"].to_numpy(),
            ds["by1"].to_numpy(),
            ds["bz1"].to_numpy(),
            ds["x"].to_numpy(),
            ds["y"].to_numpy(),
            ds["z"].to_numpy(),
            ds["x_nc"].to_numpy(),
            ds["y_nc"].to_numpy(),
            ds["z_nc"].to_numpy(),
        )

    def B(self, t: float, r: np.ndarray) -> np.ndarray:
        return np.asarray(super().B(t, r))

    def E(self, t: float, r: np.ndarray) -> np.ndarray:
        return np.asarray(super().E(t, r))


class yee_tsc_python:
    """
    A class representing a Yee grid interpolator assuming TSC (Triangular Shaped Cloud) in Python.

    Uses 3-point non-uniform quadratic B-spline weights in each direction, and
    analytic gradients, so that ``JB`` (with ``JB[i, j] = dB_i / dx_j``) is
    available alongside ``B`` and ``E``. Positions are in the units of the grid
    coordinates; scaling is left to the caller.
    """

    def __init__(self, ds: xr.Dataset) -> None:
        self.bx1 = ds["bx1"].to_numpy()
        self.by1 = ds["by1"].to_numpy()
        self.bz1 = ds["bz1"].to_numpy()
        self.eflx = ds["eflx"].to_numpy()
        self.efly = ds["efly"].to_numpy()
        self.eflz = ds["eflz"].to_numpy()
        self.x = ds["x"].to_numpy()
        self.y = ds["y"].to_numpy()
        self.z = ds["z"].to_numpy()
        self.x_nc = ds["x_nc"].to_numpy()
        self.y_nc = ds["y_nc"].to_numpy()
        self.z_nc = ds["z_nc"].to_numpy()

    @staticmethod
    def _tsc_weights(
        x: float, g: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """
        TSC weights ``w`` and their derivatives ``dw`` with respect to ``x``, on the
        3-point stencil of indices ``indices`` centered on the nearest grid node.

        Mirrors ``interpolate::tsc_weights`` in ``emfields.hxx``. Returns None if
        the stencil would leave the grid.
        """
        n = len(g)
        i = int(np.searchsorted(g, x, side="left")) - 1  # g[i] < x <= g[i+1]
        if i < 0 or i >= n - 1:
            return None
        dx_cell = g[i + 1] - g[i]
        h = (x - g[i]) / dx_cell  # fractional position within the cell, [0, 1]
        if h >= 0.5:
            i += 1
            h -= 1.0  # now relative to node i, in [-0.5, 0.5)
        if i < 1 or i >= n - 1:
            return None

        wm = 0.5 * (0.5 - h) ** 2
        wp = 0.5 * (0.5 + h) ** 2
        w0 = 1.0 - wm - wp
        # dh/dx = 1 / dx_cell, and d(w)/dh = (-(0.5 - h), -2h, 0.5 + h)
        dw = np.array([-(0.5 - h), -2.0 * h, 0.5 + h]) / dx_cell

        indices = np.array([i - 1, i, i + 1])
        return indices, np.array([wm, w0, wp]), dw

    @staticmethod
    def _interpolate_field_and_grad(
        field: np.ndarray,
        ip: tuple[tuple[np.ndarray, np.ndarray, np.ndarray] | None, ...],
    ) -> tuple[float, np.ndarray]:
        """
        Interpolate ``field`` and its gradient, given per-direction stencil weights.

        Returns NaN if any direction's stencil is outside the grid.
        """
        if any(p is None for p in ip):
            return np.nan, np.full(3, np.nan)
        (idx, wx, dwx), (idy, wy, dwy), (idz, wz, dwz) = ip  # type: ignore[misc]

        xi = idx[:, None, None]
        yi = idy[None, :, None]
        zi = idz[None, None, :]
        f_stencil = field[xi, yi, zi]

        W_val = wx[:, None, None] * wy[None, :, None] * wz[None, None, :]
        W_dx = dwx[:, None, None] * wy[None, :, None] * wz[None, None, :]
        W_dy = wx[:, None, None] * dwy[None, :, None] * wz[None, None, :]
        W_dz = wx[:, None, None] * wy[None, :, None] * dwz[None, None, :]

        val = float(np.sum(f_stencil * W_val))
        grad = np.array(
            [
                np.sum(f_stencil * W_dx),
                np.sum(f_stencil * W_dy),
                np.sum(f_stencil * W_dz),
            ]
        )
        return val, grad

    def _get_ip(
        self, R: np.ndarray
    ) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray] | None]:
        x, y, z = R
        return {
            "x": self._tsc_weights(x, self.x),
            "y": self._tsc_weights(y, self.y),
            "z": self._tsc_weights(z, self.z),
            "x_nc": self._tsc_weights(x, self.x_nc),
            "y_nc": self._tsc_weights(y, self.y_nc),
            "z_nc": self._tsc_weights(z, self.z_nc),
        }

    def B(self, _t: float, R: ArrayLike) -> np.ndarray:
        ip = self._get_ip(np.asarray(R, dtype=float))
        Bx, _ = self._interpolate_field_and_grad(
            self.bx1, (ip["x_nc"], ip["y"], ip["z"])
        )
        By, _ = self._interpolate_field_and_grad(
            self.by1, (ip["x"], ip["y_nc"], ip["z"])
        )
        Bz, _ = self._interpolate_field_and_grad(
            self.bz1, (ip["x"], ip["y"], ip["z_nc"])
        )
        return np.array([Bx, By, Bz])

    def E(self, _t: float, R: ArrayLike) -> np.ndarray:
        # E is staggered differently from B, see prepare_yee_dataset
        ip = self._get_ip(np.asarray(R, dtype=float))
        Ex, _ = self._interpolate_field_and_grad(
            self.eflx, (ip["x"], ip["y_nc"], ip["z_nc"])
        )
        Ey, _ = self._interpolate_field_and_grad(
            self.efly, (ip["x_nc"], ip["y"], ip["z_nc"])
        )
        Ez, _ = self._interpolate_field_and_grad(
            self.eflz, (ip["x_nc"], ip["y_nc"], ip["z"])
        )
        return np.array([Ex, Ey, Ez])

    def JB(self, _t: float, R: ArrayLike) -> np.ndarray:
        """Jacobian of B, with ``JB[i, j] = dB_i / dx_j``."""
        ip = self._get_ip(np.asarray(R, dtype=float))
        _, dBx = self._interpolate_field_and_grad(
            self.bx1, (ip["x_nc"], ip["y"], ip["z"])
        )
        _, dBy = self._interpolate_field_and_grad(
            self.by1, (ip["x"], ip["y_nc"], ip["z"])
        )
        _, dBz = self._interpolate_field_and_grad(
            self.bz1, (ip["x"], ip["y"], ip["z_nc"])
        )
        return np.array([dBx, dBy, dBz])


class linear_in_time_cxx(_openggcm.emfields_linear_in_time):  # type: ignore[misc]
    """
    Linear interpolation in time between two C++ fields: f1 at t1 and f2 at t2.
    The weights are extrapolated outside [t1, t2]. The fields are referenced, so
    they must outlive this object.
    """

    def B(self, t: float, r: ArrayLike) -> np.ndarray:
        return np.asarray(super().B(t, r))

    def E(self, t: float, r: ArrayLike) -> np.ndarray:
        return np.asarray(super().E(t, r))

    def JB(self, t: float, r: ArrayLike) -> np.ndarray:
        return np.asarray(super().JB(t, r))


class linear_in_time_python:
    """
    Linear interpolation in time between two fields, of any kind: f1 at t1 and f2
    at t2. The weights are extrapolated outside [t1, t2]. JB is NaN if a field has
    no JB method, as for the C++ fields.
    """

    def __init__(self, f1: Any, f2: Any, t1: float, t2: float) -> None:
        if t1 == t2:
            msg = "t1 and t2 must differ"
            raise ValueError(msg)
        self.f1 = f1
        self.f2 = f2
        self.t1 = t1
        self.t2 = t2

    def _weights(self, t: float) -> tuple[float, float]:
        a = (t - self.t1) / (self.t2 - self.t1)
        return 1.0 - a, a

    def B(self, t: float, r: ArrayLike) -> np.ndarray:
        w1, w2 = self._weights(t)
        return w1 * np.asarray(self.f1.B(self.t1, r)) + w2 * np.asarray(
            self.f2.B(self.t2, r)
        )

    def E(self, t: float, r: ArrayLike) -> np.ndarray:
        w1, w2 = self._weights(t)
        return w1 * np.asarray(self.f1.E(self.t1, r)) + w2 * np.asarray(
            self.f2.E(self.t2, r)
        )

    def JB(self, t: float, r: ArrayLike) -> np.ndarray:
        w1, w2 = self._weights(t)
        return w1 * _jb_or_nan(self.f1, self.t1, r) + w2 * _jb_or_nan(
            self.f2, self.t2, r
        )


def _jb_or_nan(field: Any, t: float, r: ArrayLike) -> np.ndarray:
    """JB of a field at time t, or NaN if the field has no Jacobian."""
    if hasattr(field, "JB"):
        return np.asarray(field.JB(t, r))
    return np.full((3, 3), np.nan)


def prepare_yee_dataset(ds: xr.Dataset) -> xr.Dataset:
    """
    Prepare a Dataset of openggcm fields for the Yee grid interpolators.

    Adds the staggered coordinates ``x_nc``, ``y_nc``, ``z_nc`` (cell edges), and
    places the field components on their staggered locations: ``bx1`` on
    ``(x_nc, y, z)``, ``by1`` on ``(x, y_nc, z)``, ``bz1`` on ``(x, y, z_nc)``,
    and ``eflx``, ``efly``, ``eflz`` analogously.

    The fields are expected to be stored with dimensions ``(z, y, x)``, and the
    last index along each staggered direction is dropped.

    openggcm's ``eflx``, ``efly``, ``eflz`` are -E (they equal +v x B), so they are
    negated here: in the returned Dataset, and for the interpolators, they are E.
    Only apply this to openggcm output, and only once.

    FIXME: find out the underlying issue, why openggcm writes -E as ``eflx`` etc.,
    and whether this should be fixed there or in the readers instead.

    Note: This is a temporary helper. Once the readers provide properly staggered
    grids, the output should come directly from the reader instead.
    """
    x, y, z = ds.x.to_numpy(), ds.y.to_numpy(), ds.z.to_numpy()
    ds = ds.assign_coords(
        x=("x", x),
        y=("y", y),
        z=("z", z),
        x_nc=("x_nc", 0.5 * (x[1:] + x[:-1])),
        y_nc=("y_nc", 0.5 * (y[1:] + y[:-1])),
        z_nc=("z_nc", 0.5 * (z[1:] + z[:-1])),
    )
    ds["bx1"] = (
        ("x_nc", "y", "z"),
        ds.isel(x=slice(None, -1)).bx1.to_numpy().T,
    )
    ds["by1"] = (
        ("x", "y_nc", "z"),
        ds.isel(y=slice(None, -1)).by1.to_numpy().T,
    )
    ds["bz1"] = (
        ("x", "y", "z_nc"),
        ds.isel(z=slice(None, -1)).bz1.to_numpy().T,
    )
    ds["eflx"] = (
        ("x", "y_nc", "z_nc"),
        -ds.isel(y=slice(None, -1), z=slice(None, -1)).eflx.to_numpy().T,
    )
    ds["efly"] = (
        ("x_nc", "y", "z_nc"),
        -ds.isel(x=slice(None, -1), z=slice(None, -1)).efly.to_numpy().T,
    )
    ds["eflz"] = (
        ("x_nc", "y_nc", "z"),
        -ds.isel(x=slice(None, -1), y=slice(None, -1)).eflz.to_numpy().T,
    )
    return ds


# Default implementations

uniform = uniform_python
dipole = dipole_python
