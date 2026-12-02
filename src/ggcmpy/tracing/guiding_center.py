"""
guiding_center.py

Conversion between particle rows and guiding-center rows, in both directions.

The two conversions are exact inverses of each other (up to the tolerance of a fixed
point iteration). The guiding-center row (x_gc, u_par, mu, phi) is defined from the
particle (x, u) by

    x_gc   = x + (c / (q/m B)) (u - gamma beta_E) x b          B, E at the particle
    u_par  = u . b                                             B, E at the guiding center
    mu     = 0.5 |u_gyro|^2 / B,  u_gyro = u - u_par b - gamma beta_E
    phi    = angle of u_gyro from e1 towards e2,       (e1, e2, b) right-handed

where e1 = unit(b x xhat), e2 = b x e1, beta_E = E x B / (B^2 c) is the E x B drift
velocity over c and gamma = sqrt(1 + u^2) is the particle's. The gyration is about the
drift, so mu and phi only describe the gyration. This is the first-order treatment: the
Lorentz transform to the drift frame is replaced by subtracting gamma beta_E, which is
off by O(beta_E^2).

The inverse first rebuilds u from (u_par, mu, phi) with the fields at the guiding center
only (gamma follows from a quadratic equation), and then solves the first equation for
x, which has B(x) and E(x) on the right hand side, by iterating. The iteration
contracts by about rho / L, the gyroradius over the field's scale length.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ggcmpy import _openggcm, constants  # type: ignore[attr-defined]
from ggcmpy.tracing import emfields
from ggcmpy.tracing.common import GCA, U_COLUMNS, particle_u, require_state

# pylint: disable=C0103

# the gyrophase basis is e1 = unit(b x xhat), which is not defined for b || xhat
_BASIS_EPS = 1e-8
_FIXED_POINT_RTOL = 1e-13  # relative to the gyroradius
_FIXED_POINT_MAX_ITER = 100


def gyro_basis(b_unit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    The unit vectors (e1, e2) perpendicular to b_unit that the gyrophase is measured
    against: e1 = unit(b x xhat), e2 = b x e1, so that (e1, e2, b) is right-handed.
    For b along z this is e1 = yhat, e2 = -xhat.
    """
    e1 = np.cross(b_unit, [1.0, 0.0, 0.0])
    norm = np.linalg.norm(e1)
    if norm < _BASIS_EPS:
        msg = "gyrophase is not defined for B parallel to the x axis"
        raise ValueError(msg)
    e1 /= norm
    return e1, np.cross(b_unit, e1)


class calc_guiding_center:
    """
    Calculate the guiding center position for a given trajectory.
    """

    def __init__(
        self,
        fields: emfields.emfields,
        q: float,
        m: float,
        scale_B: float = 1.0,
        scale_E: float = 1.0,
        scale_r: float = 1.0,
    ):
        self.fields = fields
        self.q = q
        self.m = m
        self.scale_B = scale_B
        self.scale_E = scale_E
        self.scale_r = scale_r
        self.q_over_m = q / m

    def __call__(
        self, t: float, x: np.ndarray, u: np.ndarray
    ) -> tuple[float, float, float, float, float, float]:
        """
        Calculate the guiding center (x_gc, y_gc, z_gc, u_par, mu, phi) of a particle at
        time t, with position x and normalized momentum u.
        """
        return self._to_guiding_center(t, x, u)

    def _to_guiding_center(
        self, t: float, x: np.ndarray, u: np.ndarray
    ) -> tuple[float, float, float, float, float, float]:
        """
        Calculate the guiding center position for a given time, position and velocity.

        Returns (x_gc, y_gc, z_gc, u_par, mu, phi), with mu dimensionless: the magnetic
        moment in units of m c^2 / scale_B, and phi the gyrophase in (-pi, pi].
        """
        gamma = np.sqrt(1.0 + u @ u)
        B_mag, b_unit, beta_E = self._drift(t, x)
        # the gyration is about the E x B drift, u_gyro = u - gamma beta_E
        x_gc = x + constants.c * np.cross(u - gamma * beta_E, b_unit) / (
            self.q_over_m * B_mag * self.scale_r
        )

        # B, E at the guiding center position
        B_mag, b_unit, beta_E = self._drift(t, x_gc)
        u_par = np.dot(u, b_unit)
        u_gyro = u - u_par * b_unit - gamma * beta_E
        # mu in units of m c^2 / scale_B, ie. mu = 0.5 m c^2 u_gyro^2 / B in SI
        mu = 0.5 * (u_gyro @ u_gyro) * self.scale_B / B_mag
        e1, e2 = gyro_basis(b_unit)
        phi = np.arctan2(np.dot(u_gyro, e2), np.dot(u_gyro, e1))
        return x_gc[0], x_gc[1], x_gc[2], u_par, mu, phi

    def _drift(self, t: float, x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """|B| (T), b_unit and beta_E = (E x B / B^2) / c at position x (scale_r)."""
        B = self.scale_B * self.fields.B(t, x)
        E = self.scale_E * self.fields.E(t, x)
        B_mag = float(np.linalg.norm(B))
        return B_mag, B / B_mag, np.cross(E, B) / (B_mag**2 * constants.c)

    def to_particle(
        self, t: float, x_gc: np.ndarray, u_par: float, mu: float, phi: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        The inverse of __call__: the particle position x and normalized momentum u for
        the guiding center x_gc (in units of scale_r) with u_par, mu (in units of
        m c^2 / scale_B) and gyrophase phi at time t.
        """
        B_mag, b_unit, beta_E = self._drift(t, x_gc)
        e1, e2 = gyro_basis(b_unit)
        u_g = np.sqrt(2.0 * mu * B_mag / self.scale_B)
        u_gyro = u_g * (np.cos(phi) * e1 + np.sin(phi) * e2)
        # gamma^2 = 1 + u_par^2 + |u_gyro + gamma beta_E|^2, a quadratic in gamma
        beta2 = beta_E @ beta_E
        if not beta2 < 1.0:
            return np.full(3, np.nan), np.full(3, np.nan)
        cross = u_gyro @ beta_E
        gamma = (
            cross + np.sqrt(cross**2 + (1.0 - beta2) * (1.0 + u_par**2 + u_g**2))
        ) / (1.0 - beta2)
        u = u_par * b_unit + u_gyro + gamma * beta_E

        # x = x_gc - rho(x), where rho has B(x), E(x) in it: iterate from x = x_gc
        x = np.asarray(x_gc, dtype=float)
        for _ in range(_FIXED_POINT_MAX_ITER):
            B_mag, b_x, beta_x = self._drift(t, x)
            rho = (
                constants.c
                * np.cross(u - gamma * beta_x, b_x)
                / (self.q_over_m * B_mag * self.scale_r)
            )
            x_new = x_gc - rho
            if not np.all(np.isfinite(x_new)):
                return np.full(3, np.nan), np.full(3, np.nan)
            if np.linalg.norm(x_new - x) <= _FIXED_POINT_RTOL * np.linalg.norm(rho):
                return x_new, u
            x = x_new
        msg = "from_guiding_center: the gyroradius is not small compared to the field's scale"
        raise ValueError(msg)


def _convert_cxx(
    method: str,
    df: pd.DataFrame,
    x: np.ndarray,
    u: np.ndarray,
    fields: Any,
    q: float,
    m: float,
    scale_B: float,
    scale_E: float,
    scale_r: float,
) -> np.ndarray:
    """
    Run the C++ conversion (method is "to_guiding_center" or "from_guiding_center") on
    the rows of df, with positions x and u (n, 3) already read from it. Returns the
    converted (n, 6) positions and u.
    """
    rows = _openggcm.tracing.particles(
        np.arange(len(df), dtype=np.uint64),
        df["time"].to_numpy(dtype=float),
        np.ascontiguousarray(x),
        np.ascontiguousarray(u),
        df["state"].to_numpy(dtype=np.int32),
    )
    conv = _openggcm.tracing.guiding_center(fields, q, m, scale_B, scale_E, scale_r)
    _, _, r_out, u_out, _ = getattr(conv, method)(rows).to_tuple()
    return np.column_stack((r_out, u_out))


def to_guiding_center(
    df: pd.DataFrame,
    q: float,
    m: float,
    fields: emfields.emfields,
    scale_B: float = 1.0,
    scale_E: float = 1.0,
    scale_r: float = 1.0,
) -> pd.DataFrame:
    """
    Calculate the guiding center position for each row of a trajectory DataFrame.

    The rows need a state column with the GCA bit clear (particle rows). The output has
    the columns id, time, x, y, z (the guiding-center position), u0 = u_par, u1 = mu, u2
    = phi (the gyrophase, see the module docstring) and state. The output rows get the
    GCA bit in state, and keep their info (a stopped particle stays stopped, a snapshot
    keeps its reason).
    """
    u = particle_u(df, who="to_guiding_center")
    x = df[["x", "y", "z"]].to_numpy(dtype=float)
    t = df["time"].to_numpy(dtype=float)
    if len(df) == 0:
        rows = np.empty((0, 6))
    elif isinstance(fields, _openggcm.emfields):
        rows = _convert_cxx(
            "to_guiding_center", df, x, u, fields, q, m, scale_B, scale_E, scale_r
        )
    else:
        calc_gc = calc_guiding_center(
            fields, q, m, scale_B=scale_B, scale_E=scale_E, scale_r=scale_r
        )
        rows = np.array([calc_gc(t[i], x[i], u[i]) for i in range(len(df))])
    gc = pd.DataFrame(rows, columns=["x", "y", "z", "u0", "u1", "u2"], index=df.index)
    gc.insert(0, "time", df["time"])
    gc.insert(0, "id", df["id"])
    gc["state"] = df["state"].to_numpy(dtype=int) | GCA
    return gc


def from_guiding_center(
    df: pd.DataFrame,
    q: float,
    m: float,
    fields: emfields.emfields,
    scale_B: float = 1.0,
    scale_E: float = 1.0,
    scale_r: float = 1.0,
) -> pd.DataFrame:
    """
    Calculate the particle position and momentum for each row of a guiding-center
    DataFrame. This is the exact inverse of `to_guiding_center`.

    The rows need a state column with the GCA bit set, and a gyrophase in u2. The output
    has the columns id, time, x, y, z, u0, u1, u2 (the particle position and normalized
    momentum) and state, with the GCA bit cleared and the info kept.
    """
    require_state(df, gca=True, who="from_guiding_center")
    x_gc = df[["x", "y", "z"]].to_numpy(dtype=float)
    u = np.asarray(df[U_COLUMNS], dtype=float)
    if np.isnan(u[:, 2]).any():
        msg = "from_guiding_center: the guiding-center rows have no gyrophase in u2"
        raise ValueError(msg)
    t = df["time"].to_numpy(dtype=float)
    if len(df) == 0:
        out = np.empty((0, 6))
    elif isinstance(fields, _openggcm.emfields):
        out = _convert_cxx(
            "from_guiding_center", df, x_gc, u, fields, q, m, scale_B, scale_E, scale_r
        )
    else:
        calc_gc = calc_guiding_center(
            fields, q, m, scale_B=scale_B, scale_E=scale_E, scale_r=scale_r
        )
        out = np.empty((len(df), 6))
        for i in range(len(df)):
            out[i, :3], out[i, 3:] = calc_gc.to_particle(
                t[i], x_gc[i], u[i, 0], u[i, 1], u[i, 2]
            )
    prts = pd.DataFrame(out, columns=["x", "y", "z", *U_COLUMNS], index=df.index)
    prts.insert(0, "time", df["time"])
    prts.insert(0, "id", df["id"])
    prts["state"] = df["state"].to_numpy(dtype=int) & ~GCA
    return prts
