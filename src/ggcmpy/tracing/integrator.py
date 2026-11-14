"""
integrator.py

Test Particle Integrators
"""

from __future__ import annotations

from typing import ClassVar, Protocol

import numpy as np
import pandas as pd
import scipy.integrate  # type: ignore[import-untyped]
import xarray as xr

from ggcmpy import (
    constants,
)
from ggcmpy.tracing import emfields
from ggcmpy.tracing.boris_push import boris_push_cxx, boris_push_python

# pylint: disable=C0103


class boris_base:
    """
    Base class for Boris particle pusher.

    Methods:
        integrate(prts, ...):
            Pushes the particles in `prts`.
    """

    def __init__(
        self,
        fields: emfields.emfields,
        q=constants.e,
        m=constants.m_e,
        scale_B=1.0,
        scale_E=1.0,
        scale_r=1.0,
        boris_push_cls=None,
    ):
        self._fields = fields
        self._q = q
        self._m = m
        self._scale_B = scale_B
        self._scale_E = scale_E
        self._scale_r = scale_r
        self._boris_push_cls = boris_push_cls

    def integrate(
        self,
        prts_df: pd.DataFrame,
        t_final: float | None = None,
        dt_max: float | None = None,
        dt_max_gyro: float = 0.1,
        **kwargs,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        boris = self._boris_push_cls(
            self._fields,
            self._q,
            self._m,
            scale_B=self._scale_B,
            scale_E=self._scale_E,
            scale_r=self._scale_r,
        )

        prts_df, snapshots_df = boris.push(
            prts_df, t_final=t_final, dt_max=dt_max, dt_max_gyro=dt_max_gyro, **kwargs
        )

        return prts_df, snapshots_df


class boris_python(boris_base):
    """
    Boris particle pusher implemented in pure Python

    Methods:
        push(prts, t_final, dt_max, dt_max_gyro):
            Pushes the particles in `prts` from their current state to a maximum time of `t_final`,
            using a maximum time step of `dt_max` and a maximum gyro period of `dt_max_gyro`.
    """

    def __init__(
        self,
        fields: xr.Dataset | emfields.emfields,
        q=constants.e,
        m=constants.m_e,
        scale_B=1.0,
        scale_E=1.0,
    ):
        if isinstance(fields, xr.Dataset):
            fields = emfields.yee_cic_python(fields)

        super().__init__(
            fields,
            q=q,
            m=m,
            scale_B=scale_B,
            scale_E=scale_E,
            boris_push_cls=boris_push_python,
        )


class boris_cxx(boris_base):
    """
    Boris particle pusher implemented in C++.

    Methods:
        push(prts, t_final, dt_max, dt_max_gyro):
            Pushes the particles in `prts` from their current state to a maximum time of `t_final`,
            using a maximum time step of `dt_max` and a maximum gyro period of `dt_max_gyro`.
    """

    def __init__(
        self,
        fields: xr.Dataset | emfields.emfields,
        q=constants.e,
        m=constants.m_e,
        scale_B=1.0,
        scale_E=1.0,
        scale_r=1.0,
    ):
        if isinstance(fields, xr.Dataset):
            fields = emfields.yee_cic_cxx(fields)

        super().__init__(
            fields,
            q=q,
            m=m,
            scale_B=scale_B,
            scale_E=scale_E,
            scale_r=scale_r,
            boris_push_cls=boris_push_cxx,
        )


class emfields_jb(Protocol):
    """Fields with B, E and the Jacobian JB of B, as needed by gc_integrator."""

    def B(self, r: np.ndarray) -> np.ndarray: ...

    def E(self, r: np.ndarray) -> np.ndarray: ...

    def JB(self, r: np.ndarray) -> np.ndarray: ...


class gc_integrator:
    """
    Integrate the guiding-center equations of motion (nonrelativistic).

    The fields are given in grid units, as for the particle integrators: positions
    in units of scale_r, B in units of scale_B and E in units of scale_E. The
    rescaling is done here, so B, E, JB, initial_state and the output of __call__
    are in SI. The fields must provide JB, the Jacobian of B with
    JB[i, j] = dB_i / dx_j in grid units (e.g. emfields.yee_tsc_python).

    The state is y = [x_gc, y_gc, z_gc, v_par, mu]: position in m, parallel
    velocity in m/s, magnetic moment in J/T.

    Methods:
        initial_state(x0, v0):
            Guiding-center state for a particle at x0 (m) with velocity v0 (m/s).
        __call__(y0, t_eval):
            Integrate from y0 and return a DataFrame sampled at t_eval (s).
    """

    _columns: ClassVar[list[str]] = ["x_gc", "y_gc", "z_gc", "u_par", "mu"]

    def __init__(
        self,
        fields: emfields_jb,
        q: float = constants.e,
        m: float = constants.m_e,
        scale_B: float = 1.0,
        scale_E: float = 1.0,
        scale_r: float = 1.0,
    ):
        self._fields = fields
        self.q = q
        self.m = m
        self._scale_B = scale_B
        self._scale_E = scale_E
        self._scale_r = scale_r

    def B(self, r: np.ndarray) -> np.ndarray:
        return self._scale_B * np.asarray(self._fields.B(r / self._scale_r))

    def E(self, r: np.ndarray) -> np.ndarray:
        return self._scale_E * np.asarray(self._fields.E(r / self._scale_r))

    def JB(self, r: np.ndarray) -> np.ndarray:
        return (self._scale_B / self._scale_r) * np.asarray(
            self._fields.JB(r / self._scale_r)
        )

    def initial_state(self, x0: np.ndarray, v0: np.ndarray) -> np.ndarray:
        """
        Guiding-center state [x_gc, y_gc, z_gc, v_par, mu] for a particle at x0 (m)
        with velocity v0 (m/s). The gyro-offset is a single first-order step.
        """
        B = self.B(x0)
        b_unit = B / np.linalg.norm(B)
        x_gc = x0 + np.cross(v0, b_unit) / ((self.q / self.m) * np.linalg.norm(B))
        B_gc = self.B(x_gc)
        B_mag = np.linalg.norm(B_gc)
        b_unit = B_gc / B_mag
        v_par = np.dot(v0, b_unit)
        v_perp = v0 - v_par * b_unit
        mu = 0.5 * self.m * np.dot(v_perp, v_perp) / B_mag
        return np.concatenate([x_gc, [v_par, mu]])

    def _rhs(self, t: float, y: np.ndarray) -> np.ndarray:  # noqa: ARG002
        x_gc = y[0:3]
        v_par = y[3]
        mu = y[4]
        B = self.B(x_gc)
        JB = self.JB(x_gc)
        E = self.E(x_gc)
        B_mag = np.linalg.norm(B)
        b_unit = B / B_mag
        # grad |B|_j = sum_i b_i dB_i/dx_j
        grad_B = JB.T @ b_unit
        curlB = np.array(
            [JB[2, 1] - JB[1, 2], JB[0, 2] - JB[2, 0], JB[1, 0] - JB[0, 1]]
        )
        curlb = (curlB + np.cross(b_unit, grad_B)) / B_mag
        B_star = B + (v_par * self.m / self.q) * curlb
        E_star = E - (mu / self.q) * grad_B
        inv_Bpar_star = 1.0 / np.dot(b_unit, B_star)
        dx_gc_dt = (v_par * B_star + np.cross(E_star, b_unit)) * inv_Bpar_star
        dv_par_dt = (self.q / self.m) * inv_Bpar_star * np.dot(B_star, E_star)
        dmu_dt = 0.0  # mu is an adiabatic invariant
        return np.concatenate([dx_gc_dt, [dv_par_dt, dmu_dt]])

    def __call__(
        self, y0: np.ndarray, t_eval: np.ndarray, rtol: float = 1e-8
    ) -> pd.DataFrame:
        """
        Integrate from y0 and return a DataFrame sampled at t_eval (s).

        Raises RuntimeError if the solver fails or the result is not finite, e.g.
        when the guiding center leaves the grid of an interpolated field.
        """
        t_eval = np.asarray(t_eval, dtype=float)
        sol = scipy.integrate.solve_ivp(
            self._rhs,
            (t_eval[0], t_eval[-1]),
            np.asarray(y0, dtype=float),
            t_eval=t_eval,
            rtol=rtol,
        )
        if not sol.success or not np.all(np.isfinite(sol.y)):
            msg = f"guiding-center integration failed: {sol.message}"
            raise RuntimeError(msg)
        y = sol.y.T.copy()
        y[:, 3] /= constants.c  # state is in m/s; output is dimensionless
        df = pd.DataFrame(y, columns=self._columns)
        df.insert(0, "time", sol.t)
        return df


class gc_relativistic_integrator(gc_integrator):
    """
    Guiding-center integrator with relativistic corrections, for static fields.

    The state is y = [x_gc, y_gc, z_gc, u_par, mu], with u_par = gamma v_par in m/s
    and mu = gamma^2 m v_perp^2 / (2 B) conserved. gamma follows from mu and B:
    gamma^2 = 1 + (u_par^2 + 2 mu B / m) / c^2.

    The parallel equation and the magnetic moment follow Mignone et al. (2023,
    arXiv:2212.08064), with the L(v_E) and time-derivative terms left out. The
    drifts keep the nonrelativistic structure with v_par = u_par / gamma. Using
    p_par = m u_par in B* gives the usual form for the curvature term.
    """

    def _gamma(self, u_par: float, mu: float, B_mag: float) -> float:
        return float(
            np.sqrt(1.0 + (u_par**2 + 2.0 * mu * B_mag / self.m) / constants.c**2)
        )

    def initial_state(self, x0: np.ndarray, v0: np.ndarray) -> np.ndarray:
        """
        Guiding-center state [x_gc, y_gc, z_gc, u_par, mu] for a particle at x0 (m)
        with velocity v0 (m/s). The gyro-offset is a single first-order step.
        """
        gamma0 = 1.0 / np.sqrt(1.0 - np.dot(v0, v0) / constants.c**2)
        B = self.B(x0)
        B_mag = np.linalg.norm(B)
        b_unit = B / B_mag
        E_perp = self.E(x0) - np.dot(self.E(x0), b_unit) * b_unit
        if np.linalg.norm(E_perp) >= constants.c * B_mag:
            msg = "|E_perp| >= c B: the guiding-center approximation fails"
            raise ValueError(msg)
        x_gc = x0 + gamma0 * self.m * np.cross(v0, b_unit) / (self.q * B_mag)
        B_gc = self.B(x_gc)
        B_gc_mag = np.linalg.norm(B_gc)
        b_unit = B_gc / B_gc_mag
        v_par = np.dot(v0, b_unit)
        v_perp = v0 - v_par * b_unit
        mu = 0.5 * gamma0**2 * self.m * np.dot(v_perp, v_perp) / B_gc_mag
        return np.concatenate([x_gc, [gamma0 * v_par, mu]])

    def _rhs(self, t: float, y: np.ndarray) -> np.ndarray:  # noqa: ARG002
        x_gc = y[0:3]
        u_par = y[3]
        mu = y[4]
        B = self.B(x_gc)
        JB = self.JB(x_gc)
        E = self.E(x_gc)
        B_mag = np.linalg.norm(B)
        b_unit = B / B_mag
        grad_B = JB.T @ b_unit
        curlB = np.array(
            [JB[2, 1] - JB[1, 2], JB[0, 2] - JB[2, 0], JB[1, 0] - JB[0, 1]]
        )
        curlb = (curlB + np.cross(b_unit, grad_B)) / B_mag
        gamma = self._gamma(u_par, mu, float(B_mag))
        v_par = u_par / gamma
        B_star = B + (self.m * u_par / self.q) * curlb
        E_star = E - (mu / (gamma * self.q)) * grad_B
        inv_Bpar_star = 1.0 / np.dot(b_unit, B_star)
        dx_gc_dt = (v_par * B_star + np.cross(E_star, b_unit)) * inv_Bpar_star
        du_par_dt = (self.q / self.m) * inv_Bpar_star * np.dot(B_star, E_star)
        return np.concatenate([dx_gc_dt, [du_par_dt, 0.0]])
