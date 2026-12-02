"""
integrator.py

Test Particle Integrators
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar, Protocol

import numpy as np
import pandas as pd
import scipy.integrate  # type: ignore[import-untyped]
import xarray as xr

from ggcmpy import _openggcm, constants  # type: ignore[attr-defined]
from ggcmpy.tracing import emfields
from ggcmpy.tracing.common import (
    GCA,
    U_COLUMNS,
    Event,
    gca_u,
    is_valid,
    make_state,
    mark_snapshot,
    particle_u,
    require_state,
    state,
)

# pylint: disable=C0103


def particles_cxx_to_pandas(prts: _openggcm.tracing.particles) -> pd.DataFrame:
    _id, t, r, u, _state = prts.to_tuple()
    if len(t) == 0:
        return pd.DataFrame(
            columns=("id", "time", "x", "y", "z", *U_COLUMNS, "state"),
            dtype=float,
        ).astype({"state": int})
    df = pd.DataFrame(
        np.column_stack((t, r, u)),
        columns=("time", "x", "y", "z", *U_COLUMNS),
    )
    df["id"] = _id
    df["state"] = np.asarray(_state, dtype=int)
    return df


def particles_cxx_from_pandas(df: pd.DataFrame) -> _openggcm.tracing.particles:
    u = particle_u(df, who="particles_cxx_from_pandas")
    states = df["state"].to_numpy(dtype=np.int32)
    return _openggcm.tracing.particles(
        df["id"].to_numpy(),
        df["time"].to_numpy(),
        df[["x", "y", "z"]].to_numpy(),
        u,
        states,
    )


def _with_criterion(df: pd.DataFrame, c: state) -> pd.DataFrame:
    """The rows of a snapshot DataFrame, with c as the reason of each row."""
    df["state"] = mark_snapshot(df["state"].to_numpy(dtype=int), c)
    return df


def _first_event(events: Sequence[Event], t: float, r: np.ndarray) -> int:
    """State code of the first event that stops the particle at (t, r), else VALID."""
    for event in events:
        code = event(t, r)
        if not is_valid(code):
            return code
    return int(state.VALID)


class boris_python:
    """
    Boris particle pusher implemented in pure Python.

    Methods:
        integrate(prts_df, t_final, ...):
            Pushes the particles in `prts_df` from their current state.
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
            fields = emfields.yee_cic_python(fields)
        self._fields = fields
        self._q = q
        self._m = m
        self._scale_B = scale_B
        self._scale_E = scale_E
        self._scale_r = scale_r

    def integrate(
        self,
        prts_df: pd.DataFrame,
        t_final: float | None = None,
        max_steps: int | None = None,
        dt_max: float | None = None,
        dt_max_gyro: float = 0.1,
        snapshot_interval_steps: int | None = None,
        snapshot_on_equator_crossing: bool = False,
        events: Sequence[Event] = (),
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Pushes the particles in `prts_df` from their current state.

        Args:
            prts_df (pd.DataFrame): DataFrame containing particle states with columns ['id', 'time', 'x', 'y', 'z', 'u0', 'u1', 'u2', 'state'], the GCA bit of state clear.
            t_final (float | None): Final time to push the particles to.
            max_steps (int | None): Maximum number of steps to take.
            dt_max (float | None): Maximum time step for the integration.
            dt_max_gyro (float): Maximum time step as fraction of the gyroperiod.
            snapshot_interval_steps (int | None): Interval between snapshots.
            snapshot_on_equator_crossing (bool): Also snapshot where z crosses zero,
                by linear interpolation within the step, as boris_cxx does.
            events (Sequence[Event]): Events event(t, r) -> state, checked at the start
                and after each step. A particle stops at its last valid position, with
                the state of the first event that is not VALID. Positions are as in
                prts_df, not scaled by scale_r.
        """

        qprime = 0.5 * self._q / self._m

        assert t_final is not None or max_steps is not None

        require_state(prts_df, gca=False, who="boris_python.integrate")
        prts_df = prts_df.copy()  # don't modify input
        snapshots = []

        for n in range(len(prts_df)):
            # The starting position is checked here; after that, every step checks
            # its new position before committing it.
            code = _first_event(
                events,
                prts_df["time"].to_numpy(dtype=float)[n],
                prts_df.loc[n, ["x", "y", "z"]].to_numpy(dtype=float),
            )
            if not is_valid(code):
                prts_df.loc[n, "state"] = code
                continue

            step = 0
            while True:
                if t_final is not None and prts_df.loc[n, "time"] >= t_final:  # type: ignore[operator]
                    break

                if max_steps is not None and step >= max_steps:
                    break

                if (
                    snapshot_interval_steps is not None
                    and step % snapshot_interval_steps == 0
                ):
                    snapshots.append(
                        _with_criterion(prts_df.copy(), state.SNAPSHOT_INTERVAL)
                    )
                x_prev = prts_df.loc[n, ["x", "y", "z"]].to_numpy(dtype=float).copy()
                u_prev = prts_df.loc[n, U_COLUMNS].to_numpy(dtype=float).copy()
                t_prev = prts_df["time"].to_numpy(dtype=float)[n]

                B = self._scale_B * self._fields.B(t_prev, x_prev)
                gamma = np.sqrt(1 + np.linalg.norm(u_prev) ** 2)
                om_c = 2.0 * np.abs(qprime) * np.linalg.norm(B) / gamma
                dt = dt_max_gyro * 2.0 * np.pi / om_c
                if dt_max is not None:
                    dt = min(dt_max, dt)

                # Take the step on local copies, and commit only if it stays
                # finite. Fields are NaN outside the grid, which would otherwise
                # turn the time into NaN and the loop would never end.
                x_half = self.push_x(x_prev, u_prev, 0.5 * dt)
                t_half = t_prev + 0.5 * dt  # the fields at the half-pushed position
                B = self._scale_B * self._fields.B(t_half, x_half)
                E = self._scale_E * self._fields.E(t_half, x_half)
                u_new = self.push_u(u_prev, E, B, qprime * dt)
                x_new = self.push_x(x_half, u_new, 0.5 * dt)
                if not (np.all(np.isfinite(x_new)) and np.all(np.isfinite(u_new))):
                    prts_df.loc[n, "state"] = state.FIELD_INVALID
                    break

                code = _first_event(events, t_prev + dt, x_new)
                if not is_valid(code):
                    prts_df.loc[n, "state"] = code
                    break

                prts_df.loc[n, ["x", "y", "z"]] = x_new
                prts_df.loc[n, U_COLUMNS] = u_new
                prts_df.loc[n, "time"] += dt
                step += 1

                if snapshot_on_equator_crossing:
                    x_new = prts_df.loc[n, ["x", "y", "z"]].to_numpy(dtype=float)
                    if x_prev[2] * x_new[2] < 0.0 or x_prev[2] == 0.0:
                        snapshots.append(
                            self._equator_snapshot(
                                prts_df.loc[[n]],
                                x_prev,
                                u_prev,
                                t_prev,
                                x_new,
                                prts_df.loc[n, U_COLUMNS].to_numpy(dtype=float),
                                prts_df["time"].to_numpy(dtype=float)[n],
                            )
                        )

        if not snapshots:
            return prts_df, pd.DataFrame(columns=prts_df.columns)
        return prts_df, pd.concat(snapshots, ignore_index=True)

    @staticmethod
    def _equator_snapshot(
        row: pd.DataFrame,
        x_prev: np.ndarray,
        u_prev: np.ndarray,
        t_prev: float,
        x: np.ndarray,
        u: np.ndarray,
        t: float,
    ) -> pd.DataFrame:
        """Linear interpolation of the step to z = 0, as one-row DataFrame."""
        denom = x[2] - x_prev[2]
        s1 = 1.0 if denom == 0.0 else x[2] / denom
        s2 = 1.0 - s1
        row = row.copy()
        row.loc[:, ["x", "y", "z"]] = (x_prev * s1 + x * s2)[None, :]
        row.loc[:, U_COLUMNS] = (u_prev * s1 + u * s2)[None, :]
        row.loc[:, "time"] = t_prev * s1 + t * s2
        return _with_criterion(row, state.SNAPSHOT_EQUATOR)

    def push_x(self, x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
        inv_gamma = 1.0 / np.sqrt(1 + np.linalg.norm(u) ** 2)
        return x + (dt / self._scale_r) * u * inv_gamma * constants.c  # type: ignore[no-any-return]

    @staticmethod
    def push_u(u: np.ndarray, E: np.ndarray, B: np.ndarray, dq: float):
        um = u + dq * E / constants.c

        # Rotation due to magnetic field
        root = dq / np.sqrt(1.0 + np.linalg.norm(um) ** 2)
        tau = root * B
        tau_norm = 1.0 / (1.0 + np.linalg.norm(tau) ** 2)
        up = np.array(
            [
                (
                    (1.0 + (tau[0]) ** 2 - (tau[1]) ** 2 - (tau[2]) ** 2) * um[0]
                    + (2.0 * tau[0] * tau[1] + 2.0 * tau[2]) * um[1]
                    + (2.0 * tau[0] * tau[2] - 2.0 * tau[1]) * um[2]
                )
                * tau_norm,
                (
                    (2.0 * tau[0] * tau[1] - 2.0 * tau[2]) * um[0]
                    + (1.0 - (tau[0]) ** 2 + (tau[1]) ** 2 - (tau[2]) ** 2) * um[1]
                    + (2.0 * tau[1] * tau[2] + 2.0 * tau[0]) * um[2]
                )
                * tau_norm,
                (
                    (2.0 * tau[0] * tau[2] + 2.0 * tau[1]) * um[0]
                    + (2.0 * tau[1] * tau[2] - 2.0 * tau[0]) * um[1]
                    + (1.0 - (tau[0]) ** 2 - (tau[1]) ** 2 + (tau[2]) ** 2) * um[2]
                )
                * tau_norm,
            ]
        )
        return up + dq * E / constants.c


class boris_cxx(_openggcm.tracing.boris):  # type: ignore[misc]
    """
    Boris particle pusher implemented in C++.

    Methods:
        integrate(prts_df, t_final, ...):
            Pushes the particles in `prts_df` from their current state.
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
            fields, q, m, scale_B=scale_B, scale_E=scale_E, scale_r=scale_r
        )
        self._fields = fields  # the C++ class only references the fields

    def integrate(
        self,
        prts_df: pd.DataFrame,
        t_final: float | None = None,
        max_steps: int | None = None,
        dt_max: float | None = None,
        dt_max_gyro: float = 0.1,
        events: Sequence[_openggcm.tracing.event] = (),
        **kwargs,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Pushes the particles in `prts_df` from their current state.

        Args:
            prts_df (pd.DataFrame): DataFrame containing particle states with columns ['id', 'time', 'x', 'y', 'z', 'u0', 'u1', 'u2', 'state'], the GCA bit of state clear.
            t_final (float | None): Final time to push the particles to.
            max_steps (int | None): Maximum number of steps to take.
            dt_max (float | None): Maximum time step for the integration.
            dt_max_gyro (float): Maximum time step as fraction of the gyroperiod.
            events (Sequence of C++ events): Events from ggcmpy.tracing.events, the *_cxx
                ones only. Python events are rejected. Each is copied, so the caller's
                objects are not referenced after the call.
            snapshot_interval_steps (int | None): Interval between snapshots.
            snapshot_on_equator_crossing (bool): Also snapshot where z crosses zero.
        """
        require_state(prts_df, gca=False, who="boris_cxx.integrate")
        prts = particles_cxx_from_pandas(prts_df)

        snapshots = self.push(
            prts,
            t_final=t_final,
            max_steps=max_steps,
            dt_max=dt_max,
            dt_max_gyro=dt_max_gyro,
            events=tuple(events),
            **kwargs,
        )

        return particles_cxx_to_pandas(prts), particles_cxx_to_pandas(snapshots)


class emfields_jb(Protocol):
    """Fields with B, E and the Jacobian JB of B, as needed by gc_integrator."""

    def B(self, t: float, r: np.ndarray) -> np.ndarray: ...

    def E(self, t: float, r: np.ndarray) -> np.ndarray: ...

    def JB(self, t: float, r: np.ndarray) -> np.ndarray: ...


_EVENT_CODES = (state.FIELD_INVALID, state.GCA_VIOLATED)


class gc_integrator:
    """
    Integrate guiding-center trajectories, with relativistic corrections. The fields
    are evaluated at the time of each step, so they may depend on time (e.g. through
    emfields_linear_in_time), but the equations omit the time derivatives of the
    fields, so the result is only accurate for slow changes. Works on guiding-center
    states, like boris_* works on particles.

    Typical use, with the guiding-center state obtained from a particle:

        gcs = guiding_center.to_guiding_center(prts_df, q, m, fields, scale_B, scale_E, scale_r)
        gc = integrator.gc_integrator(fields, q, m, scale_B, scale_E, scale_r)
        final_df, snapshots_df = gc.integrate(gcs, t_final, snapshot_interval=...)

    The fields are given in grid units, as for the particle integrators: positions
    in units of scale_r, B in units of scale_B and E in units of scale_E. The
    rescaling is done here, and DataFrames are in grid units (columns id, time, x,
    y, z, u0, u1, u2, state, where u0 = u_par = gamma v_par / c, u1 = the magnetic
    moment mu in units of m c^2 / scale_B, and u2 = phi is the gyrophase, see
    guiding_center.py). The fields must provide
    JB, the Jacobian of B with JB[i, j] = dB_i / dx_j in grid units (e.g.
    emfields.yee_tsc_python).

    Internally the state is y = [x_gc, y_gc, z_gc, u_par, mu, phi] in SI, with u_par =
    gamma v_par in m/s and mu = gamma^2 m v_perp^2 / (2 B) conserved. gamma follows
    from mu and B: gamma^2 = 1 + (u_par^2 + 2 mu B / m) / c^2.

    The parallel equation and the magnetic moment follow Mignone et al. (2023,
    arXiv:2212.08064), with the L(v_E) and time-derivative terms left out. The
    drifts keep the nonrelativistic structure with v_par = u_par / gamma. Using
    p_par = m u_par in B* gives the usual form for the curvature term. For gamma -> 1
    this reduces to the nonrelativistic guiding-center equations.

    Methods:
        integrate(gcs_df, t_final, dt_max, snapshot_interval, rtol):
            Returns (final_df, snapshots_df), as boris_* does for particles.
    """

    # the ODE state, with u0 = u_par, u1 = mu and u2 = phi, the gyrophase
    _columns: ClassVar[list[str]] = ["x", "y", "z", "u0", "u1", "u2"]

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

    @property
    def _mu_unit(self) -> float:
        """The unit of mu in the frames, m c^2 / scale_B, in J/T."""
        return float(self.m * constants.c**2 / self._scale_B)

    def B(self, t: float, r: np.ndarray) -> np.ndarray:
        return self._scale_B * np.asarray(self._fields.B(t, r / self._scale_r))

    def E(self, t: float, r: np.ndarray) -> np.ndarray:
        return self._scale_E * np.asarray(self._fields.E(t, r / self._scale_r))

    def JB(self, t: float, r: np.ndarray) -> np.ndarray:
        """Jacobian of B, JB[i, j] = dB_i / dx_j, in T/m."""
        return (self._scale_B / self._scale_r) * np.asarray(
            self._fields.JB(t, r / self._scale_r)
        )

    def _gamma(self, u_par: float, mu: float, B_mag: float) -> float:
        return float(
            np.sqrt(1.0 + (u_par**2 + 2.0 * mu * B_mag / self.m) / constants.c**2)
        )

    def _rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        x_gc = y[0:3]
        if not self.field_valid(t, x_gc):
            # keep the solver away from NaN; the field event ends the integration
            return np.zeros(6)
        u_par = y[3]
        mu = y[4]
        B = self.B(t, x_gc)
        JB = self.JB(t, x_gc)
        E = self.E(t, x_gc)
        B_mag = np.linalg.norm(B)
        b_unit = B / B_mag
        # grad |B|_j = sum_i b_i dB_i/dx_j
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
        # the gyrophase advances with the gyrofrequency, in the right-handed sense
        # about b for q < 0. The rotation of the basis (e1, e2) with b is left out.
        dphi_dt = -self.q * B_mag / (gamma * self.m)
        return np.concatenate([dx_gc_dt, [du_par_dt, 0.0, dphi_dt]])

    def field_valid(self, t: float, x: np.ndarray) -> bool:
        """False if B, E or JB is not finite at position x (m), or B vanishes there."""
        B = self.B(t, x)
        if not np.all(np.isfinite(B)) or np.linalg.norm(B) == 0.0:
            return False
        return bool(
            np.all(np.isfinite(self.E(t, x))) and np.all(np.isfinite(self.JB(t, x)))
        )

    def integrate(
        self,
        gcs_df: pd.DataFrame,
        t_final: float,
        dt_max: float | None = None,
        snapshot_interval: float | None = None,
        rtol: float = 1e-8,
        eps_max: float = 0.1,
        snapshot_on_equator_crossing: bool = False,
        events: Sequence[Event] = (),
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Integrate guiding centers from their current state to t_final (s).

        events are event(t, r) -> state, with r in grid units (x / scale_r), as for
        the Boris pusher. A guiding center stops at the first event that is not VALID,
        with that state. The built-in FIELD_INVALID and GCA_VIOLATED stops apply as well.

        gcs_df has columns id, time, x, y, z (the guiding-center position), u0 = u_par, u1 = mu (in units of m c^2 / scale_B), u2 = phi (the gyrophase), state (with the GCA bit set), as returned by
        guiding_center.to_guiding_center, in grid units. Returns (final_df,
        snapshots_df) in the same units, with a state column (state). Each
        particle stops at its first event: invalid field data, or a GCA violation
        (|E_perp| >= c B, |dX/dt| >= c, or rho / L >= eps_max, with L the scale length of
        |B| or the radius of curvature of the field line, whichever is shorter). Its last row is the
        state at that event, with the code of that event. final_df has one row per
        particle; snapshots_df has the samples every snapshot_interval seconds (plus
        start and the stop time), and, if snapshot_on_equator_crossing, the states
        where z crosses zero. Unlike boris_*, the crossing is located exactly by
        the ODE solver, not interpolated within a step.
        """
        finals = []
        snapshots = []
        u_par_mu = gca_u(gcs_df, who="gc_integrator.integrate")
        phases = np.asarray(gcs_df["u2"], dtype=float)
        for i, (_, row) in enumerate(gcs_df.iterrows()):
            t0 = float(row.time)
            y0 = np.array(
                [
                    self._scale_r * row.x,
                    self._scale_r * row.y,
                    self._scale_r * row.z,
                    constants.c * u_par_mu[i, 0],
                    u_par_mu[i, 1] * self._mu_unit,
                    # a seed without a gyrophase (NaN) gets none out
                    phases[i] if np.isfinite(phases[i]) else 0.0,
                ]
            )
            if snapshot_interval is None:
                t_eval = np.array([t0, t_final])
            else:
                t_eval = np.append(np.arange(t0, t_final, snapshot_interval), t_final)
            df, equator = self._integrate_one(
                y0,
                t_eval,
                rtol,
                dt_max,
                eps_max,
                snapshot_on_equator_crossing,
                events,
            )
            if not np.isfinite(phases[i]):
                df["u2"] = np.nan
                equator["u2"] = np.nan
            df.insert(0, "id", row.id)
            finals.append(df.iloc[[-1]])
            parts = (
                [
                    df.assign(
                        state=mark_snapshot(
                            df["state"].to_numpy(), state.SNAPSHOT_INTERVAL
                        )
                    )
                ]
                if snapshot_interval is not None
                else []
            )
            if len(equator) > 0:
                equator.insert(0, "id", row.id)
                parts.append(equator)
            if parts:
                snapshots.append(
                    pd.concat(parts, ignore_index=True).sort_values(
                        "time", kind="stable"
                    )
                )
        columns = ["id", "time", *self._columns, "state"]
        final_df = (
            pd.concat(finals, ignore_index=True)
            if finals
            else pd.DataFrame(columns=columns)
        )
        snapshots_df = (
            pd.concat(snapshots, ignore_index=True)
            if snapshots
            else pd.DataFrame(columns=columns)
        )
        return final_df, snapshots_df

    def _margins(self, t: float, y: np.ndarray, eps_max: float) -> dict[state, float]:
        """Margins for each condition: positive means valid, negative means violated."""
        x = y[0:3]
        if not self.field_valid(t, x):
            # leaving the field is reported by FIELD_INVALID alone
            return {state.FIELD_INVALID: -1.0, state.GCA_VIOLATED: 1.0}
        B = self.B(t, x)
        B_mag = float(np.linalg.norm(B))
        b_unit = B / B_mag
        E = self.E(t, x)
        E_perp = E - np.dot(E, b_unit) * b_unit
        JB = self.JB(t, x)
        grad_B = JB.T @ b_unit
        # curvature of the field line, (b . grad) b; its radius R_c = 1 / |curvature|
        curvature = (JB @ b_unit - b_unit * (b_unit @ JB @ b_unit)) / B_mag
        rho = np.sqrt(2.0 * self.m * y[4] / B_mag) / abs(self.q)
        # rho over the scale length of B, or of the field line's bend: eps = 1 / kappa^2
        # with kappa^2 = R_c / rho. The bend is what a current sheet has at its center,
        # where |grad B| = 0.
        eps = rho * max(np.linalg.norm(grad_B) / B_mag, np.linalg.norm(curvature))
        dxdt = self._rhs(t, y)[0:3]
        return {
            state.FIELD_INVALID: 1.0,
            state.GCA_VIOLATED: min(
                constants.c * B_mag - np.linalg.norm(E_perp),
                constants.c - np.linalg.norm(dxdt),
                eps_max - eps,
            ),
        }

    def _integrate_one(
        self,
        y0: np.ndarray,
        t_eval: np.ndarray,
        rtol: float,
        max_step: float | None,
        eps_max: float,
        equator: bool,
        events: Sequence[Event] = (),
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Integrate one particle in SI units, stopping at its first event. Returns the
        samples in grid units (positions, dimensionless u0 = u_par and u1 = mu, state), and the states
        at z = 0 crossings if equator is set (empty otherwise).
        """
        t0, t_final = t_eval[0], t_eval[-1]
        no_equator = self._to_frame(np.empty(0), np.empty((6, 0)), 0)
        start = self._margins(t0, y0, eps_max)
        if any(v < 0 for v in start.values()):
            code = next(k for k, v in start.items() if v < 0)
            return self._to_frame(t_eval[:1], y0[:, None], code), no_equator
        for ev in events:
            ev_code = ev(t0, y0[0:3] / self._scale_r)
            if not is_valid(ev_code):
                return self._to_frame(t_eval[:1], y0[:, None], ev_code), no_equator

        def make_event(code: state):
            def event(t: float, y: np.ndarray) -> float:
                return self._margins(t, y, eps_max)[code]

            event.terminal = True  # type: ignore[attr-defined]
            event.direction = -1  # type: ignore[attr-defined]
            return event

        def z_event(_t: float, y: np.ndarray) -> float:
            return float(y[2])

        z_event.terminal = False  # type: ignore[attr-defined]
        z_event.direction = 0  # type: ignore[attr-defined]

        # the code of each user event's latest non-VALID evaluation: a user event
        # stops the integration only after it has returned a non-VALID code
        invalid_codes: list[int] = [int(state.VALID)] * len(events)

        def user_event(k: int, ev: Event):
            # +1 while the event is VALID, -1 once it is not, so the solver locates
            # the switch; the code is recorded in invalid_codes[k]
            def margin(t: float, y: np.ndarray) -> float:
                code = ev(t, y[0:3] / self._scale_r)
                if is_valid(code):
                    return 1.0
                invalid_codes[k] = int(code)
                return -1.0

            margin.terminal = True  # type: ignore[attr-defined]
            margin.direction = -1  # type: ignore[attr-defined]
            return margin

        solve_events = [make_event(c) for c in _EVENT_CODES]
        solve_events += [user_event(k, ev) for k, ev in enumerate(events)]
        if equator:
            solve_events.append(z_event)
        sol = scipy.integrate.solve_ivp(
            self._rhs,
            (t0, t_final),
            y0,
            t_eval=t_eval,
            rtol=rtol,
            # the gyrophase does not feed back, so it stays out of the step control
            atol=np.array([1e-6] * 5 + [np.inf]),
            max_step=np.inf if max_step is None else max_step,
            events=solve_events,
        )
        equator_df = no_equator
        if equator and len(sol.t_events[-1]) > 0:
            equator_df = self._to_frame(
                sol.t_events[-1],
                sol.y_events[-1].T,
                np.full(
                    len(sol.t_events[-1]),
                    make_state(state.SNAPSHOT_EQUATOR),
                    dtype=int,
                ),
            )
        if not sol.success:
            ok = np.all(np.isfinite(sol.y), axis=0)
            return (
                self._to_frame(sol.t[ok], sol.y[:, ok], state.SOLVER_FAILED),
                equator_df,
            )

        t_arr, y_arr = sol.t, sol.y
        n_builtin = len(_EVENT_CODES)
        fired: list[tuple[float, np.ndarray, int]] = [
            (ts[0], ys[0], code)
            for ts, ys, code in zip(
                sol.t_events[:n_builtin],
                sol.y_events[:n_builtin],
                _EVENT_CODES,
                strict=True,
            )
            if len(ts) > 0
        ]
        for k in range(len(events)):
            ts, ys = sol.t_events[n_builtin + k], sol.y_events[n_builtin + k]
            if len(ts) > 0:
                fired.append((ts[0], ys[0], invalid_codes[k]))
        fired_code = int(state.VALID)
        if fired:
            # solve_ivp leaves the event point out of sol.t, so append it
            t_ev, y_ev, fired_code = min(fired, key=lambda f: f[0])
            t_arr = np.append(t_arr, t_ev)
            y_arr = np.column_stack([y_arr, y_ev])
            # no equator crossings after the stop
            if len(equator_df) > 0:
                keep = equator_df.time.to_numpy() <= t_ev
                equator_df = equator_df[keep].reset_index(drop=True)
        states = np.zeros(len(t_arr), dtype=int)
        states[-1] = fired_code
        return self._to_frame(t_arr, y_arr, states), equator_df

    def _to_frame(self, t: np.ndarray, y: np.ndarray, codes) -> pd.DataFrame:
        """Samples in SI (y has one column per sample) -> grid-unit DataFrame."""
        y = y.T.copy()
        y[:, 0:3] /= self._scale_r
        y[:, 3] /= constants.c
        y[:, 4] /= self._mu_unit
        y[:, 5] = np.arctan2(np.sin(y[:, 5]), np.cos(y[:, 5]))  # phi in (-pi, pi]
        df = pd.DataFrame(y, columns=self._columns)
        df.insert(0, "time", np.asarray(t, dtype=float))
        # every row of the GCA integrator has the GCA bit set
        df["state"] = np.broadcast_to(np.asarray(codes, dtype=int) | GCA, (len(df),))
        return df


class gc_integrator_cxx(_openggcm.tracing.gca):  # type: ignore[misc]
    """
    Guiding-center integrator implemented in C++, with the equations and the units of
    gc_integrator. The fields must be C++ fields that provide JB (e.g.
    emfields.dipole_cxx, yee_tsc_cxx).

    Unlike gc_integrator it follows the Boris pusher: the conditions (invalid fields,
    GCA violated, events) are checked at the end of each step, so a guiding center
    stops at the last step before it, and snapshots are every snapshot_interval_steps
    steps. Equator crossings are interpolated within the step.
    """

    def __init__(
        self,
        fields: emfields.emfields,
        q: float = constants.e,
        m: float = constants.m_e,
        scale_B: float = 1.0,
        scale_E: float = 1.0,
        scale_r: float = 1.0,
    ):
        super().__init__(
            fields, q, m, scale_B=scale_B, scale_E=scale_E, scale_r=scale_r
        )
        self._fields = fields  # the C++ class only references the fields

    def integrate(
        self,
        gcs_df: pd.DataFrame,
        t_final: float,
        dt_max: float | None = None,
        events: Sequence[_openggcm.tracing.event] = (),
        **kwargs: Any,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Integrate the guiding centers in gcs_df to t_final (s). Returns (final_df,
        snapshots_df), as gc_integrator.

        Args:
            gcs_df: columns id, time, x, y, z, u0 = u_par, u1 = mu, u2 = phi and state
                (the GCA bit set), as returned by guiding_center.to_guiding_center.
            dt_max: maximum step in s.
            events: C++ events, as for boris_cxx.
            rtol, eps_max, snapshot_interval_steps, snapshot_on_equator_crossing:
                keyword arguments, see gc_integrator and boris_cxx.
        """
        require_state(gcs_df, gca=True, who="gc_integrator_cxx.integrate")
        gcs = _openggcm.tracing.particles(
            gcs_df["id"].to_numpy(),
            gcs_df["time"].to_numpy(),
            gcs_df[["x", "y", "z"]].to_numpy(),
            np.asarray(gcs_df[U_COLUMNS], dtype=float),
            gcs_df["state"].to_numpy(dtype=np.int32),
        )
        snapshots = self.push(
            gcs, t_final, dt_max=dt_max, events=tuple(events), **kwargs
        )
        return particles_cxx_to_pandas(gcs), particles_cxx_to_pandas(snapshots)


class tracer_cxx(_openggcm.tracing.tracer):  # type: ignore[misc]
    """
    Particles and guiding centers in one integrator, in C++. Each row is followed as
    what its GCA bit says, with the Boris pusher or the guiding-center integrator, and
    switches by itself: a guiding center that violates the GCA conditions (see
    gc_integrator) becomes a particle at its last valid step; a particle becomes a
    guiding center when, after min_dwell_gyro gyroperiods as a particle, the guiding
    center it maps to meets the GCA conditions with eps_enter < eps_max. Both kinds of
    rows may be mixed, and the output rows are of either kind.

    The fields must be C++ fields that provide JB, in grid units with the scales, as
    for boris_cxx and gc_integrator_cxx.
    """

    def __init__(
        self,
        fields: emfields.emfields,
        q: float = constants.e,
        m: float = constants.m_e,
        scale_B: float = 1.0,
        scale_E: float = 1.0,
        scale_r: float = 1.0,
    ):
        super().__init__(
            fields, q, m, scale_B=scale_B, scale_E=scale_E, scale_r=scale_r
        )
        self._fields = fields  # the C++ class only references the fields

    def integrate(
        self,
        prts_df: pd.DataFrame,
        t_final: float,
        dt_max: float | None = None,
        events: Sequence[_openggcm.tracing.event] = (),
        **kwargs: Any,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Integrate the rows in prts_df to t_final (s). Returns (final_df, snapshots_df),
        as boris_cxx.

        Args:
            prts_df: columns id, time, x, y, z, u0, u1, u2 and state, particle rows
                (GCA bit clear) or guiding-center rows (set), in any mix.
            dt_max: maximum step of the Boris pusher and of the GCA solver, in s.
            events: C++ events, as for boris_cxx.
            dt_max_gyro, rtol, eps_max, eps_enter, handoff_every_steps,
            min_dwell_gyro, snapshot_interval_steps, snapshot_on_equator_crossing,
            snapshot_on_handoff: keyword arguments; see the C++ tracer_params.
                With snapshot_on_handoff, each switch leaves a row (state info
                SNAPSHOT_HANDOFF) in the new mode, at the time of the switch.
        """
        if "state" not in prts_df:
            msg = "tracer_cxx.integrate: rows need a state column"
            raise ValueError(msg)
        prts = _openggcm.tracing.particles(
            prts_df["id"].to_numpy(),
            prts_df["time"].to_numpy(),
            prts_df[["x", "y", "z"]].to_numpy(),
            np.asarray(prts_df[U_COLUMNS], dtype=float),
            prts_df["state"].to_numpy(dtype=np.int32),
        )
        snapshots = self.push(
            prts, t_final, dt_max=dt_max, events=tuple(events), **kwargs
        )
        return particles_cxx_to_pandas(prts), particles_cxx_to_pandas(snapshots)
