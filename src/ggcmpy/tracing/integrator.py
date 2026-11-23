"""
integrator.py

Test Particle Integrators
"""

from __future__ import annotations

from collections.abc import Sequence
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
from ggcmpy.tracing.common import (
    GCA,
    Event,
    is_valid,
    make_state,
    mark_snapshot,
    require_state,
    state,
)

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
        require_state(prts_df, gca=False, who="boris.integrate")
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
        scale_r=1.0,
    ):
        if isinstance(fields, xr.Dataset):
            fields = emfields.yee_cic_python(fields)

        super().__init__(
            fields,
            q=q,
            m=m,
            scale_B=scale_B,
            scale_E=scale_E,
            scale_r=scale_r,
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
    y, z, u_par, mu, where u_par = gamma v_par / c). The fields must provide
    JB, the Jacobian of B with JB[i, j] = dB_i / dx_j in grid units (e.g.
    emfields.yee_tsc_python).

    Internally the state is y = [x_gc, y_gc, z_gc, u_par, mu] in SI, with u_par =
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

    _columns: ClassVar[list[str]] = ["x", "y", "z", "u_par", "mu"]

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
            return np.zeros(5)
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
        return np.concatenate([dx_gc_dt, [du_par_dt, 0.0]])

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

        gcs_df has columns id, time, x, y, z (the guiding-center position), u_par, mu, state (with the GCA bit set), as returned by
        guiding_center.to_guiding_center, in grid units. Returns (final_df,
        snapshots_df) in the same units, with a state column (state). Each
        particle stops at its first event: invalid field data, or a GCA violation
        (|E_perp| >= c B, |dX/dt| >= c, or rho / L >= eps_max). Its last row is the
        state at that event, with the code of that event. final_df has one row per
        particle; snapshots_df has the samples every snapshot_interval seconds (plus
        start and the stop time), and, if snapshot_on_equator_crossing, the states
        where z crosses zero. Unlike boris_*, the crossing is located exactly by
        the ODE solver, not interpolated within a step.
        """
        require_state(gcs_df, gca=True, who="gc_integrator.integrate")
        finals = []
        snapshots = []
        for _, row in gcs_df.iterrows():
            t0 = float(row.time)
            y0 = np.array(
                [
                    self._scale_r * row.x,
                    self._scale_r * row.y,
                    self._scale_r * row.z,
                    constants.c * row.u_par,
                    row.mu,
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
        grad_B = self.JB(t, x).T @ b_unit
        rho = np.sqrt(2.0 * self.m * y[4] / B_mag) / abs(self.q)
        eps = rho * np.linalg.norm(grad_B) / B_mag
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
        samples in grid units (positions, dimensionless u_par, state), and the states
        at z = 0 crossings if equator is set (empty otherwise).
        """
        t0, t_final = t_eval[0], t_eval[-1]
        no_equator = self._to_frame(np.empty(0), np.empty((5, 0)), 0)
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
        df = pd.DataFrame(y, columns=self._columns)
        df.insert(0, "time", np.asarray(t, dtype=float))
        # every row of the GCA integrator has the GCA bit set
        df["state"] = np.broadcast_to(np.asarray(codes, dtype=int) | GCA, (len(df),))
        return df
