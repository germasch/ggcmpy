"""
boris_push.py

Boris particle pusher implementations.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ggcmpy import _openggcm, constants  # type: ignore[attr-defined]
from ggcmpy.tracing import emfields
from ggcmpy.tracing.common import (
    Event,
    is_valid,
    mark_snapshot,
    require_state,
    state,
)

# pylint: disable=C0103,I1101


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


class boris_push_python:
    """
    A class implementing the Boris particle pusher algorithm in pure Python.
    """

    def __init__(
        self,
        fields: emfields.emfields,
        q=constants.e,
        m=constants.m_e,
        scale_B=1.0,
        scale_E=1.0,
        scale_r=1.0,
    ):
        self._fields = fields
        self._q = q
        self._m = m
        self._scale_B = scale_B
        self._scale_E = scale_E
        self._scale_r = scale_r

    def push(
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
            prts_df (pd.DataFrame): DataFrame containing particle states with columns ['id', 'time', 'x', 'y', 'z', 'ux', 'uy', 'uz', 'state'], the GCA bit of state clear.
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

        require_state(prts_df, gca=False, who="boris_push_python.push")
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
                u_prev = prts_df.loc[n, ["ux", "uy", "uz"]].to_numpy(dtype=float).copy()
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
                prts_df.loc[n, ["ux", "uy", "uz"]] = u_new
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
                                prts_df.loc[n, ["ux", "uy", "uz"]].to_numpy(
                                    dtype=float
                                ),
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
        row.loc[:, ["ux", "uy", "uz"]] = (u_prev * s1 + u * s2)[None, :]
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


def particles_cxx_to_pandas(prts: _openggcm.tracing.particles) -> pd.DataFrame:
    _id, t, r, u, _state = prts.to_tuple()
    if len(t) == 0:
        return pd.DataFrame(
            columns=("id", "time", "x", "y", "z", "ux", "uy", "uz", "state"),
            dtype=float,
        ).astype({"state": int})
    df = pd.DataFrame(
        np.column_stack((t, r, u)),
        columns=("time", "x", "y", "z", "ux", "uy", "uz"),
    )
    df["id"] = _id
    df["state"] = np.asarray(_state, dtype=int)
    return df


def particles_cxx_from_pandas(df: pd.DataFrame) -> _openggcm.tracing.particles:
    require_state(df, gca=False, who="particles_cxx_from_pandas")
    states = df["state"].to_numpy(dtype=np.int32)
    return _openggcm.tracing.particles(
        df["id"].to_numpy(),
        df["time"].to_numpy(),
        df[["x", "y", "z"]].to_numpy(),
        df[["ux", "uy", "uz"]].to_numpy(),
        states,
    )


class boris_push_cxx(_openggcm.tracing.boris):  # type: ignore[misc]
    """Wrapper class for the C++ boris class, providing a convenient interface for particle integration."""

    def push(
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
            prts_df (pd.DataFrame): DataFrame containing particle states with columns ['id', 'time', 'x', 'y', 'z', 'ux', 'uy', 'uz', 'state'], the GCA bit of state clear.
            t_final (float | None): Final time to push the particles to.
            max_steps (int | None): Maximum number of steps to take.
            dt_max (float | None): Maximum time step for the integration.
            dt_max_gyro (float): Maximum time step as fraction of the gyroperiod.
            events (Sequence of C++ events): Events from ggcmpy.tracing.events, the *_cxx
                ones only. Python events are rejected. Each is copied, so the caller's
                objects are not referenced after the call.
            snapshot_interval_steps (int | None): Interval between snapshots.
        """
        prts = particles_cxx_from_pandas(prts_df)

        snapshots = super().push(
            prts,
            t_final=t_final,
            max_steps=max_steps,
            dt_max=dt_max,
            dt_max_gyro=dt_max_gyro,
            events=tuple(events),
            **kwargs,
        )

        return particles_cxx_to_pandas(prts), particles_cxx_to_pandas(snapshots)
