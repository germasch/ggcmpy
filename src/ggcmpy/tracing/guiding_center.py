"""
guiding_center.py

Calculation of guiding center positions along particle trajectories.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ggcmpy import constants
from ggcmpy.tracing import emfields
from ggcmpy.tracing.common import GCA, particle_u

# pylint: disable=C0103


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
    ) -> tuple[float, float, float, float, float]:
        """
        Calculate the guiding center (x_gc, y_gc, z_gc, u_par, mu) of a particle at time
        t, with position x and normalized momentum u.
        """
        return self._to_guiding_center(t, x, u)

    def _to_guiding_center(
        self, t: float, x: np.ndarray, u: np.ndarray
    ) -> tuple[float, float, float, float, float]:
        """
        Calculate the guiding center position for a given time, position and velocity.

        Returns (x_gc, y_gc, z_gc, u_par, mu), with mu dimensionless: the magnetic
        moment in units of m c^2 / scale_B.
        """
        B = self.scale_B * self.fields.B(t, x)
        B_mag = np.linalg.norm(B)
        b_unit = B / B_mag
        x_gc = x + constants.c * np.cross(u, b_unit) / (
            self.q_over_m * B_mag * self.scale_r
        )

        # get B, E at guiding center position
        B = self.scale_B * self.fields.B(t, x_gc)
        B_mag = np.linalg.norm(B)
        b_unit = B / B_mag
        u_par = np.dot(u, b_unit)
        u_perp = u - u_par * b_unit
        # mu in units of m c^2 / scale_B, ie. mu = 0.5 m c^2 u_perp^2 / B in SI
        mu = 0.5 * np.linalg.norm(u_perp) ** 2 * self.scale_B / B_mag
        return x_gc[0], x_gc[1], x_gc[2], u_par, mu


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
    (not used yet) and state. The output rows get the GCA bit in state, and keep their info (a stopped particle stays stopped, a
    snapshot keeps its reason).
    """
    u = particle_u(df, who="to_guiding_center")
    x = df[["x", "y", "z"]].to_numpy(dtype=float)
    t = df["time"].to_numpy(dtype=float)
    calc_gc = calc_guiding_center(
        fields, q, m, scale_B=scale_B, scale_E=scale_E, scale_r=scale_r
    )
    rows = [calc_gc(t[i], x[i], u[i]) for i in range(len(df))]
    gc = pd.DataFrame(rows, columns=["x", "y", "z", "u0", "u1"], index=df.index)
    gc["u2"] = np.nan  # not used yet
    gc.insert(0, "time", df["time"])
    gc.insert(0, "id", df["id"])
    gc["state"] = df["state"].to_numpy(dtype=int) | GCA
    return gc
