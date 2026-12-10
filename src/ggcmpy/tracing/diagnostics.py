"""
diagnostics.py

Quantities computed from trajectory DataFrames, for diagnostics only. The integrators
do not use them.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ggcmpy import constants
from ggcmpy.tracing.common import U_COLUMNS, is_gca


def kinetic_energy(df: pd.DataFrame, m: float, fields: Any = None) -> np.ndarray:
    """
    Kinetic energy in eV of each row. Particle rows (GCA bit clear) have it from u0,
    u1, u2 (= ux, uy, uz). Guiding-center rows have u0 = u_par and u1 = mu (in units of
    m c^2 / scale_B), and need |B| at the guiding center: fields, in the units of the
    rows (B in units of scale_B, positions as in x, y, z), evaluated at each row's time
    and position. gamma^2 = 1 + u_par^2 + 2 mu |B|; the E x B drift is left out.
    """
    if "state" not in df:
        msg = "kinetic_energy: rows need a state column"
        raise ValueError(msg)
    u = np.asarray(df[U_COLUMNS], dtype=float)
    gca = np.asarray(is_gca(df["state"]))
    u_sq = np.sum(u**2, axis=1)
    if gca.any():
        if fields is None:
            msg = "kinetic_energy: guiding-center rows need the fields, for |B|"
            raise ValueError(msg)
        t = df["time"].to_numpy(dtype=float)[gca]
        r = df[["x", "y", "z"]].to_numpy(dtype=float)[gca]
        B = np.array(
            [np.linalg.norm(fields.B(ti, ri)) for ti, ri in zip(t, r, strict=True)]
        )
        u_sq[gca] = u[gca, 0] ** 2 + 2.0 * u[gca, 1] * B
    gamma_minus_1 = np.sqrt(1.0 + u_sq) - 1.0
    return np.asarray(gamma_minus_1 * m * constants.c**2 / constants.e, dtype=float)
