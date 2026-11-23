"""
diagnostics.py

Quantities computed from trajectory DataFrames, for diagnostics only. The integrators
do not use them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ggcmpy import constants
from ggcmpy.tracing.common import GCA


def kinetic_energy(df: pd.DataFrame, m: float) -> np.ndarray:
    """
    Kinetic energy in eV of each particle row, from ux, uy, uz. Guiding-center rows do
    not have the full momentum, so the state of every row must say it is a Boris row
    (the GCA bit clear).
    """
    if "state" not in df:
        msg = "kinetic_energy: rows need a state column"
        raise ValueError(msg)
    if np.any(df["state"].to_numpy(dtype=int) & GCA):
        msg = "kinetic_energy: needs Boris rows, but some rows have the GCA bit set"
        raise ValueError(msg)
    u2 = np.sum(df[["ux", "uy", "uz"]].to_numpy(dtype=float) ** 2, axis=1)
    gamma_minus_1 = np.sqrt(1.0 + u2) - 1.0
    return np.asarray(gamma_minus_1 * m * constants.c**2 / constants.e, dtype=float)
