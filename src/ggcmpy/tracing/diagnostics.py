"""
diagnostics.py

Quantities computed from trajectory DataFrames, for diagnostics only. The integrators
do not use them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ggcmpy import constants
from ggcmpy.tracing.common import particle_u


def kinetic_energy(df: pd.DataFrame, m: float) -> np.ndarray:
    """
    Kinetic energy in eV of each particle row, from u0, u1, u2 (= ux, uy, uz).
    Guiding-center rows do not have the full momentum, so the state of every row must
    say it is a Boris row (the GCA bit clear).
    """
    u = particle_u(df, who="kinetic_energy")
    u_sq = np.sum(u**2, axis=1)
    gamma_minus_1 = np.sqrt(1.0 + u_sq) - 1.0
    return np.asarray(gamma_minus_1 * m * constants.c**2 / constants.e, dtype=float)
