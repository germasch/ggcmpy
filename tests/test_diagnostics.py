from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ggcmpy import constants
from ggcmpy.tracing.common import GCA, state
from ggcmpy.tracing.diagnostics import kinetic_energy


def test_kinetic_energy_from_momentum():
    """u = (1, 0, 0) is gamma = sqrt(2): (sqrt(2) - 1) m c^2 in eV"""
    df = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, state.VALID]],
        columns=["id", "time", "x", "y", "z", "ux", "uy", "uz", "state"],
    )
    ekin = kinetic_energy(df, constants.m_e)
    expected = (np.sqrt(2.0) - 1.0) * constants.m_e * constants.c**2 / constants.e
    assert ekin == pytest.approx(expected, rel=1e-12)


def test_kinetic_energy_rejects_gca_rows():
    df = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, state.VALID | GCA]],
        columns=["id", "time", "x", "y", "z", "ux", "uy", "uz", "state"],
    )
    with pytest.raises(ValueError, match="GCA bit"):
        kinetic_energy(df, constants.m_e)


def test_kinetic_energy_needs_state():
    df = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]],
        columns=["id", "time", "x", "y", "z", "ux", "uy", "uz"],
    )
    with pytest.raises(ValueError, match="state"):
        kinetic_energy(df, constants.m_e)
