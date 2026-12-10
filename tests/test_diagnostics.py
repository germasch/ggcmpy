from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ggcmpy import constants
from ggcmpy.tracing import emfields, guiding_center
from ggcmpy.tracing.common import GCA, state
from ggcmpy.tracing.diagnostics import kinetic_energy

R_E = constants.radius_earth


def test_kinetic_energy_from_momentum():
    """u = (1, 0, 0) is gamma = sqrt(2): (sqrt(2) - 1) m c^2 in eV"""
    df = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, state.VALID]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )
    ekin = kinetic_energy(df, constants.m_e)
    expected = (np.sqrt(2.0) - 1.0) * constants.m_e * constants.c**2 / constants.e
    assert ekin == pytest.approx(expected, rel=1e-12)


def test_kinetic_energy_of_gca_rows_needs_the_fields():
    df = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, state.VALID | GCA]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )
    with pytest.raises(ValueError, match="fields"):
        kinetic_energy(df, constants.m_e)


@pytest.mark.parametrize(
    "fields",
    [
        emfields.dipole_python(np.array([0.0, 0.0, -8.0e22])),
        emfields.dipole_cxx(np.array([0.0, 0.0, -8.0e22])),
    ],
)
def test_kinetic_energy_of_guiding_centers_is_that_of_the_particles(fields):
    """to_guiding_center keeps the energy (no E), in mixed frames too"""
    q, m = -constants.e, constants.m_e
    prts = pd.DataFrame(
        [
            [0, 0.0, -5.0 * R_E, 0.0, 0.0, 0.0, 0.3, 0.3, state.VALID],
            [1, 1.0, -6.0 * R_E, 1.0 * R_E, 0.5 * R_E, 0.1, -0.2, 0.5, state.VALID],
        ],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )
    gcs = guiding_center.to_guiding_center(prts, q, m, fields)
    expected = kinetic_energy(prts, m)
    np.testing.assert_allclose(kinetic_energy(gcs, m, fields), expected, rtol=1e-10)
    mixed = pd.concat([prts.iloc[[0]], gcs.iloc[[1]]], ignore_index=True)
    np.testing.assert_allclose(kinetic_energy(mixed, m, fields), expected, rtol=1e-10)


def test_kinetic_energy_needs_state():
    df = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2"],
    )
    with pytest.raises(ValueError, match="state"):
        kinetic_energy(df, constants.m_e)
