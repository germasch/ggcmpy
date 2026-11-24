from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ggcmpy import constants
from ggcmpy.tracing import emfields, guiding_center, integrator
from ggcmpy.tracing.common import make_state


def test_guiding_center_uniform_gyration():
    """guiding center stays fixed while a particle gyrates in a uniform B field"""
    q = constants.e  # [C]
    m = constants.m_e  # [kg]
    B_0 = 1e-8  # [T]
    v_0 = 0.5 * constants.c
    steps = 100

    fields = emfields.uniform_cxx(B_0=np.array([0.0, 0.0, B_0]))
    u0 = np.array([0.0, v_0, 0.0]) / constants.c
    gamma = np.sqrt(1.0 + np.linalg.norm(u0) ** 2)
    om_ce = q * B_0 / (gamma * m)
    r_ce = np.linalg.norm(u0) * constants.c / abs(om_ce)

    prts_df = pd.DataFrame(
        [
            {
                "id": 0.0,
                "time": 0.0,
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "u0": u0[0],
                "u1": u0[1],
                "u2": u0[2],
                "state": make_state(),
            }
        ]
    )
    t_final = 2 * np.pi / abs(om_ce)
    boris = integrator.boris_cxx(fields, q, m)
    _, df = boris.integrate(
        prts_df, t_final=t_final, dt_max_gyro=1.0 / steps, snapshot_interval_steps=1
    )

    df_gc = guiding_center.to_guiding_center(df, q, m, fields)

    assert len(df_gc) == len(df)
    # the guiding center should not move while the particle gyrates
    assert np.std(df_gc.x) < 1e-2 * r_ce
    assert np.std(df_gc.y) < 1e-2 * r_ce
    assert np.allclose(df_gc.z, 0.0)
    # parallel velocity is zero, and the magnetic moment is conserved
    assert np.allclose(df_gc.u0, 0.0, atol=1e-2 * np.linalg.norm(u0))
    assert np.std(df_gc.u1) < 1e-2 * np.mean(df_gc.u1)


def test_mu_is_in_units_of_mc2_over_scale_B():
    """mu = 0.5 u_perp^2 scale_B / B_SI = 0.5 u_perp^2 / B in units of scale_B"""
    scale_B = 1e-9
    fields = emfields.uniform_cxx(B_0=np.array([0.0, 0.0, 50.0]))  # 50 nT
    prts = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.3, make_state()]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )
    gc = guiding_center.to_guiding_center(
        prts, -constants.e, constants.m_e, fields, scale_B=scale_B
    )
    assert gc.u0.iloc[0] == pytest.approx(0.3)
    assert gc.u1.iloc[0] == pytest.approx(0.5 * 0.1**2 / 50.0)


def test_gc_integrator_keeps_mu_in_its_units():
    """the SI conversion of mu inside the integrator is undone in the output"""
    scale_B = 1e-9
    fields = emfields.uniform_cxx(B_0=np.array([0.0, 0.0, 50.0]))
    gc = integrator.gc_integrator(
        fields, -constants.e, constants.m_e, scale_B=scale_B, scale_r=1.0
    )
    mu = 1.0e-4
    seed = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, 0.2, mu, 0.0, make_state(gca=True)]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )
    final, _ = gc.integrate(seed, 1.0e-3)
    assert final.u1.iloc[0] == pytest.approx(mu, rel=1e-12)
    assert final.u0.iloc[0] == pytest.approx(0.2, rel=1e-9)
