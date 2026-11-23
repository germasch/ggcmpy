from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ggcmpy import constants
from ggcmpy.tracing import emfields, integrator
from ggcmpy.tracing.common import (
    GCA,
    INFO_SHIFT,
    TERMINAL,
    make_state,
    mark_snapshot,
    reason,
    state,
)


def test_layout():
    """bit 0 is GCA, bit 1 TERMINAL, bits 2 and up the info"""
    assert (GCA, TERMINAL, INFO_SHIFT) == (1, 2, 2)
    assert int(state.VALID) == 0
    assert int(reason.FIELD_INVALID) == int(state.FIELD_INVALID) == (1 << 2) | TERMINAL
    assert int(reason.OUT_OF_BOUNDS) == int(state.OUT_OF_BOUNDS) == (4 << 2) | TERMINAL
    assert reason.SNAPSHOT_EQUATOR == 7 << 2
    for code in (state.FIELD_INVALID, state.OUT_OF_BOUNDS, state.INSIDE_RADIUS):
        assert code & TERMINAL
    assert not state.VALID & TERMINAL


def test_mark_snapshot_sets_criterion_and_keeps_gca_and_terminal():
    codes = np.array(
        [
            state.VALID,
            state.VALID | GCA,
            state.OUT_OF_BOUNDS,
            state.OUT_OF_BOUNDS | GCA,
        ]
    )
    marked = mark_snapshot(codes, reason.SNAPSHOT_EQUATOR)
    eq = make_state(reason.SNAPSHOT_EQUATOR)
    assert marked.tolist() == [
        eq,
        eq | GCA,
        state.OUT_OF_BOUNDS,
        state.OUT_OF_BOUNDS | GCA,
    ]


@pytest.mark.parametrize("pusher", [integrator.boris_cxx, integrator.boris_python])
def test_boris_snapshots_carry_their_criterion(pusher):
    fields = emfields.uniform_cxx(B_0=[0.0, 0.0, 1.0e-6])
    boris = pusher(fields, q=-constants.e, m=constants.m_e)
    prts = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, -1.0e-3, 0.0, 0.0, 1.0e-3]],
        columns=["id", "time", "x", "y", "z", "ux", "uy", "uz"],
    )
    final, snaps = boris.integrate(
        prts,
        t_final=1.0e-6,
        dt_max=1.0e-8,
        snapshot_interval_steps=50,
        snapshot_on_equator_crossing=True,
    )
    assert final.state.iloc[0] == state.VALID
    assert set(snaps.state) == {
        make_state(reason.SNAPSHOT_INTERVAL),
        make_state(reason.SNAPSHOT_EQUATOR),
    }


def test_gc_snapshots_carry_gca_and_criterion():
    fields = emfields.uniform_cxx(B_0=[0.0, 0.0, 1.0e-6])
    gc = integrator.gc_integrator(fields, q=-constants.e, m=constants.m_e)
    gcs = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, -1.0, 1.0e-3, 0.0]],
        columns=["id", "time", "x_gc", "y_gc", "z_gc", "u_par", "mu"],
    )
    final, snaps = gc.integrate(gcs, 1.0e-5, snapshot_on_equator_crossing=True)
    assert final.state.iloc[0] == state.VALID | GCA
    assert len(snaps) > 0
    assert set(snaps.state) == {make_state(reason.SNAPSHOT_EQUATOR, gca=True)}
