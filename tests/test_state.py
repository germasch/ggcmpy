from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ggcmpy import constants
from ggcmpy.tracing import emfields, guiding_center, integrator
from ggcmpy.tracing.common import (
    GCA,
    INFO_SHIFT,
    gca_u,
    info,
    is_gca,
    is_valid,
    make_state,
    mark_snapshot,
    particle_u,
    state,
)


def test_layout():
    """bit 0 is GCA; bits 1 and up the info, which is 0 for a valid row"""
    assert (GCA, INFO_SHIFT) == (1, 1)
    assert int(state.VALID) == 0
    assert int(state.FIELD_INVALID) == 1 << 1
    assert int(state.OUT_OF_BOUNDS) == 4 << 1
    assert int(state.SNAPSHOT_EQUATOR) == 7 << 1
    assert int(state.SNAPSHOT_HANDOFF) == 8 << 1
    for code in (state.FIELD_INVALID, state.OUT_OF_BOUNDS, state.INSIDE_RADIUS):
        assert not is_valid(code)
        assert not is_valid(code | GCA)
    assert is_valid(state.VALID)
    assert is_valid(state.VALID | GCA)


def test_mark_snapshot_sets_criterion_and_keeps_stopped_rows():
    codes = np.array(
        [
            state.VALID,
            state.VALID | GCA,
            state.OUT_OF_BOUNDS,
            state.OUT_OF_BOUNDS | GCA,
        ]
    )
    marked = mark_snapshot(codes, state.SNAPSHOT_EQUATOR)
    eq = make_state(state.SNAPSHOT_EQUATOR)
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
        [[0, 0.0, 0.0, 0.0, -1.0e-3, 0.0, 0.0, 1.0e-3, make_state()]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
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
        make_state(state.SNAPSHOT_INTERVAL),
        make_state(state.SNAPSHOT_EQUATOR),
    }


def test_gc_snapshots_carry_gca_and_criterion():
    fields = emfields.uniform_cxx(B_0=[0.0, 0.0, 1.0e-6])
    gc = integrator.gc_integrator(fields, q=-constants.e, m=constants.m_e)
    gcs = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, -1.0, 1.0e-3, 0.0, 0.0, make_state(gca=True)]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )
    final, snaps = gc.integrate(gcs, 1.0e-5, snapshot_on_equator_crossing=True)
    assert final.state.iloc[0] == state.VALID | GCA
    assert len(snaps) > 0
    assert set(snaps.state) == {make_state(state.SNAPSHOT_EQUATOR, gca=True)}


def test_to_guiding_center_sets_gca_and_keeps_info():
    fields = emfields.uniform_cxx(B_0=[0.0, 0.0, 1.0e-6])
    prts = pd.DataFrame(
        [
            [0, 0.0, 0.0, 0.0, 0.0, 1.0e-3, 0.0, 0.0, state.VALID],
            [1, 0.0, 0.0, 0.0, 0.0, 1.0e-3, 0.0, 0.0, state.OUT_OF_BOUNDS],
            [2, 0.0, 0.0, 0.0, 0.0, 1.0e-3, 0.0, 0.0, state.SNAPSHOT_EQUATOR],
        ],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )
    gc = guiding_center.to_guiding_center(
        prts, q=-constants.e, m=constants.m_e, fields=fields
    )
    assert gc.state.tolist() == [
        state.VALID | GCA,
        state.OUT_OF_BOUNDS | GCA,
        state.SNAPSHOT_EQUATOR | GCA,
    ]
    assert "E_kin" not in gc.columns


def test_to_guiding_center_rejects_gca_input():
    fields = emfields.uniform_cxx(B_0=[0.0, 0.0, 1.0e-6])
    prts = pd.DataFrame(
        [[0, 0.0, 0.0, 0.0, 0.0, 1.0e-3, 0.0, 0.0, state.VALID | GCA]],
        columns=["id", "time", "x", "y", "z", "u0", "u1", "u2", "state"],
    )
    with pytest.raises(ValueError, match="GCA bit"):
        guiding_center.to_guiding_center(
            prts, q=-constants.e, m=constants.m_e, fields=fields
        )


@pytest.mark.parametrize("pusher", [integrator.boris_cxx, integrator.boris_python])
def test_boris_integrate_checks_the_seed_state(pusher):
    fields = emfields.uniform_cxx(B_0=[0.0, 0.0, 1.0e-6])
    boris = pusher(fields, q=-constants.e, m=constants.m_e)
    columns = ["id", "time", "x", "y", "z", "u0", "u1", "u2"]
    row = [0, 0.0, 0.0, 0.0, 0.0, 1.0e-3, 0.0, 0.0]
    with pytest.raises(ValueError, match="state column"):
        boris.integrate(pd.DataFrame([row], columns=columns), t_final=1.0e-9)
    gca_seed = pd.DataFrame([[*row, GCA]], columns=[*columns, "state"])
    with pytest.raises(ValueError, match="particle"):
        boris.integrate(gca_seed, t_final=1.0e-9)


def test_gc_integrate_checks_the_seed_state():
    fields = emfields.uniform_cxx(B_0=[0.0, 0.0, 1.0e-6])
    gc = integrator.gc_integrator(fields, q=-constants.e, m=constants.m_e)
    columns = ["id", "time", "x", "y", "z", "u0", "u1", "u2"]
    row = [0, 0.0, 0.0, 0.0, 0.0, 1.0e-3, 0.0, 0.0]
    with pytest.raises(ValueError, match="state column"):
        gc.integrate(pd.DataFrame([row], columns=columns), 1.0e-9)
    particle_seed = pd.DataFrame([[*row, 0]], columns=[*columns, "state"])
    with pytest.raises(ValueError, match="guiding-center"):
        gc.integrate(particle_seed, 1.0e-9)


def test_particle_u_reads_u0_u1_u2_of_particle_rows():
    df = pd.DataFrame(
        [[0, 1.0, 2.0, 3.0, make_state()], [1, 4.0, 5.0, 6.0, make_state()]],
        columns=["id", "u0", "u1", "u2", "state"],
    )
    assert particle_u(df).tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    with pytest.raises(ValueError, match="particle"):
        particle_u(df.assign(state=make_state(gca=True)))
    with pytest.raises(ValueError, match="state column"):
        particle_u(df.drop(columns="state"))


def test_gca_u_reads_u0_u1_of_guiding_center_rows():
    """(u_par, mu) = (u0, u1); u2 is not read, whatever it holds"""
    df = pd.DataFrame(
        [
            [0, 1.0, 2.0, 3.0, make_state(gca=True)],
            [1, 4.0, 5.0, 6.0, make_state(gca=True)],
        ],
        columns=["id", "u0", "u1", "u2", "state"],
    )
    assert gca_u(df).tolist() == [[1.0, 2.0], [4.0, 5.0]]
    with pytest.raises(ValueError, match="guiding-center"):
        gca_u(df.assign(state=make_state()))
    with pytest.raises(ValueError, match="state column"):
        gca_u(df.drop(columns="state"))


def test_is_gca_and_info_split_the_state():
    codes = np.array(
        [
            make_state(),
            make_state(gca=True),
            make_state(state.SNAPSHOT_HANDOFF),
            make_state(state.SNAPSHOT_HANDOFF, gca=True),
        ]
    )
    np.testing.assert_array_equal(is_gca(codes), [False, True, False, True])
    np.testing.assert_array_equal(
        info(codes) == state.SNAPSHOT_HANDOFF, [False, False, True, True]
    )
    assert is_gca(make_state(gca=True))
    assert info(make_state(state.FIELD_INVALID, gca=True)) == state.FIELD_INVALID
