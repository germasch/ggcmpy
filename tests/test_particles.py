from __future__ import annotations

import pandas as pd

from ggcmpy.tracing.common import state
from ggcmpy.tracing.integrator import (
    particles_cxx_from_pandas,
    particles_cxx_to_pandas,
)


def test_particles_cxx():
    prts_df = pd.DataFrame(
        {
            "time": [0.0, 1.0, 2.0],
            "x": [0.0, 1.0, 2.0],
            "y": [0.0, 1.0, 2.0],
            "z": [0.0, 1.0, 2.0],
            "ux": [1.0, 0.0, 0.0],
            "uy": [0.0, 1.0, 0.0],
            "uz": [0.0, 0.0, 1.0],
            "id": [0, 1, 2],
            "state": [0, int(state.FIELD_INVALID), 0],
        }
    )
    prts = particles_cxx_from_pandas(prts_df)
    assert len(prts_df) == 3
    assert repr(prts) == "particles(size=3)"
    prts_df2 = particles_cxx_to_pandas(prts)
    assert prts_df.equals(prts_df2)


def test_particles_cxx_state_roundtrip():
    prts_df = pd.DataFrame(
        {
            "time": [0.0, 1.0],
            "x": [0.0, 1.0],
            "y": [0.0, 1.0],
            "z": [0.0, 1.0],
            "ux": [1.0, 0.0],
            "uy": [0.0, 1.0],
            "uz": [0.0, 0.0],
            "id": [0, 1],
            "state": [0, int(state.OUT_OF_BOUNDS)],
        }
    )
    prts = particles_cxx_from_pandas(prts_df)
    assert prts_df.equals(particles_cxx_to_pandas(prts))


def test_particles_cxx_length_mismatch():
    import numpy as np
    import pytest

    from ggcmpy import _openggcm  # type: ignore[attr-defined]

    with pytest.raises(ValueError, match="one entry per particle"):
        _openggcm.tracing.particles(
            np.zeros(3, dtype=np.uint64),  # id: 3 entries, t has 2
            np.zeros(2),
            np.zeros((2, 3)),
            np.zeros((2, 3)),
            np.zeros(2, dtype=np.int32),
        )
