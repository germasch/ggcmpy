from __future__ import annotations

import numpy as np
import pandas as pd

from ggcmpy.tracing.boris_push import boris_push_python
from ggcmpy.tracing.common import state


class wall_fields:
    """Uniform B along z, NaN for x > 1, as fields are outside their grid."""

    def B(self, r):
        if np.asarray(r, dtype=float)[0] > 1.0:
            return np.full(3, np.nan)
        return np.array([0.0, 0.0, 1.0e-6])

    def E(self, r):
        if np.asarray(r, dtype=float)[0] > 1.0:
            return np.full(3, np.nan)
        return np.zeros(3)


def test_boris_python_stops_at_nan_field():
    prts_df = pd.DataFrame(
        {
            "time": [0.0],
            "x": [0.0],
            "y": [0.0],
            "z": [0.0],
            "ux": [1.0],
            "uy": [0.0],
            "uz": [0.0],
            "id": [0],
        }
    )
    pusher = boris_push_python(wall_fields())

    # Without the finiteness check this loop would never end: time becomes NaN
    # and t_final is never reached.
    out, _ = pusher.push(prts_df, t_final=1e6, max_steps=1000, dt_max=1e-3)

    assert np.all(np.isfinite(out[["x", "y", "z", "ux", "uy", "uz"]].to_numpy()))
    assert out["time"].to_numpy(dtype=float)[0] < 1e6
    assert out["x"].to_numpy(dtype=float)[0] <= 1.0
    assert out["state"].to_numpy()[0] == state.FIELD_INVALID
