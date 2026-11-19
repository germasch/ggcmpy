"""
state.py

State codes of test particles, shared by the Boris pushers and the guiding-center
integrator. The C++ state_type (planned) uses the same values.
"""

from __future__ import annotations

from enum import IntEnum


class gc_state(IntEnum):
    """State of a particle after integration."""

    VALID = 0  # GCA holds, the particle is within the field data
    FIELD_INVALID = (
        1  # B, E or JB is not finite: left the domain, or inside the inner sphere
    )
    GCA_VIOLATED = 2  # |E_perp| >= c B, |dX/dt| >= c, or rho / L >= eps_max
    SOLVER_FAILED = 3  # the ODE solver failed
