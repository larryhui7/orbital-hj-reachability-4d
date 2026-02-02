"""
Target and constraint set definitions for HJ reachability.

This subpackage provides implicit surface representations (signed distance
functions) for target sets and obstacle sets used in reachability analysis.

Available Sets:
    - KeepOutSet: Cylindrical keep-out zone in position space
    - signed_distance_keepout: Signed distance function V0(z) = ||pos|| - R

Sign Convention:
    For keep-out (avoid) sets:
        V0 < 0: Inside the unsafe region
        V0 = 0: On the boundary
        V0 > 0: Outside (safe region)
    
    The BRT captures states from which the system cannot avoid entering
    the region where V0 ≤ 0.
"""

from orbital_hj.sets.keepout import (
    KeepOutSet,
    signed_distance_keepout,
    signed_distance_keepout_batch,
    generate_V0_on_grid,
    generate_V0_on_grid_jax,
)

__all__ = [
    "KeepOutSet",
    "signed_distance_keepout",
    "signed_distance_keepout_batch",
    "generate_V0_on_grid",
    "generate_V0_on_grid_jax",
]
