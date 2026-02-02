"""
Dynamics models for orbital HJ reachability.

This subpackage provides dynamics implementations in control-affine form:
    z_dot = f(z) + G_u @ u + G_d @ d

where:
    z: state vector
    f(z): drift dynamics (open-loop)
    G_u: control Jacobian (input matrix)
    G_d: disturbance Jacobian
    u: control input
    d: disturbance input

Available Models:
    - HCWPlanar4D: 4D planar Hill-Clohessy-Wiltshire relative motion
"""

from orbital_hj.dynamics.hcw_planar_4d import (
    HCWPlanar4D,
    HCWPlanar4DState,
    drift,
    control_jacobian,
    disturbance_jacobian,
    dynamics,
    linearization_matrix,
)

from orbital_hj.dynamics.bounds import (
    ControlBounds,
    DisturbanceBounds,
    BoxBounds2D,
)

__all__ = [
    # Main dynamics class
    "HCWPlanar4D",
    "HCWPlanar4DState",
    # Functional interface
    "drift",
    "control_jacobian",
    "disturbance_jacobian",
    "dynamics",
    "linearization_matrix",
    # Bounds
    "ControlBounds",
    "DisturbanceBounds",
    "BoxBounds2D",
]
