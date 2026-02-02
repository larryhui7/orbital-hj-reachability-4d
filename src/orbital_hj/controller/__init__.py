"""
Safety controller for BRT-based collision avoidance.

This module provides a safety filter (shield) that overrides nominal control
when the system approaches the boundary of the backward reachable tube.

The controller uses the value function V and its gradient to compute the
optimal safe control input that keeps the system outside the unsafe region.

Main Components
---------------
SafetyController
    Main controller class that wraps all functionality.
compute_gradients
    Compute numerical gradients of V on the grid.
interpolate_V_and_grad
    Interpolate V and gradients at query states.
u_star
    Compute optimal control using Hamiltonian optimization.
shield_policy
    Safety filter that blends nominal and safe control.

Example Usage
-------------
>>> from orbital_hj.controller import SafetyController
>>>
>>> # Load BRT solution
>>> controller = SafetyController.from_experiment("results/value/brt_...")
>>>
>>> # Query at runtime
>>> z = np.array([100, 200, 0.1, 0.1])  # Current state
>>> u_nominal = np.array([0.0, 0.0])     # Nominal control
>>> u_safe = controller.get_control(z, u_nominal)
>>>
>>> # Check safety status
>>> is_safe, margin = controller.check_safety(z)
"""

from orbital_hj.controller.safety_controller import (
    # Gradient computation
    compute_gradients,
    compute_gradients_upwind,
    # Interpolation
    create_interpolators,
    interpolate_V_and_grad,
    # Optimal control
    u_star,
    # Shield policy
    shield_policy,
    # Main controller class
    SafetyController,
    ControllerConfig,
)

__all__ = [
    # Gradient computation
    "compute_gradients",
    "compute_gradients_upwind",
    # Interpolation
    "create_interpolators",
    "interpolate_V_and_grad",
    # Optimal control
    "u_star",
    # Shield policy
    "shield_policy",
    # Controller class
    "SafetyController",
    "ControllerConfig",
]
