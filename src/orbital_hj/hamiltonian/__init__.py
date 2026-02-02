"""
Hamiltonian optimization for Hamilton-Jacobi reachability.

This subpackage provides analytic optimizers for the Hamiltonian in
differential games with box-bounded control and disturbance inputs.

For control-affine dynamics: z_dot = f(z) + G_u @ u + G_d @ d

The Hamiltonian is:
    H(z, p) = p^T @ f(z) + opt_u{p^T @ G_u @ u} + opt_d{p^T @ G_d @ d}

where p = ∇V is the co-state (gradient of value function).

Game Order Convention:
    We use the "safety game" convention where:
    - Controller (evader): minimizes H to keep V positive (stay safe)
    - Disturbance (pursuer): maximizes H to drive V negative (cause collision)
    
    H(z, p) = min_u max_d { p^T @ (f(z) + G_u @ u + G_d @ d) }

The optimal inputs for box constraints are bang-bang:
    u* = -u_max * sign(G_u^T @ p)   (minimizing player)
    d* = +d_max * sign(G_d^T @ p)   (maximizing player)
"""

from orbital_hj.hamiltonian.box_opt import (
    optimal_control,
    optimal_disturbance,
    hamiltonian_value,
    robust_sign,
)

__all__ = [
    "optimal_control",
    "optimal_disturbance",
    "hamiltonian_value",
    "robust_sign",
]
