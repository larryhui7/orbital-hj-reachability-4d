"""
Backend adapters for Hamilton-Jacobi reachability solvers.

This module provides a clean abstraction layer over external HJ reachability
libraries, currently supporting the Stanford ASL hj_reachability (JAX) library.

Usage:
    from orbital_hj.backend import compute_brt_value_function, BRTConfig, BRTSolution
    
    config = BRTConfig(...)
    solution = compute_brt_value_function(config)
"""

from orbital_hj.backend.hj_jax import (
    BRTConfig,
    BRTSolution,
    GridConfig,
    DynamicsConfig,
    SolverConfig,
    compute_brt_value_function,
    check_backend_available,
    get_backend_version,
)

__all__ = [
    "BRTConfig",
    "BRTSolution",
    "GridConfig",
    "DynamicsConfig",
    "SolverConfig",
    "compute_brt_value_function",
    "check_backend_available",
    "get_backend_version",
]
