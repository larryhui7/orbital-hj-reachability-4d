"""
orbital_hj: Hamilton-Jacobi reachability for 4D planar orbital-relative dynamics.

This package provides tools for computing backward reachable tubes (BRTs)
for spacecraft proximity operations using the Clohessy-Wiltshire-Hill (CWH)
linearized relative motion dynamics.

Subpackages:
    - `orbital_hj.dynamics`: Control-affine HCW dynamics (NumPy)
    - `orbital_hj.sets`: Target/obstacle set definitions (signed distance)
    - `orbital_hj.hamiltonian`: Hamiltonian optimization (box-bounded inputs)
    - `orbital_hj.problem`: High-level problem specifications
    - `orbital_hj.backend`: HJ solver adapters (JAX/hj_reachability)
    - `orbital_hj.plotting`: Visualization utilities (slices, contours)
    - `orbital_hj.controller`: Safety controller (shield policy)

Main Classes:
    - `CWHDynamics`: JAX-compatible dynamics for hj_reachability solver
    - `BRTConfig`, `BRTProblem`: Problem definition (from `orbital_hj.problem`)
    - `KeepOutSet`: Keep-out zone with signed distance (from `orbital_hj.sets`)
    - `SafetyController`: Runtime safety filter (from `orbital_hj.controller`)
"""

from orbital_hj.config import load_config, Config
from orbital_hj.dynamics_hj import CWHDynamics, create_dynamics_from_config
from orbital_hj.grid import create_grid
from orbital_hj.target import KeepOutTarget, GoalTarget
from orbital_hj.solver import solve_brt

# Legacy plotting imports (for backward compatibility)
from orbital_hj.plotting_legacy import plot_value_contours, plot_brt_slice

# Backend module (lazy import to avoid requiring JAX at import time)
from orbital_hj import backend

# Dynamics subpackage (standalone, NumPy-based)
from orbital_hj import dynamics

# Sets subpackage (target/obstacle definitions)
from orbital_hj import sets

# Hamiltonian optimization subpackage
from orbital_hj import hamiltonian

# Problem subpackage (high-level problem definitions)
from orbital_hj import problem

# New plotting subpackage
from orbital_hj import plotting

# Safety controller subpackage
from orbital_hj import controller

__version__ = "0.1.0"

__all__ = [
    # Configuration
    "load_config",
    "Config",
    # Dynamics (JAX/hj_reachability compatible)
    "CWHDynamics",
    "create_dynamics_from_config",
    # Subpackages
    "dynamics",
    "sets",
    "hamiltonian",
    "problem",
    "backend",
    "plotting",
    "controller",
    # Grid
    "create_grid",
    # Target sets (legacy interface)
    "KeepOutTarget",
    "GoalTarget",
    # Solver
    "solve_brt",
    # Legacy plotting
    "plot_value_contours",
    "plot_brt_slice",
]
