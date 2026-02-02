"""
Reachability problem definitions for orbital proximity operations.

This subpackage provides high-level problem specifications that combine
dynamics, target sets, and solver configuration into complete problem
definitions ready for computation.

Available Problems:
    - BRTCollisionAvoidance: Backward reachable tube for keep-out zone avoidance
"""

from orbital_hj.problem.brt_collision_avoidance import (
    BRTConfig,
    BRTProblem,
    OrbitParams,
    GridParams,
    TimeParams,
    ControlParams,
    build_problem,
    build_problem_from_yaml,
)

__all__ = [
    "BRTConfig",
    "BRTProblem",
    "OrbitParams",
    "GridParams",
    "TimeParams",
    "ControlParams",
    "build_problem",
    "build_problem_from_yaml",
]
