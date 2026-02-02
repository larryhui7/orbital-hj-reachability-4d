"""Target and constraint set definitions for reachability analysis."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp

if TYPE_CHECKING:
    from jax import Array
    import hj_reachability as hj


def keep_out_set(
    grid: hj.Grid,
    R_KO: float,
    center: tuple[float, float] = (0.0, 0.0),
) -> Array:
    """
    Create a keep-out zone (obstacle) in position space.

    The keep-out set is a cylinder in the 4D state space, defined by
    position only (velocity can be anything).

    For a keep-out zone, we use the signed distance convention:
        - Negative inside (unsafe)
        - Positive outside (safe)

    This means the BRT will capture states from which the system
    cannot avoid entering the keep-out zone.

    Args:
        grid: The computational grid.
        R_KO: Keep-out zone radius (m).
        center: Center of the keep-out zone in (x, y) coordinates.

    Returns:
        Signed distance function on the grid.
    """
    # Get grid coordinate arrays
    # grid.states has shape (N_x, N_y, N_vx, N_vy, 4)
    states = grid.states

    # Extract position coordinates
    x = states[..., 0]  # radial position
    y = states[..., 1]  # along-track position

    # Compute distance from center
    dist = jnp.sqrt((x - center[0])**2 + (y - center[1])**2)

    # Signed distance: negative inside, positive outside
    # For a keep-out zone, we want to find states that ENTER this region
    # So the "target" for the BRT is the unsafe region (negative values)
    return dist - R_KO


def goal_set(
    grid: hj.Grid,
    R_goal: float,
    center: tuple[float, float] = (0.0, 0.0),
) -> Array:
    """
    Create a goal region in position space.

    For a goal set, we use the opposite convention:
        - Negative inside (goal reached)
        - Positive outside (goal not yet reached)

    The BRT will capture states from which the system can reach the goal.

    Args:
        grid: The computational grid.
        R_goal: Goal region radius (m).
        center: Center of the goal region in (x, y) coordinates.

    Returns:
        Signed distance function on the grid.
    """
    states = grid.states
    x = states[..., 0]
    y = states[..., 1]

    dist = jnp.sqrt((x - center[0])**2 + (y - center[1])**2)

    # For goal: negative inside (target reached)
    return dist - R_goal


class KeepOutTarget:
    """Keep-out zone target set for avoid-type reachability."""

    def __init__(self, R_KO: float, center: tuple[float, float] = (0.0, 0.0)) -> None:
        """
        Initialize keep-out target.

        Args:
            R_KO: Keep-out radius (m).
            center: Center position (x, y) in meters.
        """
        self.R_KO = R_KO
        self.center = center

    def __call__(self, grid: hj.Grid) -> Array:
        """Compute the signed distance function on the grid."""
        return keep_out_set(grid, self.R_KO, self.center)

    def __repr__(self) -> str:
        return f"KeepOutTarget(R_KO={self.R_KO}, center={self.center})"


class GoalTarget:
    """Goal region target set for reach-type reachability."""

    def __init__(self, R_goal: float, center: tuple[float, float] = (0.0, 0.0)) -> None:
        """
        Initialize goal target.

        Args:
            R_goal: Goal radius (m).
            center: Center position (x, y) in meters.
        """
        self.R_goal = R_goal
        self.center = center

    def __call__(self, grid: hj.Grid) -> Array:
        """Compute the signed distance function on the grid."""
        return goal_set(grid, self.R_goal, self.center)

    def __repr__(self) -> str:
        return f"GoalTarget(R_goal={self.R_goal}, center={self.center})"


def create_target_from_config(
    target_type: str,
    R_KO: float,
    center: tuple[float, float] = (0.0, 0.0),
) -> KeepOutTarget | GoalTarget:
    """
    Factory function to create target from configuration.

    Args:
        target_type: 'keep_out' or 'goal'.
        R_KO: Radius parameter (keep-out or goal radius).
        center: Center position.

    Returns:
        Appropriate target object.

    Raises:
        ValueError: If target_type is not recognized.
    """
    if target_type == "keep_out":
        return KeepOutTarget(R_KO, center)
    elif target_type == "goal":
        return GoalTarget(R_KO, center)
    else:
        raise ValueError(f"Unknown target type: {target_type}. Use 'keep_out' or 'goal'.")
