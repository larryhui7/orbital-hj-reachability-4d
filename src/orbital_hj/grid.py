"""Grid creation utilities for HJ reachability computation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
import hj_reachability as hj

if TYPE_CHECKING:
    from orbital_hj.config import Config


def create_grid(config: Config) -> hj.Grid:
    """
    Create the computational grid for HJ reachability.

    Args:
        config: Configuration object containing grid parameters.

    Returns:
        hj.Grid object for the 4D state space.
    """
    bounds = config.grid.state_bounds
    N = config.grid.N

    # Convert bounds to jax arrays
    lo = jnp.array([b[0] for b in bounds])
    hi = jnp.array([b[1] for b in bounds])

    # Create grid with periodic_dims=None (no periodic dimensions for CWH)
    grid = hj.Grid.from_lattice_parameters_and_boundary_conditions(
        domain=hj.sets.Box(lo=lo, hi=hi),
        shape=tuple(N),
    )

    return grid


def create_grid_from_bounds(
    bounds: list[tuple[float, float]],
    N: list[int],
) -> hj.Grid:
    """
    Create grid directly from bounds and resolution.

    Args:
        bounds: List of (min, max) tuples for each dimension.
        N: Number of grid points per dimension.

    Returns:
        hj.Grid object for the state space.
    """
    lo = jnp.array([b[0] for b in bounds])
    hi = jnp.array([b[1] for b in bounds])

    grid = hj.Grid.from_lattice_parameters_and_boundary_conditions(
        domain=hj.sets.Box(lo=lo, hi=hi),
        shape=tuple(N),
    )

    return grid


def get_grid_axes(grid: hj.Grid) -> tuple:
    """
    Extract the coordinate axes from a grid.

    Args:
        grid: The HJ grid object.

    Returns:
        Tuple of 1D arrays for each dimension's coordinates.
    """
    return tuple(
        jnp.linspace(
            grid.domain.lo[i],
            grid.domain.hi[i],
            grid.shape[i],
        )
        for i in range(grid.ndim)
    )
