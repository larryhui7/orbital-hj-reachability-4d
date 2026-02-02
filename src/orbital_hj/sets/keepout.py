"""
Keep-out set (obstacle) definitions for orbital proximity operations.

This module defines the keep-out zone as an implicit surface using a signed
distance function. The keep-out set T is defined as a cylinder in the 4D
state space, depending only on position (x, y) and independent of velocities.

Keep-Out Set Definition:
    T = {z ∈ R⁴ : x² + y² ≤ R_KO²}

This represents a circular disk of radius R_KO centered at the origin in
the position plane, extended as a cylinder through all velocities.

Signed Distance Function:
    V0(z) = sqrt(x² + y²) - R_KO

Sign Convention (for avoid-type problems):
    V0 < 0 : Inside the keep-out zone (unsafe)
    V0 = 0 : On the boundary of the keep-out zone
    V0 > 0 : Outside the keep-out zone (safe)

The backward reachable tube (BRT) computed from this target set will capture
all initial states from which the system cannot avoid entering the keep-out
zone within the time horizon, despite best-effort control.

Example:
    >>> from orbital_hj.sets import signed_distance_keepout, KeepOutSet
    >>> 
    >>> # Single state evaluation
    >>> z = np.array([100.0, 0.0, 0.0, 0.0])  # 100m radial
    >>> R_KO = 50.0  # 50m keep-out radius
    >>> V0 = signed_distance_keepout(z, R_KO)
    >>> print(V0)  # 50.0 (outside, safe)
    >>> 
    >>> # Using the class interface
    >>> keepout = KeepOutSet(R_KO=50.0)
    >>> V0 = keepout(z)
    >>> print(keepout.is_inside(z))  # False
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


# =============================================================================
# Core signed distance functions
# =============================================================================


def signed_distance_keepout(
    z: NDArray[np.floating],
    R_KO: float,
    center: tuple[float, float] = (0.0, 0.0),
) -> float:
    """
    Compute signed distance from a single state to the keep-out boundary.

    V0(z) = sqrt((x - cx)² + (y - cy)²) - R_KO

    Args:
        z: State vector [x, y, vx, vy] of shape (4,).
        R_KO: Keep-out zone radius (m). Must be positive.
        center: Center of keep-out zone (cx, cy) in meters. Default: origin.

    Returns:
        Signed distance as a scalar float.
        Negative inside, zero on boundary, positive outside.

    Raises:
        ValueError: If z does not have shape (4,) or R_KO <= 0.

    Example:
        >>> z = np.array([30.0, 40.0, 0.0, 0.0])  # ||pos|| = 50m
        >>> signed_distance_keepout(z, R_KO=50.0)
        0.0  # on boundary
        >>> signed_distance_keepout(z, R_KO=100.0)
        -50.0  # inside (unsafe)
        >>> signed_distance_keepout(z, R_KO=25.0)
        25.0  # outside (safe)
    """
    z = np.asarray(z)
    if z.shape != (4,):
        raise ValueError(f"State z must have shape (4,), got {z.shape}")
    if R_KO <= 0:
        raise ValueError(f"R_KO must be positive, got {R_KO}")

    x, y = z[0], z[1]
    cx, cy = center

    # Euclidean distance from center in position space
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    # Signed distance: negative inside, positive outside
    return float(dist - R_KO)


def signed_distance_keepout_batch(
    z: NDArray[np.floating],
    R_KO: float,
    center: tuple[float, float] = (0.0, 0.0),
) -> NDArray[np.floating]:
    """
    Compute signed distance for a batch of states (vectorized).

    V0(z) = sqrt((x - cx)² + (y - cy)²) - R_KO

    Args:
        z: State array of shape (n, 4) or (4,) for single state.
        R_KO: Keep-out zone radius (m).
        center: Center of keep-out zone (cx, cy).

    Returns:
        Signed distance array of shape (n,) or scalar for single state.

    Example:
        >>> z_batch = np.array([
        ...     [50.0, 0.0, 0.0, 0.0],   # ||pos|| = 50m
        ...     [0.0, 0.0, 0.0, 0.0],    # ||pos|| = 0m
        ...     [100.0, 0.0, 0.0, 0.0],  # ||pos|| = 100m
        ... ])
        >>> signed_distance_keepout_batch(z_batch, R_KO=50.0)
        array([  0., -50.,  50.])
    """
    z = np.asarray(z)
    if R_KO <= 0:
        raise ValueError(f"R_KO must be positive, got {R_KO}")

    # Handle single state
    if z.ndim == 1:
        if z.shape[0] != 4:
            raise ValueError(f"State must have 4 elements, got {z.shape[0]}")
        x, y = z[0], z[1]
    else:
        if z.shape[-1] != 4:
            raise ValueError(f"Last dimension must be 4, got {z.shape[-1]}")
        x = z[..., 0]
        y = z[..., 1]

    cx, cy = center
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    return dist - R_KO


# =============================================================================
# Grid-based evaluation
# =============================================================================


def generate_V0_on_grid(
    grid_axes: tuple[NDArray[np.floating], ...],
    R_KO: float,
    center: tuple[float, float] = (0.0, 0.0),
) -> NDArray[np.floating]:
    """
    Generate the initial value function V0 on a full 4D grid.

    Creates a meshgrid from the provided axes and evaluates the signed
    distance function at every grid point.

    Args:
        grid_axes: Tuple of 4 1D arrays (x_axis, y_axis, vx_axis, vy_axis).
        R_KO: Keep-out zone radius (m).
        center: Center of keep-out zone (cx, cy).

    Returns:
        4D array of shape (Nx, Ny, Nvx, Nvy) with signed distance values.

    Example:
        >>> x = np.linspace(-100, 100, 21)
        >>> y = np.linspace(-100, 100, 21)
        >>> vx = np.linspace(-1, 1, 5)
        >>> vy = np.linspace(-1, 1, 5)
        >>> V0 = generate_V0_on_grid((x, y, vx, vy), R_KO=50.0)
        >>> V0.shape
        (21, 21, 5, 5)
    """
    if len(grid_axes) != 4:
        raise ValueError(f"Expected 4 grid axes, got {len(grid_axes)}")

    x_axis, y_axis, vx_axis, vy_axis = grid_axes

    # Create meshgrid (use 'ij' indexing for proper 4D array layout)
    X, Y, VX, VY = np.meshgrid(x_axis, y_axis, vx_axis, vy_axis, indexing="ij")

    cx, cy = center

    # Compute signed distance (only depends on X, Y)
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    V0 = dist - R_KO

    return V0


def generate_V0_on_grid_jax(
    grid: Any,
    R_KO: float,
    center: tuple[float, float] = (0.0, 0.0),
) -> Any:
    """
    Generate V0 on an hj_reachability Grid object (JAX arrays).

    This function is designed to work with the hj_reachability library's
    Grid object, returning a JAX array suitable for the solver.

    Args:
        grid: hj_reachability Grid object with .states attribute.
        R_KO: Keep-out zone radius (m).
        center: Center of keep-out zone (cx, cy).

    Returns:
        JAX array of shape grid.shape with signed distance values.

    Example:
        >>> import hj_reachability as hj
        >>> grid = hj.Grid.from_lattice_parameters_and_boundary_conditions(
        ...     domain=hj.sets.Box(lo=jnp.array([-100, -100, -1, -1]),
        ...                        hi=jnp.array([100, 100, 1, 1])),
        ...     shape=(21, 21, 5, 5)
        ... )
        >>> V0 = generate_V0_on_grid_jax(grid, R_KO=50.0)
    """
    try:
        import jax.numpy as jnp
    except ImportError as e:
        raise ImportError(
            "JAX is required for generate_V0_on_grid_jax. "
            "Install with: pip install jax jaxlib"
        ) from e

    # grid.states has shape (*grid.shape, n_dims)
    states = grid.states
    x = states[..., 0]
    y = states[..., 1]

    cx, cy = center
    dist = jnp.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    return dist - R_KO


# =============================================================================
# KeepOutSet class
# =============================================================================


@dataclass
class KeepOutSet:
    """
    Keep-out zone target set for avoid-type reachability.

    Represents a cylindrical keep-out zone in the 4D state space:
        T = {z : ||pos - center||₂ ≤ R_KO}

    The signed distance function is:
        V0(z) = ||pos - center||₂ - R_KO

    This class provides a callable interface for use with the HJ solver.

    Attributes:
        R_KO: Keep-out zone radius (m).
        center: Center position (cx, cy) in meters.

    Example:
        >>> keepout = KeepOutSet(R_KO=50.0)
        >>> 
        >>> # Evaluate at single state
        >>> z = np.array([100.0, 0.0, 0.0, 0.0])
        >>> V0 = keepout(z)  # 50.0 (outside)
        >>> 
        >>> # Use with hj_reachability grid
        >>> V0_grid = keepout.on_grid_jax(grid)
    """

    R_KO: float
    center: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        """Validate parameters."""
        if self.R_KO <= 0:
            raise ValueError(f"R_KO must be positive, got {self.R_KO}")

    def __call__(self, z: NDArray[np.floating]) -> float | NDArray[np.floating]:
        """
        Evaluate signed distance at state(s).

        Args:
            z: State array of shape (4,) or (n, 4).

        Returns:
            Signed distance (scalar or array).
        """
        z = np.asarray(z)
        if z.ndim == 1:
            return signed_distance_keepout(z, self.R_KO, self.center)
        else:
            return signed_distance_keepout_batch(z, self.R_KO, self.center)

    def signed_distance(self, z: NDArray[np.floating]) -> float | NDArray[np.floating]:
        """
        Evaluate signed distance at state(s).

        Alias for __call__.
        """
        return self(z)

    def is_inside(self, z: NDArray[np.floating]) -> bool | NDArray[np.bool_]:
        """
        Check if state(s) are inside the keep-out zone.

        Args:
            z: State array of shape (4,) or (n, 4).

        Returns:
            Boolean (single state) or boolean array.
        """
        V0 = self(z)
        return V0 < 0

    def is_outside(self, z: NDArray[np.floating]) -> bool | NDArray[np.bool_]:
        """
        Check if state(s) are outside the keep-out zone.

        Args:
            z: State array of shape (4,) or (n, 4).

        Returns:
            Boolean (single state) or boolean array.
        """
        V0 = self(z)
        return V0 > 0

    def is_on_boundary(
        self, z: NDArray[np.floating], tol: float = 1e-10
    ) -> bool | NDArray[np.bool_]:
        """
        Check if state(s) are on the keep-out boundary.

        Args:
            z: State array of shape (4,) or (n, 4).
            tol: Tolerance for boundary check.

        Returns:
            Boolean (single state) or boolean array.
        """
        V0 = self(z)
        return np.abs(V0) < tol

    def on_grid(
        self, grid_axes: tuple[NDArray[np.floating], ...]
    ) -> NDArray[np.floating]:
        """
        Generate V0 on a numpy grid.

        Args:
            grid_axes: Tuple of (x_axis, y_axis, vx_axis, vy_axis).

        Returns:
            4D array of signed distances.
        """
        return generate_V0_on_grid(grid_axes, self.R_KO, self.center)

    def on_grid_jax(self, grid: Any) -> Any:
        """
        Generate V0 on an hj_reachability Grid object.

        Args:
            grid: hj_reachability Grid object.

        Returns:
            JAX array of signed distances.
        """
        return generate_V0_on_grid_jax(grid, self.R_KO, self.center)

    def boundary_points_2d(self, n_points: int = 100) -> NDArray[np.floating]:
        """
        Generate points on the keep-out boundary in 2D position space.

        Useful for plotting the keep-out zone.

        Args:
            n_points: Number of points on the circle.

        Returns:
            Array of shape (n_points, 2) with (x, y) coordinates.
        """
        theta = np.linspace(0, 2 * np.pi, n_points)
        cx, cy = self.center
        x = cx + self.R_KO * np.cos(theta)
        y = cy + self.R_KO * np.sin(theta)
        return np.column_stack([x, y])

    @property
    def area(self) -> float:
        """Area of the keep-out zone (πR²)."""
        return np.pi * self.R_KO**2

    @property
    def circumference(self) -> float:
        """Circumference of the keep-out boundary (2πR)."""
        return 2 * np.pi * self.R_KO

    def __repr__(self) -> str:
        return f"KeepOutSet(R_KO={self.R_KO}, center={self.center})"


# =============================================================================
# Utility functions
# =============================================================================


def create_keepout_target_function(
    R_KO: float,
    center: tuple[float, float] = (0.0, 0.0),
):
    """
    Create a target function callable for use with the backend.

    This returns a function that can be passed to BRTConfig.target_function.

    Args:
        R_KO: Keep-out zone radius (m).
        center: Center position (cx, cy).

    Returns:
        Callable that takes a grid and returns signed distance array.

    Example:
        >>> target_fn = create_keepout_target_function(R_KO=50.0)
        >>> config = BRTConfig(..., target_function=target_fn)
    """
    keepout = KeepOutSet(R_KO=R_KO, center=center)

    def target_function(grid: Any) -> Any:
        return keepout.on_grid_jax(grid)

    return target_function


def multiple_keepout_union(
    z: NDArray[np.floating],
    keepouts: list[KeepOutSet],
) -> float | NDArray[np.floating]:
    """
    Compute signed distance to the union of multiple keep-out zones.

    For a union of sets, the signed distance is the minimum of individual
    signed distances (closest boundary determines the value).

    Args:
        z: State array of shape (4,) or (n, 4).
        keepouts: List of KeepOutSet objects.

    Returns:
        Signed distance to the union of all keep-out zones.

    Example:
        >>> keepouts = [
        ...     KeepOutSet(R_KO=50.0, center=(0, 0)),
        ...     KeepOutSet(R_KO=30.0, center=(100, 0)),
        ... ]
        >>> V0 = multiple_keepout_union(z, keepouts)
    """
    if not keepouts:
        raise ValueError("At least one KeepOutSet is required")

    distances = [k(z) for k in keepouts]
    return np.minimum.reduce(distances)
