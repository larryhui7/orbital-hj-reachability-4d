"""
Value function slicing utilities.

This module provides functions for extracting 2D slices from higher-dimensional
value functions, which is essential for visualizing 4D reachability results.

The slicing convention follows the standard grid ordering where the first
dimension corresponds to the first state variable (x), etc.

Functions
---------
slice_value_function
    Extract a 2D slice from an N-dimensional value function.
get_slice_indices
    Find nearest grid indices for fixed dimension values.
interpolate_slice
    Extract a slice with linear interpolation (more accurate).

Notes
-----
Grid axis ordering convention:
    - Dimension 0: x (radial position, meters)
    - Dimension 1: y (along-track position, meters)
    - Dimension 2: vx (radial velocity, m/s)
    - Dimension 3: vy (along-track velocity, m/s)
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


# Dimension labels for 4D orbital dynamics
DIM_LABELS = {
    0: ("x", "m"),
    1: ("y", "m"),
    2: ("v_x", "m/s"),
    3: ("v_y", "m/s"),
}


def get_axis_label(dim: int, include_units: bool = True) -> str:
    """
    Get axis label for a dimension.

    Parameters
    ----------
    dim : int
        Dimension index (0-3).
    include_units : bool
        Whether to include units in parentheses.

    Returns
    -------
    str
        Axis label like "x (m)" or just "x".
    """
    if dim not in DIM_LABELS:
        return f"dim_{dim}"

    name, units = DIM_LABELS[dim]
    if include_units:
        return f"${name}$ ({units})"
    return f"${name}$"


def get_slice_indices(
    grid_axes: tuple[NDArray[np.floating], ...],
    fixed_dims: dict[int, float],
) -> dict[int, int]:
    """
    Find nearest grid indices for fixed dimension values.

    Parameters
    ----------
    grid_axes : tuple of ndarray
        1D arrays of grid coordinates for each dimension.
    fixed_dims : dict
        Mapping from dimension index to desired value.
        Example: {2: 0.0, 3: 0.0} fixes vx=0 and vy=0.

    Returns
    -------
    dict
        Mapping from dimension index to nearest grid index.

    Examples
    --------
    >>> axes = (np.linspace(-10, 10, 21), np.linspace(-5, 5, 11))
    >>> get_slice_indices(axes, {0: 2.5})
    {0: 13}  # Index of value closest to 2.5
    """
    indices = {}
    for dim, value in fixed_dims.items():
        if dim < 0 or dim >= len(grid_axes):
            raise ValueError(f"Invalid dimension {dim}, grid has {len(grid_axes)} dims")

        axis = grid_axes[dim]
        idx = int(np.argmin(np.abs(axis - value)))
        indices[dim] = idx

    return indices


def slice_value_function(
    V: NDArray[np.floating],
    grid_axes: tuple[NDArray[np.floating], ...],
    fixed_dims: dict[int, float],
) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
    """
    Extract a 2D slice from an N-dimensional value function.

    This function takes an N-dimensional value function and returns a 2D slice
    by fixing (N-2) dimensions to specified values. The remaining two dimensions
    become the X and Y coordinates of the 2D slice.

    Parameters
    ----------
    V : ndarray
        N-dimensional value function array.
    grid_axes : tuple of ndarray
        1D arrays of grid coordinates for each dimension.
        For 4D: (x_axis, y_axis, vx_axis, vy_axis).
    fixed_dims : dict
        Mapping from dimension index to fixed value.
        Must specify exactly (N-2) dimensions.
        Example: {2: 0.0, 3: 0.0} fixes vx=0, vy=0 for a 4D grid.

    Returns
    -------
    X : ndarray
        2D meshgrid of first free dimension coordinates.
    Y : ndarray
        2D meshgrid of second free dimension coordinates.
    V2d : ndarray
        2D slice of value function.

    Raises
    ------
    ValueError
        If wrong number of dimensions fixed or invalid indices.

    Examples
    --------
    >>> # 4D value function: V[x, y, vx, vy]
    >>> V = np.random.randn(45, 45, 25, 25)
    >>> x_axis = np.linspace(-500, 500, 45)
    >>> y_axis = np.linspace(-500, 500, 45)
    >>> vx_axis = np.linspace(-2, 2, 25)
    >>> vy_axis = np.linspace(-2, 2, 25)
    >>> grid_axes = (x_axis, y_axis, vx_axis, vy_axis)
    >>>
    >>> # Slice at vx=0, vy=0 to get x-y plane
    >>> X, Y, V2d = slice_value_function(V, grid_axes, {2: 0.0, 3: 0.0})
    >>> X.shape  # (45, 45)
    >>> V2d.shape  # (45, 45)
    """
    ndim = V.ndim
    n_fixed = len(fixed_dims)
    n_free = ndim - n_fixed

    if n_free != 2:
        raise ValueError(
            f"Must fix exactly {ndim - 2} dimensions for 2D slice, "
            f"got {n_fixed} fixed dimensions"
        )

    if len(grid_axes) != ndim:
        raise ValueError(
            f"Grid axes length ({len(grid_axes)}) must match V dimensions ({ndim})"
        )

    # Get indices for fixed dimensions
    indices = get_slice_indices(grid_axes, fixed_dims)

    # Build slice tuple
    slice_tuple: list[int | slice] = [slice(None)] * ndim
    for dim, idx in indices.items():
        slice_tuple[dim] = idx

    # Extract 2D slice
    V2d = V[tuple(slice_tuple)]

    # Identify free dimensions (in order)
    free_dims = sorted(set(range(ndim)) - set(fixed_dims.keys()))
    dim1, dim2 = free_dims

    # Get coordinate vectors for free dimensions
    coord1 = grid_axes[dim1]
    coord2 = grid_axes[dim2]

    # Create meshgrid (note: indexing='ij' for matrix convention)
    X, Y = np.meshgrid(coord1, coord2, indexing="ij")

    return X, Y, V2d


def interpolate_slice(
    V: NDArray[np.floating],
    grid_axes: tuple[NDArray[np.floating], ...],
    fixed_dims: dict[int, float],
    method: str = "linear",
) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
    """
    Extract a 2D slice with interpolation for exact fixed values.

    Unlike `slice_value_function` which snaps to nearest grid points,
    this function uses interpolation for more accurate slices at
    arbitrary fixed values.

    Parameters
    ----------
    V : ndarray
        N-dimensional value function array.
    grid_axes : tuple of ndarray
        1D arrays of grid coordinates for each dimension.
    fixed_dims : dict
        Mapping from dimension index to fixed value.
    method : str
        Interpolation method: 'linear' or 'nearest'.

    Returns
    -------
    X : ndarray
        2D meshgrid of first free dimension coordinates.
    Y : ndarray
        2D meshgrid of second free dimension coordinates.
    V2d : ndarray
        2D interpolated slice of value function.

    Notes
    -----
    This uses scipy.interpolate.RegularGridInterpolator for efficiency
    on regular grids. For very large grids, consider using the simpler
    `slice_value_function` with nearest-neighbor indexing.
    """
    from scipy.interpolate import RegularGridInterpolator

    ndim = V.ndim
    n_fixed = len(fixed_dims)
    n_free = ndim - n_fixed

    if n_free != 2:
        raise ValueError(
            f"Must fix exactly {ndim - 2} dimensions for 2D slice, "
            f"got {n_fixed} fixed dimensions"
        )

    # Identify free dimensions
    free_dims = sorted(set(range(ndim)) - set(fixed_dims.keys()))
    dim1, dim2 = free_dims

    # Get coordinate vectors for free dimensions
    coord1 = grid_axes[dim1]
    coord2 = grid_axes[dim2]

    # Create interpolator
    interpolator = RegularGridInterpolator(
        grid_axes,
        V,
        method=method,
        bounds_error=False,
        fill_value=np.nan,
    )

    # Create query points
    X, Y = np.meshgrid(coord1, coord2, indexing="ij")
    query_shape = X.shape
    n_points = X.size

    # Build query array with all coordinates
    query = np.zeros((n_points, ndim))

    # Fill in free dimension coordinates
    query[:, dim1] = X.ravel()
    query[:, dim2] = Y.ravel()

    # Fill in fixed dimension values
    for dim, value in fixed_dims.items():
        query[:, dim] = value

    # Interpolate
    V2d = interpolator(query).reshape(query_shape)

    return X, Y, V2d


def get_slice_info(
    grid_axes: tuple[NDArray[np.floating], ...],
    fixed_dims: dict[int, float],
) -> dict[str, Any]:
    """
    Get information about a slice for plotting labels.

    Parameters
    ----------
    grid_axes : tuple of ndarray
        1D arrays of grid coordinates for each dimension.
    fixed_dims : dict
        Mapping from dimension index to fixed value.

    Returns
    -------
    dict
        Dictionary with:
        - 'free_dims': tuple of free dimension indices
        - 'xlabel': label for x-axis
        - 'ylabel': label for y-axis
        - 'title_suffix': string describing fixed values
        - 'actual_fixed': dict of actual (snapped) fixed values
    """
    ndim = len(grid_axes)
    free_dims = tuple(sorted(set(range(ndim)) - set(fixed_dims.keys())))

    if len(free_dims) != 2:
        raise ValueError(f"Expected 2 free dims, got {len(free_dims)}")

    # Get actual fixed values (snapped to grid)
    indices = get_slice_indices(grid_axes, fixed_dims)
    actual_fixed = {dim: float(grid_axes[dim][idx]) for dim, idx in indices.items()}

    # Build title suffix
    fixed_parts = []
    for dim in sorted(fixed_dims.keys()):
        name, units = DIM_LABELS.get(dim, (f"dim{dim}", ""))
        actual = actual_fixed[dim]
        fixed_parts.append(f"${name}$={actual:.2g} {units}")
    title_suffix = ", ".join(fixed_parts)

    return {
        "free_dims": free_dims,
        "xlabel": get_axis_label(free_dims[0]),
        "ylabel": get_axis_label(free_dims[1]),
        "title_suffix": title_suffix,
        "actual_fixed": actual_fixed,
    }
