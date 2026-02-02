"""
Safety controller implementation for BRT-based collision avoidance.

This module implements a safety filter (also called a "shield") that uses
the precomputed backward reachable tube (BRT) value function to ensure
the spacecraft stays safe during proximity operations.

Theory
------
The value function V(t, z) from HJ reachability analysis encodes:
- V(t, z) < 0: State z is INSIDE the BRT (unsafe - collision unavoidable)
- V(t, z) = 0: State z is ON the BRT boundary
- V(t, z) > 0: State z is OUTSIDE the BRT (safe with proper control)

The optimal safe control is derived from the gradient of V:
    u* = argmin_u [∇V · (f(z) + G_u · u)]

For box-bounded controls with control-affine dynamics, this has a
closed-form solution (bang-bang control aligned with gradient).

Gradient Computation
--------------------
This module uses CENTRAL differences for gradient computation:
    ∂V/∂x_i ≈ (V[..., i+1, ...] - V[..., i-1, ...]) / (2 * dx_i)

**Limitation**: Central differences are second-order accurate but can
produce oscillations near discontinuities in V. For production use,
consider upwind differences aligned with the flow direction, or use
the solver's built-in gradient computation if available.

Safety Margin
-------------
The shield activates when V(z) < margin (default: 50m in signed distance).
This provides a buffer before reaching the actual BRT boundary (V=0).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import RegularGridInterpolator
import yaml

logger = logging.getLogger(__name__)


# =============================================================================
# Gradient computation
# =============================================================================


def compute_gradients(
    V: NDArray[np.floating],
    grid_axes: tuple[NDArray[np.floating], ...],
    method: Literal["central", "forward", "backward"] = "central",
) -> tuple[NDArray[np.floating], ...]:
    """
    Compute numerical gradients of V on the grid.
    
    Uses finite differences to approximate ∂V/∂x_i for each dimension.
    
    Parameters
    ----------
    V : ndarray
        Value function on the grid, shape (N0, N1, ..., Nd).
    grid_axes : tuple of ndarray
        1D coordinate arrays for each dimension.
    method : str
        Difference method:
        - "central": (V[i+1] - V[i-1]) / (2*dx), second-order accurate
        - "forward": (V[i+1] - V[i]) / dx, first-order
        - "backward": (V[i] - V[i-1]) / dx, first-order
    
    Returns
    -------
    gradients : tuple of ndarray
        Tuple of gradient arrays (∂V/∂x0, ∂V/∂x1, ...), each same shape as V.
    
    Notes
    -----
    **Limitation of central differences**: While second-order accurate for
    smooth functions, central differences can produce spurious oscillations
    near discontinuities or kinks in V. For HJ reachability value functions,
    which may have kinks at the BRT boundary, upwind differences (aligned
    with the characteristic direction) are more appropriate but require
    knowledge of the local flow direction.
    
    For real-time control applications, consider:
    1. Using the solver's built-in gradient computation if available
    2. Pre-smoothing V with a small amount of artificial viscosity
    3. Using upwind differences based on the sign of the drift term
    
    Examples
    --------
    >>> V = np.random.randn(10, 10, 10, 10)
    >>> axes = tuple(np.linspace(0, 1, n) for n in V.shape)
    >>> grad_V = compute_gradients(V, axes)
    >>> len(grad_V)  # 4 gradients for 4D
    4
    """
    ndim = V.ndim
    if len(grid_axes) != ndim:
        raise ValueError(f"Grid axes count ({len(grid_axes)}) must match V dims ({ndim})")
    
    gradients = []
    
    for dim in range(ndim):
        axis = grid_axes[dim]
        dx = axis[1] - axis[0]  # Assume uniform spacing
        
        if method == "central":
            # Central difference: (V[i+1] - V[i-1]) / (2*dx)
            grad = np.gradient(V, dx, axis=dim)
        elif method == "forward":
            # Forward difference
            grad = np.zeros_like(V)
            slices_fwd = [slice(None)] * ndim
            slices_cur = [slice(None)] * ndim
            slices_fwd[dim] = slice(1, None)
            slices_cur[dim] = slice(None, -1)
            grad[tuple(slices_cur)] = (V[tuple(slices_fwd)] - V[tuple(slices_cur)]) / dx
            # Handle boundary (use backward at last point)
            slices_last = [slice(None)] * ndim
            slices_last[dim] = -1
            slices_prev = [slice(None)] * ndim
            slices_prev[dim] = -2
            grad[tuple(slices_last)] = (V[tuple(slices_last)] - V[tuple(slices_prev)]) / dx
        elif method == "backward":
            # Backward difference
            grad = np.zeros_like(V)
            slices_cur = [slice(None)] * ndim
            slices_bwd = [slice(None)] * ndim
            slices_cur[dim] = slice(1, None)
            slices_bwd[dim] = slice(None, -1)
            grad[tuple(slices_cur)] = (V[tuple(slices_cur)] - V[tuple(slices_bwd)]) / dx
            # Handle boundary
            slices_first = [slice(None)] * ndim
            slices_first[dim] = 0
            slices_next = [slice(None)] * ndim
            slices_next[dim] = 1
            grad[tuple(slices_first)] = (V[tuple(slices_next)] - V[tuple(slices_first)]) / dx
        else:
            raise ValueError(f"Unknown method: {method}")
        
        gradients.append(grad)
    
    return tuple(gradients)


def compute_gradients_upwind(
    V: NDArray[np.floating],
    grid_axes: tuple[NDArray[np.floating], ...],
    drift: NDArray[np.floating] | None = None,
) -> tuple[NDArray[np.floating], ...]:
    """
    Compute gradients using upwind differences (flow-aligned).
    
    For HJ equations, upwind differencing chooses the difference direction
    based on the sign of the characteristic speed (drift term).
    
    Parameters
    ----------
    V : ndarray
        Value function on the grid.
    grid_axes : tuple of ndarray
        1D coordinate arrays for each dimension.
    drift : ndarray, optional
        Drift velocity field, shape (ndim, N0, N1, ...). If None, uses
        central differences everywhere.
    
    Returns
    -------
    gradients : tuple of ndarray
        Gradient arrays for each dimension.
    
    Notes
    -----
    Upwind differencing:
    - If drift[dim] > 0: use backward difference (info flows from left)
    - If drift[dim] < 0: use forward difference (info flows from right)
    - If drift[dim] ≈ 0: use central difference
    """
    if drift is None:
        return compute_gradients(V, grid_axes, method="central")
    
    ndim = V.ndim
    gradients = []
    
    # Compute all three difference types
    grad_central = compute_gradients(V, grid_axes, method="central")
    grad_forward = compute_gradients(V, grid_axes, method="forward")
    grad_backward = compute_gradients(V, grid_axes, method="backward")
    
    for dim in range(ndim):
        drift_dim = drift[dim]
        
        # Choose based on sign of drift
        grad = np.where(
            drift_dim > 0,
            grad_backward[dim],  # Info from left
            np.where(
                drift_dim < 0,
                grad_forward[dim],  # Info from right
                grad_central[dim],  # Centered
            ),
        )
        gradients.append(grad)
    
    return tuple(gradients)


# =============================================================================
# Interpolation
# =============================================================================


def create_interpolators(
    V: NDArray[np.floating],
    grad_V: tuple[NDArray[np.floating], ...],
    grid_axes: tuple[NDArray[np.floating], ...],
    method: str = "linear",
    bounds_error: bool = False,
    fill_value: float | None = None,
) -> tuple[RegularGridInterpolator, tuple[RegularGridInterpolator, ...]]:
    """
    Create interpolator objects for V and its gradients.
    
    Parameters
    ----------
    V : ndarray
        Value function on the grid.
    grad_V : tuple of ndarray
        Gradient arrays from compute_gradients.
    grid_axes : tuple of ndarray
        1D coordinate arrays.
    method : str
        Interpolation method ("linear", "nearest", etc.).
    bounds_error : bool
        Whether to raise error for out-of-bounds queries.
    fill_value : float, optional
        Value for out-of-bounds queries if bounds_error=False.
    
    Returns
    -------
    V_interp : RegularGridInterpolator
        Interpolator for value function.
    grad_interps : tuple of RegularGridInterpolator
        Interpolators for each gradient component.
    """
    V_interp = RegularGridInterpolator(
        grid_axes, V,
        method=method,
        bounds_error=bounds_error,
        fill_value=fill_value,
    )
    
    grad_interps = tuple(
        RegularGridInterpolator(
            grid_axes, g,
            method=method,
            bounds_error=bounds_error,
            fill_value=0.0 if fill_value is None else fill_value,
        )
        for g in grad_V
    )
    
    return V_interp, grad_interps


def interpolate_V_and_grad(
    z_query: NDArray[np.floating],
    V: NDArray[np.floating],
    grad_V: tuple[NDArray[np.floating], ...],
    grid_axes: tuple[NDArray[np.floating], ...],
    method: str = "linear",
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """
    Interpolate V and its gradient at query states.
    
    Uses multilinear interpolation (scipy RegularGridInterpolator) for
    smooth approximation between grid points.
    
    Parameters
    ----------
    z_query : ndarray
        Query states, shape (n_queries, ndim) or (ndim,) for single query.
    V : ndarray
        Value function on the grid.
    grad_V : tuple of ndarray
        Gradient arrays from compute_gradients.
    grid_axes : tuple of ndarray
        1D coordinate arrays for each dimension.
    method : str
        Interpolation method ("linear" for multilinear, "nearest", etc.).
    
    Returns
    -------
    V_query : ndarray
        Interpolated value function at query points, shape (n_queries,).
    grad_query : ndarray
        Interpolated gradient at query points, shape (n_queries, ndim).
    
    Examples
    --------
    >>> z = np.array([[0.5, 0.5, 0.0, 0.0]])  # Single query
    >>> V_val, grad_val = interpolate_V_and_grad(z, V, grad_V, grid_axes)
    >>> V_val.shape  # (1,)
    >>> grad_val.shape  # (1, 4)
    """
    # Handle single query
    z_query = np.atleast_2d(z_query)
    n_queries = z_query.shape[0]
    ndim = z_query.shape[1]
    
    # Create interpolators
    V_interp, grad_interps = create_interpolators(
        V, grad_V, grid_axes,
        method=method,
        bounds_error=False,
        fill_value=np.nan,
    )
    
    # Interpolate V
    V_query = V_interp(z_query)
    
    # Interpolate gradients
    grad_query = np.zeros((n_queries, ndim))
    for i, g_interp in enumerate(grad_interps):
        grad_query[:, i] = g_interp(z_query)
    
    return V_query, grad_query


# =============================================================================
# Optimal control computation
# =============================================================================


def u_star(
    grad_V: NDArray[np.floating],
    u_max: float,
    G_u: NDArray[np.floating] | None = None,
    tol: float = 1e-12,
) -> NDArray[np.floating]:
    """
    Compute optimal safe control using Hamiltonian optimization.
    
    For control-affine dynamics z_dot = f(z) + G_u @ u, the optimal control
    that MINIMIZES the Hamiltonian (safety game) is:
    
        u* = -u_max * sign(G_u.T @ ∇V)
    
    This pushes the state in the direction that decreases V most rapidly,
    i.e., away from the unsafe region.
    
    Parameters
    ----------
    grad_V : ndarray
        Gradient of value function at query point(s), shape (ndim,) or (n, ndim).
    u_max : float
        Maximum control magnitude (same for all components).
    G_u : ndarray, optional
        Control Jacobian, shape (ndim, n_controls). If None, uses default
        for 4D orbital dynamics: [[0,0], [0,0], [1,0], [0,1]].
    tol : float
        Tolerance for near-zero gradient components.
    
    Returns
    -------
    u : ndarray
        Optimal control input, shape (n_controls,) or (n, n_controls).
    
    Notes
    -----
    This is consistent with the Hamiltonian convention in our solver:
    - Controller MINIMIZES H (tries to decrease V, stay safe)
    - Disturbance MAXIMIZES H (tries to increase V toward collision)
    
    The sign convention gives:
    - If ∂V/∂vx > 0: apply u_x = -u_max (decrease vx to decrease V)
    - If ∂V/∂vx < 0: apply u_x = +u_max (increase vx to decrease V)
    """
    # Default control Jacobian for 4D orbital dynamics
    # Control affects vx_dot and vy_dot (dims 2 and 3)
    if G_u is None:
        G_u = np.array([
            [0.0, 0.0],  # x_dot
            [0.0, 0.0],  # y_dot
            [1.0, 0.0],  # vx_dot
            [0.0, 1.0],  # vy_dot
        ])
    
    grad_V = np.atleast_2d(grad_V)
    n_queries = grad_V.shape[0]
    n_controls = G_u.shape[1]
    
    # Compute p^T @ G_u for each query
    # This gives the sensitivity of Hamiltonian to each control component
    sensitivity = grad_V @ G_u  # Shape (n_queries, n_controls)
    
    # Optimal control: -u_max * sign(sensitivity)
    # Use robust sign function for numerical stability
    def robust_sign(x: NDArray) -> NDArray:
        return np.where(np.abs(x) < tol, 0.0, np.sign(x))
    
    u = -u_max * robust_sign(sensitivity)
    
    # Return 1D if single query
    if n_queries == 1:
        u = u.squeeze(0)
    
    return u


# =============================================================================
# Shield policy
# =============================================================================


def shield_policy(
    z_query: NDArray[np.floating],
    u_nominal: NDArray[np.floating],
    V_query: float | NDArray[np.floating],
    grad_V_query: NDArray[np.floating],
    u_max: float,
    margin: float = 50.0,
    blend_width: float = 10.0,
    G_u: NDArray[np.floating] | None = None,
) -> tuple[NDArray[np.floating], dict[str, Any]]:
    """
    Safety shield policy that overrides control when approaching BRT.
    
    The shield applies a "soft" blending between nominal and safe control
    as the state approaches the BRT boundary:
    
    - V > margin + blend_width: Use u_nominal (fully nominal)
    - V < margin: Use u_star (fully safe)
    - margin <= V <= margin + blend_width: Blend between them
    
    Parameters
    ----------
    z_query : ndarray
        Current state, shape (ndim,).
    u_nominal : ndarray
        Nominal control input, shape (n_controls,).
    V_query : float
        Value function at current state.
    grad_V_query : ndarray
        Gradient of V at current state, shape (ndim,).
    u_max : float
        Maximum control magnitude.
    margin : float
        Safety margin (m). Shield activates when V < margin.
    blend_width : float
        Width of blending region (m).
    G_u : ndarray, optional
        Control Jacobian.
    
    Returns
    -------
    u_output : ndarray
        Output control (possibly blended), shape (n_controls,).
    info : dict
        Dictionary with:
        - "mode": "nominal", "safe", or "blend"
        - "V": value function at query
        - "blend_factor": 0 (nominal) to 1 (safe)
        - "u_safe": the safe control
    
    Examples
    --------
    >>> u, info = shield_policy(z, u_nom, V, grad_V, u_max=0.01, margin=50)
    >>> if info["mode"] == "safe":
    ...     print("Shield active!")
    """
    V = float(V_query)
    
    # Compute safe control
    u_safe = u_star(grad_V_query, u_max, G_u)
    
    # Determine blend factor
    if V >= margin + blend_width:
        # Fully nominal
        blend_factor = 0.0
        mode = "nominal"
        u_output = u_nominal.copy()
    elif V <= margin:
        # Fully safe
        blend_factor = 1.0
        mode = "safe"
        u_output = u_safe.copy()
    else:
        # Blend region
        # Linear interpolation: blend = 1 at V=margin, blend = 0 at V=margin+blend_width
        blend_factor = (margin + blend_width - V) / blend_width
        mode = "blend"
        u_output = (1 - blend_factor) * u_nominal + blend_factor * u_safe
    
    info = {
        "mode": mode,
        "V": V,
        "blend_factor": blend_factor,
        "u_safe": u_safe,
        "margin": margin,
    }
    
    return u_output, info


# =============================================================================
# Controller configuration
# =============================================================================


@dataclass
class ControllerConfig:
    """Configuration for the safety controller."""
    
    # Control bounds
    u_max: float = 0.01  # m/s²
    
    # Safety margin (in signed distance units, meters)
    margin: float = 50.0
    
    # Blending width for soft transition
    blend_width: float = 10.0
    
    # Gradient computation method
    gradient_method: Literal["central", "forward", "backward"] = "central"
    
    # Interpolation method
    interp_method: str = "linear"
    
    # Control Jacobian (None = use default for 4D orbital)
    G_u: NDArray[np.floating] | None = None
    
    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ControllerConfig":
        """Create config from dictionary."""
        return cls(
            u_max=d.get("u_max", 0.01),
            margin=d.get("margin", 50.0),
            blend_width=d.get("blend_width", 10.0),
            gradient_method=d.get("gradient_method", "central"),
            interp_method=d.get("interp_method", "linear"),
        )


# =============================================================================
# Main controller class
# =============================================================================


@dataclass
class SafetyController:
    """
    Safety controller for BRT-based collision avoidance.
    
    This class wraps the value function, gradients, and interpolators
    to provide a simple interface for runtime control queries.
    
    Attributes
    ----------
    V : ndarray
        Value function on the grid.
    grad_V : tuple of ndarray
        Gradient arrays.
    grid_axes : tuple of ndarray
        Grid coordinate arrays.
    config : ControllerConfig
        Controller configuration.
    V_interp : RegularGridInterpolator
        Value function interpolator.
    grad_interps : tuple of RegularGridInterpolator
        Gradient interpolators.
    
    Examples
    --------
    >>> controller = SafetyController.from_experiment("results/value/brt_...")
    >>> z = np.array([100, 200, 0.1, 0.1])
    >>> u_nom = np.array([0.0, 0.0])
    >>> u, info = controller.get_control(z, u_nom)
    """
    
    V: NDArray[np.floating]
    grad_V: tuple[NDArray[np.floating], ...]
    grid_axes: tuple[NDArray[np.floating], ...]
    config: ControllerConfig
    
    # Interpolators (created in __post_init__)
    V_interp: RegularGridInterpolator = field(init=False, repr=False)
    grad_interps: tuple[RegularGridInterpolator, ...] = field(init=False, repr=False)
    
    def __post_init__(self) -> None:
        """Create interpolators after initialization."""
        self.V_interp, self.grad_interps = create_interpolators(
            self.V, self.grad_V, self.grid_axes,
            method=self.config.interp_method,
            bounds_error=False,
            fill_value=np.nan,
        )
    
    @classmethod
    def from_value_function(
        cls,
        V: NDArray[np.floating],
        grid_axes: tuple[NDArray[np.floating], ...],
        config: ControllerConfig | None = None,
    ) -> "SafetyController":
        """
        Create controller from a value function array.
        
        Parameters
        ----------
        V : ndarray
            Value function on the grid.
        grid_axes : tuple of ndarray
            Grid coordinate arrays.
        config : ControllerConfig, optional
            Controller configuration.
        
        Returns
        -------
        SafetyController
        """
        if config is None:
            config = ControllerConfig()
        
        # Compute gradients
        grad_V = compute_gradients(V, grid_axes, method=config.gradient_method)
        
        return cls(
            V=V,
            grad_V=grad_V,
            grid_axes=grid_axes,
            config=config,
        )
    
    @classmethod
    def from_experiment(
        cls,
        exp_dir: str | Path,
        checkpoint_time: float | None = None,
        config: ControllerConfig | dict[str, Any] | None = None,
    ) -> "SafetyController":
        """
        Create controller from a saved experiment.
        
        Parameters
        ----------
        exp_dir : str or Path
            Path to experiment directory.
        checkpoint_time : float, optional
            Time (in seconds) of checkpoint to load. If None, uses the
            final (largest time) checkpoint.
        config : ControllerConfig or dict, optional
            Controller configuration.
        
        Returns
        -------
        SafetyController
        """
        exp_dir = Path(exp_dir)
        
        # Load experiment config
        config_path = exp_dir / "config_effective.yaml"
        if not config_path.exists():
            config_path = exp_dir / "config.yaml"
        
        with open(config_path) as f:
            exp_config = yaml.safe_load(f)
        
        # Build grid axes
        grid_cfg = exp_config["grid"]
        grid_axes = tuple(
            np.linspace(grid_cfg[f"{dim}_bounds"][0], grid_cfg[f"{dim}_bounds"][1], grid_cfg["N"][i])
            for i, dim in enumerate(["x", "y", "vx", "vy"])
        )
        
        # Find checkpoint to load
        checkpoint_dir = exp_dir / "checkpoints"
        available = []
        for f in checkpoint_dir.glob("V_t*.npz"):
            t_str = f.stem.replace("V_t", "")
            try:
                available.append((int(t_str), f))
            except ValueError:
                continue
        
        if not available:
            raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
        
        available.sort(key=lambda x: x[0])
        
        if checkpoint_time is None:
            # Use final (largest time)
            _, checkpoint_file = available[-1]
        else:
            # Find closest
            _, checkpoint_file = min(available, key=lambda x: abs(x[0] - checkpoint_time))
        
        # Load value function
        data = np.load(checkpoint_file)
        V = data["values"]
        
        logger.info(f"Loaded {checkpoint_file.name}, shape={V.shape}")
        
        # Build controller config
        if config is None:
            ctrl_config = ControllerConfig(
                u_max=exp_config["control"]["u_max"],
            )
        elif isinstance(config, dict):
            ctrl_config = ControllerConfig.from_dict(config)
        else:
            ctrl_config = config
        
        return cls.from_value_function(V, grid_axes, ctrl_config)
    
    def query(
        self,
        z: NDArray[np.floating],
    ) -> tuple[float, NDArray[np.floating]]:
        """
        Query V and gradient at a state.
        
        Parameters
        ----------
        z : ndarray
            State vector, shape (ndim,).
        
        Returns
        -------
        V : float
            Value function at state.
        grad_V : ndarray
            Gradient at state, shape (ndim,).
        """
        z = np.atleast_2d(z)
        V_val = float(self.V_interp(z))
        grad_val = np.array([g(z).item() for g in self.grad_interps])
        return V_val, grad_val
    
    def check_safety(
        self,
        z: NDArray[np.floating],
    ) -> tuple[bool, float]:
        """
        Check if a state is safe.
        
        Parameters
        ----------
        z : ndarray
            State vector.
        
        Returns
        -------
        is_safe : bool
            True if V(z) > 0 (outside BRT).
        margin : float
            Value of V(z) (positive = safe, negative = unsafe).
        """
        V_val, _ = self.query(z)
        is_safe = V_val > 0
        return is_safe, V_val
    
    def get_safe_control(
        self,
        z: NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """
        Get the optimal safe control at a state.
        
        Parameters
        ----------
        z : ndarray
            State vector.
        
        Returns
        -------
        u : ndarray
            Optimal safe control, shape (n_controls,).
        """
        _, grad_V = self.query(z)
        return u_star(grad_V, self.config.u_max, self.config.G_u)
    
    def get_control(
        self,
        z: NDArray[np.floating],
        u_nominal: NDArray[np.floating],
    ) -> tuple[NDArray[np.floating], dict[str, Any]]:
        """
        Get control with safety shield.
        
        Parameters
        ----------
        z : ndarray
            State vector, shape (ndim,).
        u_nominal : ndarray
            Nominal control input, shape (n_controls,).
        
        Returns
        -------
        u : ndarray
            Output control (possibly overridden), shape (n_controls,).
        info : dict
            Dictionary with mode, V, blend_factor, etc.
        """
        V_val, grad_V = self.query(z)
        
        return shield_policy(
            z, u_nominal, V_val, grad_V,
            u_max=self.config.u_max,
            margin=self.config.margin,
            blend_width=self.config.blend_width,
            G_u=self.config.G_u,
        )
    
    def get_grid_bounds(self) -> dict[str, tuple[float, float]]:
        """Get the grid bounds."""
        return {
            "x": (float(self.grid_axes[0][0]), float(self.grid_axes[0][-1])),
            "y": (float(self.grid_axes[1][0]), float(self.grid_axes[1][-1])),
            "vx": (float(self.grid_axes[2][0]), float(self.grid_axes[2][-1])),
            "vy": (float(self.grid_axes[3][0]), float(self.grid_axes[3][-1])),
        }
