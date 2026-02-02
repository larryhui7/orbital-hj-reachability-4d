"""
JAX-based Hamilton-Jacobi reachability backend using Stanford ASL hj_reachability.

This module provides a thin adapter layer over the hj_reachability library,
exposing a clean interface for computing backward reachable tubes (BRTs).

The Stanford ASL hj_reachability library:
    - GitHub: https://github.com/StanfordASL/hj_reachability
    - Uses JAX for automatic differentiation and GPU acceleration
    - Implements level set methods for HJI PDE solving

Example:
    >>> from orbital_hj.backend import BRTConfig, compute_brt_value_function
    >>> config = BRTConfig(
    ...     grid=GridConfig(bounds=[(-1, 1), (-1, 1)], shape=(51, 51)),
    ...     dynamics=DynamicsConfig(dynamics_class=MyDynamics, params={}),
    ...     solver=SolverConfig(time_horizon=1.0, time_step=0.1),
    ... )
    >>> solution = compute_brt_value_function(config)
    >>> print(solution.final_values.shape)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Type

import numpy as np

# Lazy imports for JAX/hj_reachability to allow import-time checks
_HJ_AVAILABLE = False
_HJ_VERSION = "unknown"

try:
    import jax
    import jax.numpy as jnp
    import hj_reachability as hj
    
    _HJ_AVAILABLE = True
    _HJ_VERSION = getattr(hj, "__version__", ">=0.6.0")
except ImportError as e:
    _IMPORT_ERROR = e

if TYPE_CHECKING:
    from jax import Array
    import hj_reachability as hj

logger = logging.getLogger(__name__)


# =============================================================================
# Backend availability checks
# =============================================================================


def check_backend_available() -> bool:
    """
    Check if the hj_reachability backend is available.

    Returns:
        True if JAX and hj_reachability are importable.
    """
    return _HJ_AVAILABLE


def get_backend_version() -> str:
    """
    Get the version of the hj_reachability backend.

    Returns:
        Version string or 'unavailable' if not installed.
    """
    if not _HJ_AVAILABLE:
        return "unavailable"
    return _HJ_VERSION


def _ensure_backend() -> None:
    """Raise ImportError if backend is not available."""
    if not _HJ_AVAILABLE:
        raise ImportError(
            "hj_reachability backend not available. "
            "Install with: pip install hj_reachability jax jaxlib\n"
            f"Original error: {_IMPORT_ERROR}"
        )


# =============================================================================
# Configuration dataclasses
# =============================================================================


@dataclass
class GridConfig:
    """
    Configuration for the computational grid.

    Attributes:
        bounds: List of (min, max) tuples for each dimension.
        shape: Tuple of grid points per dimension.
        periodic_dims: Optional set of dimension indices that are periodic.
    """

    bounds: list[tuple[float, float]]
    shape: tuple[int, ...]
    periodic_dims: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        """Validate grid configuration."""
        if len(self.bounds) != len(self.shape):
            raise ValueError(
                f"bounds length ({len(self.bounds)}) must match "
                f"shape length ({len(self.shape)})"
            )
        for i, (lo, hi) in enumerate(self.bounds):
            if lo >= hi:
                raise ValueError(f"bounds[{i}]: lo ({lo}) must be < hi ({hi})")
        for d in self.periodic_dims:
            if d < 0 or d >= len(self.shape):
                raise ValueError(f"periodic_dims contains invalid dimension: {d}")

    @property
    def ndim(self) -> int:
        """Number of dimensions."""
        return len(self.shape)

    @property
    def total_points(self) -> int:
        """Total number of grid points."""
        return int(np.prod(self.shape))


@dataclass
class DynamicsConfig:
    """
    Configuration for the dynamical system.

    Attributes:
        dynamics_class: The dynamics class (subclass of hj.Dynamics).
        params: Dictionary of parameters to pass to dynamics constructor.
        control_mode: 'min' or 'max' for the control player.
        disturbance_mode: 'min' or 'max' for the disturbance player.
    """

    dynamics_class: Type[Any]
    params: dict[str, Any] = field(default_factory=dict)
    control_mode: str = "min"
    disturbance_mode: str = "max"

    def __post_init__(self) -> None:
        """Validate dynamics configuration."""
        if self.control_mode not in ("min", "max"):
            raise ValueError(f"control_mode must be 'min' or 'max', got {self.control_mode}")
        if self.disturbance_mode not in ("min", "max"):
            raise ValueError(
                f"disturbance_mode must be 'min' or 'max', got {self.disturbance_mode}"
            )


@dataclass
class SolverConfig:
    """
    Configuration for the HJI PDE solver.

    Attributes:
        time_horizon: Total time horizon T (positive, seconds).
        time_step: Time step dt for integration.
        accuracy: Accuracy level ('low', 'medium', 'high', 'very_high').
        save_times: Times at which to save value function snapshots.
        seed: Random seed for reproducibility.
    """

    time_horizon: float
    time_step: float
    accuracy: str = "medium"
    save_times: list[float] | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        """Validate solver configuration."""
        if self.time_horizon <= 0:
            raise ValueError(f"time_horizon must be positive, got {self.time_horizon}")
        if self.time_step <= 0:
            raise ValueError(f"time_step must be positive, got {self.time_step}")
        if self.time_step > self.time_horizon:
            raise ValueError("time_step must be <= time_horizon")
        valid_accuracies = ("low", "medium", "high", "very_high")
        if self.accuracy not in valid_accuracies:
            raise ValueError(f"accuracy must be one of {valid_accuracies}")


@dataclass
class BRTConfig:
    """
    Complete configuration for BRT computation.

    This is the main input to compute_brt_value_function().

    Attributes:
        grid: Grid configuration.
        dynamics: Dynamics configuration.
        solver: Solver configuration.
        target_function: Function that takes (grid, states) and returns signed distance.
        constraint_function: Optional state constraint function.
        problem_name: Optional name for the problem (used in metadata).
    """

    grid: GridConfig
    dynamics: DynamicsConfig
    solver: SolverConfig
    target_function: Callable[[Any], np.ndarray | Any]
    constraint_function: Callable[[Any], np.ndarray | Any] | None = None
    problem_name: str = "brt_computation"

    def to_dict(self) -> dict[str, Any]:
        """
        Convert configuration to a JSON-serializable dictionary.

        Note: Functions are not serializable and are omitted.
        """
        return {
            "problem_name": self.problem_name,
            "grid": {
                "bounds": self.grid.bounds,
                "shape": list(self.grid.shape),
                "periodic_dims": list(self.grid.periodic_dims),
                "ndim": self.grid.ndim,
                "total_points": self.grid.total_points,
            },
            "dynamics": {
                "class_name": self.dynamics.dynamics_class.__name__,
                "params": {
                    k: v for k, v in self.dynamics.params.items()
                    if isinstance(v, (int, float, str, bool, list, dict))
                },
                "control_mode": self.dynamics.control_mode,
                "disturbance_mode": self.dynamics.disturbance_mode,
            },
            "solver": {
                "time_horizon": self.solver.time_horizon,
                "time_step": self.solver.time_step,
                "accuracy": self.solver.accuracy,
                "save_times": self.solver.save_times,
                "seed": self.solver.seed,
            },
        }


# =============================================================================
# Solution dataclass
# =============================================================================


@dataclass
class BRTSolution:
    """
    Result of a BRT computation.

    This class encapsulates all outputs from compute_brt_value_function()
    and provides helper methods for analysis and visualization.

    Attributes:
        grid: The hj_reachability Grid object used for computation.
        times: Array of time points (from 0 to -T).
        values: Full time series of value functions, shape (n_times, *grid.shape).
        final_values: Value function at the final time (t=-T).
        snapshots: Dictionary mapping positive time to value function arrays.
        metadata: Dictionary with computation metadata.
        config: The BRTConfig used for this computation.
    """

    grid: Any  # hj.Grid (typed as Any to avoid import issues)
    times: np.ndarray
    values: np.ndarray
    final_values: np.ndarray
    snapshots: dict[float, np.ndarray]
    metadata: dict[str, Any]
    config: BRTConfig

    # -------------------------------------------------------------------------
    # Slicing methods
    # -------------------------------------------------------------------------

    def slice_at_time(self, t: float) -> np.ndarray:
        """
        Get the value function at a specific time.

        Args:
            t: Time in seconds (positive = time before target).

        Returns:
            Value function array at the specified time.

        Raises:
            ValueError: If time is not available.
        """
        if t in self.snapshots:
            return self.snapshots[t]

        # Find nearest time index
        t_neg = -t  # Convert to negative time used internally
        idx = int(np.argmin(np.abs(self.times - t_neg)))
        return np.asarray(self.values[idx])

    def slice_2d(
        self,
        dim1: int,
        dim2: int,
        fixed_indices: dict[int, int] | None = None,
        time_idx: int = -1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract a 2D slice of the value function.

        Args:
            dim1: First dimension to keep (x-axis of slice).
            dim2: Second dimension to keep (y-axis of slice).
            fixed_indices: Dictionary mapping dimension -> index for fixed dims.
                          If None, uses middle index for all fixed dimensions.
            time_idx: Time index to slice (-1 for final time).

        Returns:
            Tuple of (axis1, axis2, values_2d) arrays.
        """
        ndim = len(self.grid.shape)
        if dim1 == dim2:
            raise ValueError("dim1 and dim2 must be different")
        if not (0 <= dim1 < ndim and 0 <= dim2 < ndim):
            raise ValueError(f"Dimensions must be in [0, {ndim})")

        # Get value function at specified time
        if time_idx == -1:
            values = self.final_values
        else:
            values = np.asarray(self.values[time_idx])

        # Build slice indices
        if fixed_indices is None:
            fixed_indices = {}

        slices = []
        for d in range(ndim):
            if d == dim1 or d == dim2:
                slices.append(slice(None))
            elif d in fixed_indices:
                slices.append(fixed_indices[d])
            else:
                # Use middle index
                slices.append(self.grid.shape[d] // 2)

        # Extract slice
        values_slice = values[tuple(slices)]

        # If dim2 > dim1, we need to transpose to get (dim1, dim2) ordering
        if dim2 < dim1:
            values_slice = values_slice.T

        # Get axis arrays
        axis1 = self._get_axis(dim1)
        axis2 = self._get_axis(dim2)

        return axis1, axis2, values_slice

    def _get_axis(self, dim: int) -> np.ndarray:
        """Get the coordinate array for a dimension."""
        _ensure_backend()
        return np.linspace(
            float(self.grid.domain.lo[dim]),
            float(self.grid.domain.hi[dim]),
            self.grid.shape[dim],
        )

    def get_axes(self) -> tuple[np.ndarray, ...]:
        """
        Get coordinate arrays for all dimensions.

        Returns:
            Tuple of 1D arrays, one per dimension.
        """
        return tuple(self._get_axis(d) for d in range(len(self.grid.shape)))

    # -------------------------------------------------------------------------
    # Interpolation methods
    # -------------------------------------------------------------------------

    def interpolate(
        self,
        states: np.ndarray,
        time_idx: int = -1,
    ) -> np.ndarray:
        """
        Interpolate the value function at arbitrary state points.

        Uses multilinear interpolation.

        Args:
            states: Array of shape (n_points, n_dims) with query states.
            time_idx: Time index to interpolate (-1 for final time).

        Returns:
            Array of shape (n_points,) with interpolated values.
        """
        from scipy.interpolate import RegularGridInterpolator

        if time_idx == -1:
            values = self.final_values
        else:
            values = np.asarray(self.values[time_idx])

        axes = self.get_axes()
        interpolator = RegularGridInterpolator(
            axes,
            values,
            method="linear",
            bounds_error=False,
            fill_value=np.inf,  # Outside grid = unsafe
        )

        return interpolator(states)

    def is_in_brt(
        self,
        states: np.ndarray,
        time_idx: int = -1,
        threshold: float = 0.0,
    ) -> np.ndarray:
        """
        Check if states are inside the backward reachable tube.

        Args:
            states: Array of shape (n_points, n_dims) with query states.
            time_idx: Time index (-1 for final time).
            threshold: Value threshold (default 0 = BRT boundary).

        Returns:
            Boolean array of shape (n_points,).
        """
        values = self.interpolate(states, time_idx)
        return values <= threshold

    # -------------------------------------------------------------------------
    # I/O methods
    # -------------------------------------------------------------------------

    def save(
        self,
        output_dir: str | Path,
        prefix: str = "brt",
        save_full_trajectory: bool = False,
    ) -> dict[str, Path]:
        """
        Save BRT solution to disk.

        Args:
            output_dir: Directory to save files.
            prefix: Filename prefix.
            save_full_trajectory: If True, save entire time series (can be large).

        Returns:
            Dictionary mapping file type to path.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        saved_files = {}

        # Save final values
        final_path = output_dir / f"{prefix}_final.npy"
        np.save(final_path, self.final_values)
        saved_files["final_values"] = final_path

        # Save snapshots
        if self.snapshots:
            snapshot_data = {f"t_{t:.1f}": v for t, v in self.snapshots.items()}
            snapshot_path = output_dir / f"{prefix}_snapshots.npz"
            np.savez_compressed(snapshot_path, **snapshot_data)
            saved_files["snapshots"] = snapshot_path

        # Save full trajectory if requested
        if save_full_trajectory:
            traj_path = output_dir / f"{prefix}_trajectory.npz"
            np.savez_compressed(
                traj_path,
                times=self.times,
                values=self.values,
            )
            saved_files["trajectory"] = traj_path

        # Save metadata
        metadata_path = output_dir / f"{prefix}_metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(self.metadata, f, indent=2, default=str)
        saved_files["metadata"] = metadata_path

        # Save grid info (needed for reconstruction)
        grid_info = {
            "bounds": self.config.grid.bounds,
            "shape": list(self.config.grid.shape),
            "periodic_dims": list(self.config.grid.periodic_dims),
        }
        grid_path = output_dir / f"{prefix}_grid.json"
        with open(grid_path, "w") as f:
            json.dump(grid_info, f, indent=2)
        saved_files["grid_info"] = grid_path

        logger.info(f"Saved BRT solution to {output_dir}")
        return saved_files

    @classmethod
    def load(
        cls,
        output_dir: str | Path,
        prefix: str = "brt",
    ) -> "BRTSolution":
        """
        Load a BRT solution from disk.

        Note: This creates a partial solution without the full config/dynamics.

        Args:
            output_dir: Directory containing saved files.
            prefix: Filename prefix used when saving.

        Returns:
            BRTSolution object (with limited functionality for grid operations).
        """
        _ensure_backend()

        output_dir = Path(output_dir)

        # Load final values
        final_path = output_dir / f"{prefix}_final.npy"
        final_values = np.load(final_path)

        # Load snapshots
        snapshots = {}
        snapshot_path = output_dir / f"{prefix}_snapshots.npz"
        if snapshot_path.exists():
            with np.load(snapshot_path) as data:
                for key in data.files:
                    t = float(key.split("_")[1])
                    snapshots[t] = data[key]

        # Load trajectory if available
        traj_path = output_dir / f"{prefix}_trajectory.npz"
        if traj_path.exists():
            with np.load(traj_path) as data:
                times = data["times"]
                values = data["values"]
        else:
            times = np.array([0.0])
            values = final_values[np.newaxis, ...]

        # Load metadata
        metadata_path = output_dir / f"{prefix}_metadata.json"
        if metadata_path.exists():
            with open(metadata_path) as f:
                metadata = json.load(f)
        else:
            metadata = {}

        # Load grid info and reconstruct grid
        grid_path = output_dir / f"{prefix}_grid.json"
        with open(grid_path) as f:
            grid_info = json.load(f)

        # Reconstruct grid
        import jax.numpy as jnp
        import hj_reachability as hj

        bounds = grid_info["bounds"]
        shape = tuple(grid_info["shape"])

        lo = jnp.array([b[0] for b in bounds])
        hi = jnp.array([b[1] for b in bounds])

        grid = hj.Grid.from_lattice_parameters_and_boundary_conditions(
            domain=hj.sets.Box(lo=lo, hi=hi),
            shape=shape,
        )

        # Create minimal config for the loaded solution
        grid_config = GridConfig(
            bounds=bounds,
            shape=shape,
            periodic_dims=set(grid_info.get("periodic_dims", [])),
        )

        # Create a placeholder config
        dummy_config = BRTConfig(
            grid=grid_config,
            dynamics=DynamicsConfig(
                dynamics_class=type("LoadedDynamics", (), {}),
                params={},
            ),
            solver=SolverConfig(
                time_horizon=metadata.get("time_horizon", 1.0),
                time_step=metadata.get("time_step", 0.1),
            ),
            target_function=lambda x: np.zeros_like(x[..., 0]),
        )

        return cls(
            grid=grid,
            times=times,
            values=values,
            final_values=final_values,
            snapshots=snapshots,
            metadata=metadata,
            config=dummy_config,
        )


# =============================================================================
# Main computation function
# =============================================================================


def compute_brt_value_function(config: BRTConfig) -> BRTSolution:
    """
    Compute the backward reachable tube (BRT) value function.

    This is the main entry point for BRT computation. It wraps the
    Stanford ASL hj_reachability library to provide a clean interface.

    Args:
        config: Complete BRT configuration including grid, dynamics,
                solver settings, and target function.

    Returns:
        BRTSolution containing the computed value function, grid,
        time vector, and metadata.

    Raises:
        ImportError: If hj_reachability is not installed.
        ValueError: If configuration is invalid.

    Example:
        >>> from orbital_hj.backend import BRTConfig, compute_brt_value_function
        >>> from orbital_hj.dynamics_hj import CWHDynamics
        >>>
        >>> config = BRTConfig(
        ...     grid=GridConfig(
        ...         bounds=[(-100, 100), (-100, 100), (-1, 1), (-1, 1)],
        ...         shape=(41, 41, 21, 21),
        ...     ),
        ...     dynamics=DynamicsConfig(
        ...         dynamics_class=CWHDynamics,
        ...         params={"n": 0.001, "u_max": 0.01, "d_max": 0.001},
        ...     ),
        ...     solver=SolverConfig(time_horizon=100.0, time_step=1.0),
        ...     target_function=my_target_fn,
        ... )
        >>> solution = compute_brt_value_function(config)
    """
    _ensure_backend()

    import jax
    import jax.numpy as jnp
    import hj_reachability as hj
    import numpy as np
    import random

    # Set deterministic seed
    random.seed(config.solver.seed)
    np.random.seed(config.solver.seed)

    logger.info(f"Starting BRT computation: {config.problem_name}")
    logger.info(f"Grid shape: {config.grid.shape}, Total points: {config.grid.total_points}")
    logger.info(f"Time horizon: {config.solver.time_horizon}s, dt: {config.solver.time_step}s")

    start_time = datetime.now()

    # -------------------------------------------------------------------------
    # Create grid
    # -------------------------------------------------------------------------
    bounds = config.grid.bounds
    lo = jnp.array([b[0] for b in bounds])
    hi = jnp.array([b[1] for b in bounds])

    grid = hj.Grid.from_lattice_parameters_and_boundary_conditions(
        domain=hj.sets.Box(lo=lo, hi=hi),
        shape=config.grid.shape,
    )

    logger.info(f"Created {config.grid.ndim}D grid")

    # -------------------------------------------------------------------------
    # Create dynamics
    # -------------------------------------------------------------------------
    dynamics_params = config.dynamics.params.copy()
    dynamics_params["control_mode"] = config.dynamics.control_mode
    dynamics_params["disturbance_mode"] = config.dynamics.disturbance_mode

    dynamics = config.dynamics.dynamics_class(**dynamics_params)

    logger.info(f"Created dynamics: {config.dynamics.dynamics_class.__name__}")

    # -------------------------------------------------------------------------
    # Compute initial value function (target set)
    # -------------------------------------------------------------------------
    initial_values = config.target_function(grid)

    if not isinstance(initial_values, jnp.ndarray):
        initial_values = jnp.array(initial_values)

    logger.info(f"Computed target set, value range: [{float(initial_values.min()):.3f}, "
                f"{float(initial_values.max()):.3f}]")

    # -------------------------------------------------------------------------
    # Set up time array
    # -------------------------------------------------------------------------
    T = config.solver.time_horizon
    dt = config.solver.time_step
    n_steps = int(T / dt)

    # hj_reachability integrates backward, so times go from 0 to -T
    times = jnp.linspace(0, -T, n_steps + 1)

    # -------------------------------------------------------------------------
    # Get solver settings
    # -------------------------------------------------------------------------
    accuracy = config.solver.accuracy
    solver_settings = hj.SolverSettings.with_accuracy(accuracy)

    logger.info(f"Using solver accuracy: {accuracy}")

    # -------------------------------------------------------------------------
    # Handle state constraints if provided
    # -------------------------------------------------------------------------
    if config.constraint_function is not None:
        constraint_values = config.constraint_function(grid)
        if not isinstance(constraint_values, jnp.ndarray):
            constraint_values = jnp.array(constraint_values)
        
        # For reach-avoid, we'd typically modify the solver or use different solve call
        # For now, we log a warning that constraints are not fully supported
        logger.warning("State constraints provided but full reach-avoid not yet implemented")

    # -------------------------------------------------------------------------
    # Solve the HJI PDE
    # -------------------------------------------------------------------------
    logger.info("Solving HJI PDE...")

    result = hj.solve(
        solver_settings,
        dynamics,
        grid,
        times,
        initial_values,
        progress_bar=False,  # Avoid tqdm dependency
    )

    # result shape: (n_times, *grid.shape)
    result_np = np.asarray(result)
    times_np = np.asarray(times)

    logger.info("HJI PDE solve complete")

    # -------------------------------------------------------------------------
    # Extract snapshots at requested times
    # -------------------------------------------------------------------------
    save_times = config.solver.save_times or [T]
    snapshots: dict[float, np.ndarray] = {}

    for t in save_times:
        # Find the index corresponding to this time
        # t is positive (time before target), times array is negative
        idx = int(t / dt)
        if 0 <= idx < len(result_np):
            snapshots[t] = result_np[idx].copy()
            logger.info(f"Saved snapshot at t={t}s (idx={idx})")

    # Final value function
    final_values = result_np[-1].copy()

    # -------------------------------------------------------------------------
    # Build metadata
    # -------------------------------------------------------------------------
    end_time = datetime.now()
    computation_time = (end_time - start_time).total_seconds()

    metadata = {
        "problem_name": config.problem_name,
        "computation_time_seconds": computation_time,
        "start_time": start_time.isoformat(),
        "end_time": end_time.isoformat(),
        "backend": "hj_reachability",
        "backend_version": get_backend_version(),
        "jax_version": jax.__version__,
        "grid_shape": list(config.grid.shape),
        "grid_bounds": config.grid.bounds,
        "time_horizon": T,
        "time_step": dt,
        "n_time_steps": n_steps,
        "accuracy": accuracy,
        "seed": config.solver.seed,
        "dynamics_class": config.dynamics.dynamics_class.__name__,
        "control_mode": config.dynamics.control_mode,
        "disturbance_mode": config.dynamics.disturbance_mode,
        "final_value_min": float(final_values.min()),
        "final_value_max": float(final_values.max()),
    }

    logger.info(f"BRT computation complete in {computation_time:.2f}s")
    logger.info(f"Final value range: [{metadata['final_value_min']:.3f}, "
                f"{metadata['final_value_max']:.3f}]")

    # -------------------------------------------------------------------------
    # Create and return solution
    # -------------------------------------------------------------------------
    return BRTSolution(
        grid=grid,
        times=times_np,
        values=result_np,
        final_values=final_values,
        snapshots=snapshots,
        metadata=metadata,
        config=config,
    )


# =============================================================================
# Convenience functions for common dynamics
# =============================================================================


def create_double_integrator_dynamics(
    u_max: float = 1.0,
    d_max: float = 0.0,
    control_mode: str = "min",
    disturbance_mode: str = "max",
) -> Any:
    """
    Create a 2D double integrator dynamics object.

    State: [x, v]
    Control: [u] bounded by u_max
    Dynamics: dx/dt = v, dv/dt = u + d

    This is useful for testing and simple examples.

    Args:
        u_max: Maximum control magnitude.
        d_max: Maximum disturbance magnitude.
        control_mode: 'min' or 'max'.
        disturbance_mode: 'min' or 'max'.

    Returns:
        hj_reachability dynamics object.
    """
    _ensure_backend()

    import jax.numpy as jnp
    import hj_reachability as hj

    class DoubleIntegrator(hj.ControlAndDisturbanceAffineDynamics):
        """2D Double integrator dynamics."""

        def __init__(
            self,
            u_max: float,
            d_max: float,
            control_mode: str,
            disturbance_mode: str,
        ):
            self.u_max = u_max
            self.d_max = d_max

            if d_max > 0:
                disturbance_space = hj.sets.Box(
                    lo=jnp.array([-d_max]),
                    hi=jnp.array([d_max]),
                )
            else:
                disturbance_space = hj.sets.Box(
                    lo=jnp.array([0.0]),
                    hi=jnp.array([0.0]),
                )

            super().__init__(
                control_mode=control_mode,
                disturbance_mode=disturbance_mode,
                control_space=hj.sets.Box(
                    lo=jnp.array([-u_max]),
                    hi=jnp.array([u_max]),
                ),
                disturbance_space=disturbance_space,
            )

        def open_loop_dynamics(self, state, time):
            x, v = state
            return jnp.array([v, 0.0])

        def control_jacobian(self, state, time):
            return jnp.array([[0.0], [1.0]])

        def disturbance_jacobian(self, state, time):
            return jnp.array([[0.0], [1.0]])

    return DoubleIntegrator(u_max, d_max, control_mode, disturbance_mode)


def create_sphere_target(radius: float, center: tuple[float, ...] | None = None):
    """
    Create a spherical target set function.

    Args:
        radius: Radius of the sphere.
        center: Center of the sphere (default: origin).

    Returns:
        Function that takes a grid and returns signed distance.
    """
    _ensure_backend()

    import jax.numpy as jnp

    def target_fn(grid) -> Any:
        states = grid.states
        if center is None:
            center_arr = jnp.zeros(states.shape[-1])
        else:
            center_arr = jnp.array(center)

        # Only use position dimensions (first half for pos-vel systems)
        n_dims = states.shape[-1]
        n_pos = min(2, n_dims)  # Use first 2 dims as position

        pos = states[..., :n_pos]
        center_pos = center_arr[:n_pos]

        dist = jnp.sqrt(jnp.sum((pos - center_pos) ** 2, axis=-1))
        return dist - radius

    return target_fn
