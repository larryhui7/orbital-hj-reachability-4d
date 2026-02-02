"""BRT solver wrapper for HJ reachability computation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import jax
import jax.numpy as jnp
import numpy as np
import hj_reachability as hj

from orbital_hj.utils import set_seed

if TYPE_CHECKING:
    from jax import Array
    from orbital_hj.config import Config
    from orbital_hj.dynamics_hj import CWHDynamics

logger = logging.getLogger(__name__)


# Accuracy presets for the HJ solver
ACCURACY_PRESETS = {
    "low": hj.SolverSettings.with_accuracy("low"),
    "medium": hj.SolverSettings.with_accuracy("medium"),
    "high": hj.SolverSettings.with_accuracy("high"),
    "very_high": hj.SolverSettings.with_accuracy("very_high"),
}


def solve_brt(
    grid: hj.Grid,
    dynamics: CWHDynamics,
    target_fn: Callable[[hj.Grid], Array],
    T: float,
    dt: float,
    accuracy: str = "medium",
    save_times: list[float] | None = None,
    seed: int = 42,
) -> tuple[Array, dict[float, Array]]:
    """
    Solve the backward reachable tube (BRT) computation.

    This computes the BRT by solving the Hamilton-Jacobi-Isaacs PDE
    backward in time from the target set.

    Args:
        grid: Computational grid for the state space.
        dynamics: CWH dynamics object.
        target_fn: Function that takes grid and returns initial value function.
        T: Time horizon (seconds, positive).
        dt: Time step for integration.
        accuracy: Solver accuracy level.
        save_times: Times at which to save intermediate value functions.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of:
            - Final value function at t=0 (what we call "T seconds before")
            - Dictionary mapping time to value function snapshots
    """
    # Set deterministic seed
    set_seed(seed)

    # Get solver settings
    if accuracy not in ACCURACY_PRESETS:
        logger.warning(f"Unknown accuracy '{accuracy}', using 'medium'")
        accuracy = "medium"

    solver_settings = ACCURACY_PRESETS[accuracy]

    # Compute initial value function (target set)
    initial_values = target_fn(grid)

    logger.info(f"Starting BRT computation: T={T}s, dt={dt}s, accuracy={accuracy}")
    logger.info(f"Grid shape: {grid.shape}, Total points: {np.prod(grid.shape)}")

    # Time array for backward integration (from 0 to -T)
    # Note: hj_reachability integrates backward, so we use negative time
    n_steps = int(T / dt)
    times = jnp.linspace(0, -T, n_steps + 1)

    # Store snapshots
    snapshots: dict[float, Array] = {}
    if save_times is None:
        save_times = [T]  # At minimum, save the final result

    # Convert save_times to indices (they're given as positive times from target)
    save_indices = set()
    for t in save_times:
        idx = int(t / dt)
        if 0 <= idx <= n_steps:
            save_indices.add(idx)

    # Solve the HJI PDE
    logger.info("Running HJ solver...")

    # Use the step function for more control
    solver = hj.PDESolverSettings(solver_settings)

    # For now, use the simpler solve interface
    # We'll save snapshots at specified times
    result = hj.solve(
        solver_settings,
        dynamics,
        grid,
        times,
        initial_values,
    )

    # result is a time series of value functions, shape: (n_times, *grid.shape)
    # Extract snapshots at requested times
    for t in save_times:
        idx = int(t / dt)
        if 0 <= idx < len(result):
            # Store with positive time key (time before reaching target)
            snapshots[t] = result[idx]
            logger.info(f"Saved snapshot at t={t}s")

    # Final value function (at t=-T, i.e., T seconds before target)
    final_values = result[-1]

    logger.info("BRT computation complete")

    return final_values, snapshots


def solve_brt_from_config(
    grid: hj.Grid,
    dynamics: CWHDynamics,
    target_fn: Callable[[hj.Grid], Array],
    config: Config,
) -> tuple[Array, dict[float, Array]]:
    """
    Solve BRT using configuration object.

    Args:
        grid: Computational grid.
        dynamics: CWH dynamics.
        target_fn: Target set function.
        config: Configuration object.

    Returns:
        Tuple of final values and snapshots dictionary.
    """
    return solve_brt(
        grid=grid,
        dynamics=dynamics,
        target_fn=target_fn,
        T=config.time.T,
        dt=config.time.dt,
        accuracy=config.solver.accuracy,
        save_times=config.time.save_times,
        seed=config.seed,
    )


def save_results(
    final_values: Array,
    snapshots: dict[float, Array],
    output_dir: str | Path,
    prefix: str = "brt",
) -> None:
    """
    Save BRT computation results to disk.

    Args:
        final_values: Final value function array.
        snapshots: Dictionary of time -> value function snapshots.
        output_dir: Output directory path.
        prefix: Filename prefix.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save final values
    final_path = output_dir / f"{prefix}_final.npy"
    np.save(final_path, np.asarray(final_values))
    logger.info(f"Saved final values to {final_path}")

    # Save all snapshots in a single npz file
    if snapshots:
        snapshot_data = {f"t_{t:.1f}": np.asarray(v) for t, v in snapshots.items()}
        snapshot_path = output_dir / f"{prefix}_snapshots.npz"
        np.savez(snapshot_path, **snapshot_data)
        logger.info(f"Saved {len(snapshots)} snapshots to {snapshot_path}")


def load_results(
    output_dir: str | Path,
    prefix: str = "brt",
) -> tuple[np.ndarray, dict[float, np.ndarray]]:
    """
    Load BRT results from disk.

    Args:
        output_dir: Output directory path.
        prefix: Filename prefix.

    Returns:
        Tuple of final values and snapshots dictionary.
    """
    output_dir = Path(output_dir)

    final_path = output_dir / f"{prefix}_final.npy"
    final_values = np.load(final_path)

    snapshot_path = output_dir / f"{prefix}_snapshots.npz"
    snapshots = {}
    if snapshot_path.exists():
        with np.load(snapshot_path) as data:
            for key in data.files:
                # Parse time from key (format: "t_600.0")
                t = float(key.split("_")[1])
                snapshots[t] = data[key]

    return final_values, snapshots
