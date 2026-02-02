"""Command-line interface for orbital HJ reachability."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from orbital_hj.config import load_config, get_default_config_path
from orbital_hj.dynamics_hj import create_dynamics_from_config
from orbital_hj.grid import create_grid, get_grid_axes
from orbital_hj.target import create_target_from_config
from orbital_hj.solver import solve_brt_from_config, save_results, load_results
from orbital_hj.plotting import (
    plot_value_contours,
    plot_brt_slice,
    plot_time_evolution,
    plot_velocity_slices,
)
from orbital_hj.utils import setup_logging, ensure_dir, validate_config


def run_brt() -> int:
    """
    Main entry point for BRT computation.

    Returns:
        Exit code (0 for success).
    """
    parser = argparse.ArgumentParser(
        description="Compute Backward Reachable Tube for orbital dynamics"
    )
    parser.add_argument(
        "-c", "--config",
        type=str,
        default=None,
        help="Path to configuration YAML file (default: configs/default.yaml)",
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="Output directory (overrides config)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose output",
    )

    args = parser.parse_args()

    # Setup logging
    import logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logger = setup_logging(level=level)

    # Load configuration
    config_path = args.config or get_default_config_path()
    logger.info(f"Loading configuration from {config_path}")
    config = load_config(config_path)

    # Validate configuration
    errors = validate_config(config)
    if errors:
        for error in errors:
            logger.error(f"Config validation error: {error}")
        return 1

    # Override output directory if specified
    if args.output:
        config.output.results_dir = args.output

    # Setup output directories
    results_dir = Path(config.output.results_dir)
    value_dir = ensure_dir(results_dir / "value")
    log_dir = ensure_dir(results_dir / "logs")

    # Add file logging
    log_file = log_dir / "brt_computation.log"
    setup_logging(level=level, log_file=log_file)

    logger.info("=" * 60)
    logger.info("Orbital HJ Reachability - BRT Computation")
    logger.info("=" * 60)

    # Create grid
    logger.info("Creating computational grid...")
    grid = create_grid(config)
    logger.info(f"Grid shape: {grid.shape}")

    # Create dynamics
    logger.info("Setting up CWH dynamics...")
    dynamics = create_dynamics_from_config(
        n=config.dynamics.n,
        u_max=config.dynamics.u_max,
        d_max=config.dynamics.d_max,
    )
    logger.info(f"Mean motion: n = {config.dynamics.n:.6f} rad/s")
    logger.info(f"Control bound: u_max = {config.dynamics.u_max} m/s^2")
    logger.info(f"Disturbance bound: d_max = {config.dynamics.d_max} m/s^2")

    # Create target set
    logger.info("Defining target set...")
    target = create_target_from_config(
        target_type=config.target.type,
        R_KO=config.target.R_KO,
    )
    logger.info(f"Target: {target}")

    # Solve BRT
    logger.info("Computing BRT...")
    final_values, snapshots = solve_brt_from_config(
        grid=grid,
        dynamics=dynamics,
        target_fn=target,
        config=config,
    )

    # Save results
    logger.info("Saving results...")
    save_results(final_values, snapshots, value_dir)

    logger.info("=" * 60)
    logger.info("BRT computation complete!")
    logger.info(f"Results saved to: {value_dir}")
    logger.info("=" * 60)

    return 0


def make_plots() -> int:
    """
    Main entry point for generating plots from saved BRT results.

    Returns:
        Exit code (0 for success).
    """
    parser = argparse.ArgumentParser(
        description="Generate plots from BRT computation results"
    )
    parser.add_argument(
        "-c", "--config",
        type=str,
        default=None,
        help="Path to configuration YAML file",
    )
    parser.add_argument(
        "-i", "--input",
        type=str,
        default=None,
        help="Input directory with value function data",
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="Output directory for figures",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display plots interactively",
    )

    args = parser.parse_args()

    # Setup logging
    import logging
    logger = setup_logging(level=logging.INFO)

    # Load configuration
    config_path = args.config or get_default_config_path()
    logger.info(f"Loading configuration from {config_path}")
    config = load_config(config_path)

    # Determine directories
    results_dir = Path(config.output.results_dir)
    value_dir = args.input or (results_dir / "value")
    figures_dir = args.output or (results_dir / "figures")
    ensure_dir(figures_dir)

    logger.info("=" * 60)
    logger.info("Orbital HJ Reachability - Plot Generation")
    logger.info("=" * 60)

    # Load results
    logger.info(f"Loading results from {value_dir}")
    final_values, snapshots = load_results(value_dir)

    # Recreate grid to get axes
    grid = create_grid(config)
    axes = get_grid_axes(grid)
    x_axis, y_axis, vx_axis, vy_axis = [ax.tolist() for ax in axes]

    import numpy as np
    x_axis = np.array(x_axis)
    y_axis = np.array(y_axis)
    vx_axis = np.array(vx_axis)
    vy_axis = np.array(vy_axis)

    # Generate plots
    logger.info("Generating value function contour plot...")
    plot_value_contours(
        values=final_values,
        x_axis=x_axis,
        y_axis=y_axis,
        title="Value Function (vx=0, vy=0)",
        colormap=config.plotting.colormap,
        n_levels=config.plotting.contour_levels,
        show_zero_level=config.plotting.show_zero_level,
        R_KO=config.target.R_KO,
        save_path=figures_dir / f"value_contours.{config.output.figure_format}",
        dpi=config.output.figure_dpi,
    )

    logger.info("Generating BRT boundary plot...")
    plot_brt_slice(
        values=final_values,
        x_axis=x_axis,
        y_axis=y_axis,
        title="Backward Reachable Tube (vx=0, vy=0)",
        R_KO=config.target.R_KO,
        save_path=figures_dir / f"brt_slice.{config.output.figure_format}",
        dpi=config.output.figure_dpi,
    )

    # Time evolution plot if snapshots exist
    if snapshots:
        logger.info("Generating time evolution plot...")
        plot_time_evolution(
            snapshots=snapshots,
            x_axis=x_axis,
            y_axis=y_axis,
            R_KO=config.target.R_KO,
            save_path=figures_dir / f"time_evolution.{config.output.figure_format}",
            dpi=config.output.figure_dpi,
        )

    # Velocity slices
    vx_slices = config.plotting.velocity_slices.get("vx", [0.0])
    vy_slices = config.plotting.velocity_slices.get("vy", [0.0])

    if len(vx_slices) > 1 or len(vy_slices) > 1:
        logger.info("Generating velocity slice plots...")
        plot_velocity_slices(
            values=final_values,
            x_axis=x_axis,
            y_axis=y_axis,
            vx_axis=vx_axis,
            vy_axis=vy_axis,
            vx_slices=vx_slices,
            vy_slices=vy_slices,
            R_KO=config.target.R_KO,
            save_dir=figures_dir,
            dpi=config.output.figure_dpi,
        )

    logger.info("=" * 60)
    logger.info("Plot generation complete!")
    logger.info(f"Figures saved to: {figures_dir}")
    logger.info("=" * 60)

    if args.show:
        import matplotlib.pyplot as plt
        plt.show()

    return 0


if __name__ == "__main__":
    sys.exit(run_brt())
