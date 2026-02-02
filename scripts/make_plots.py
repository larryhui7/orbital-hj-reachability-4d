#!/usr/bin/env python3
"""
Script to generate visualization plots from BRT computation results.

This script:
1. Loads saved value function data
2. Generates contour plots and BRT visualizations
3. Saves figures to the results/figures directory

Usage:
    python scripts/make_plots.py
    python scripts/make_plots.py --config configs/custom.yaml
    python scripts/make_plots.py --show
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from orbital_hj.config import load_config, get_default_config_path
from orbital_hj.grid import create_grid, get_grid_axes
from orbital_hj.solver import load_results
from orbital_hj.plotting import (
    plot_value_contours,
    plot_brt_slice,
    plot_time_evolution,
    plot_velocity_slices,
)
from orbital_hj.utils import setup_logging, ensure_dir


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Generate plots from BRT results",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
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
    parser.add_argument(
        "--format",
        type=str,
        default=None,
        choices=["png", "pdf", "svg"],
        help="Output figure format (overrides config)",
    )

    args = parser.parse_args()

    # Setup logging
    logger = setup_logging(level=logging.INFO)

    # Load configuration
    config_path = args.config or get_default_config_path()
    logger.info(f"Loading configuration from: {config_path}")

    try:
        config = load_config(config_path)
    except FileNotFoundError as e:
        logger.error(f"Configuration file not found: {e}")
        return 1

    # Determine directories
    results_dir = Path(config.output.results_dir)
    value_dir = Path(args.input) if args.input else (results_dir / "value")
    figures_dir = Path(args.output) if args.output else (results_dir / "figures")

    ensure_dir(figures_dir)

    # Override format if specified
    fig_format = args.format or config.output.figure_format
    dpi = config.output.figure_dpi

    logger.info("=" * 70)
    logger.info("ORBITAL HJ REACHABILITY - PLOT GENERATION")
    logger.info("=" * 70)
    logger.info("")

    # Check if results exist
    final_path = value_dir / "brt_final.npy"
    if not final_path.exists():
        logger.error(f"Value function not found at: {final_path}")
        logger.error("Run 'python scripts/run_brt.py' first to compute the BRT.")
        return 1

    # Load results
    logger.info(f"Loading results from: {value_dir}")
    final_values, snapshots = load_results(value_dir)
    logger.info(f"  Value function shape: {final_values.shape}")
    logger.info(f"  Snapshots available: {len(snapshots)} time points")

    # Recreate grid to get axes
    logger.info("Reconstructing grid axes...")
    grid = create_grid(config)
    axes = get_grid_axes(grid)
    x_axis = np.array(axes[0])
    y_axis = np.array(axes[1])
    vx_axis = np.array(axes[2])
    vy_axis = np.array(axes[3])

    logger.info("")
    logger.info("Generating plots...")
    logger.info("-" * 70)

    # 1. Value function contours
    logger.info("  [1/4] Value function contour plot...")
    plot_value_contours(
        values=final_values,
        x_axis=x_axis,
        y_axis=y_axis,
        title="Value Function at T (vx=0, vy=0)",
        colormap=config.plotting.colormap,
        n_levels=config.plotting.contour_levels,
        show_zero_level=config.plotting.show_zero_level,
        R_KO=config.target.R_KO,
        save_path=figures_dir / f"value_contours.{fig_format}",
        dpi=dpi,
    )

    # 2. BRT boundary plot
    logger.info("  [2/4] BRT boundary plot...")
    plot_brt_slice(
        values=final_values,
        x_axis=x_axis,
        y_axis=y_axis,
        title=f"Backward Reachable Tube (T={config.time.T}s, vx=0, vy=0)",
        R_KO=config.target.R_KO,
        save_path=figures_dir / f"brt_slice.{fig_format}",
        dpi=dpi,
    )

    # 3. Time evolution
    if snapshots:
        logger.info("  [3/4] Time evolution plot...")
        plot_time_evolution(
            snapshots=snapshots,
            x_axis=x_axis,
            y_axis=y_axis,
            R_KO=config.target.R_KO,
            save_path=figures_dir / f"time_evolution.{fig_format}",
            dpi=dpi,
        )
    else:
        logger.info("  [3/4] Time evolution plot... SKIPPED (no snapshots)")

    # 4. Velocity slices
    vx_slices = config.plotting.velocity_slices.get("vx", [0.0])
    vy_slices = config.plotting.velocity_slices.get("vy", [0.0])

    if len(vx_slices) > 1 or len(vy_slices) > 1:
        logger.info("  [4/4] Velocity slice plots...")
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
            dpi=dpi,
        )
    else:
        logger.info("  [4/4] Velocity slice plots... SKIPPED (single slice configured)")

    logger.info("-" * 70)
    logger.info("")
    logger.info("=" * 70)
    logger.info("SUCCESS!")
    logger.info(f"Figures saved to: {figures_dir}")
    logger.info("=" * 70)

    # Show plots if requested
    if args.show:
        import matplotlib.pyplot as plt
        plt.show()

    return 0


if __name__ == "__main__":
    sys.exit(main())
