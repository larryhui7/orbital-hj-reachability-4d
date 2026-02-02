#!/usr/bin/env python3
"""
Script to compute the Backward Reachable Tube (BRT) for 4D orbital dynamics.

This script:
1. Loads configuration from YAML
2. Sets up the computational grid and CWH dynamics
3. Computes the BRT via Hamilton-Jacobi reachability
4. Saves the value function to disk

Usage:
    python scripts/run_brt.py
    python scripts/run_brt.py --config configs/custom.yaml
    python scripts/run_brt.py --verbose
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from orbital_hj.config import load_config, get_default_config_path
from orbital_hj.dynamics_hj import create_dynamics_from_config
from orbital_hj.grid import create_grid
from orbital_hj.target import create_target_from_config
from orbital_hj.solver import solve_brt_from_config, save_results
from orbital_hj.utils import (
    setup_logging,
    ensure_dir,
    validate_config,
    set_seed,
    format_time,
    compute_grid_memory,
)


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Compute BRT for 4D orbital dynamics",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-c", "--config",
        type=str,
        default=None,
        help="Path to configuration YAML file",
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
        help="Enable verbose/debug output",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and setup without running solver",
    )

    args = parser.parse_args()

    # Setup logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logger = setup_logging(level=level)

    # Load configuration
    config_path = args.config or get_default_config_path()
    logger.info(f"Loading configuration from: {config_path}")

    try:
        config = load_config(config_path)
    except FileNotFoundError as e:
        logger.error(f"Configuration file not found: {e}")
        return 1
    except Exception as e:
        logger.error(f"Error loading configuration: {e}")
        return 1

    # Validate configuration
    errors = validate_config(config)
    if errors:
        logger.error("Configuration validation failed:")
        for error in errors:
            logger.error(f"  - {error}")
        return 1

    # Set deterministic seed early
    set_seed(config.seed)
    logger.info(f"Random seed set to: {config.seed}")

    # Setup output directories
    if args.output:
        results_dir = Path(args.output)
    else:
        results_dir = Path(config.output.results_dir)

    value_dir = ensure_dir(results_dir / "value")
    log_dir = ensure_dir(results_dir / "logs")

    # Add file logging
    log_file = log_dir / "brt_computation.log"
    setup_logging(level=level, log_file=log_file)

    # Print configuration summary
    logger.info("=" * 70)
    logger.info("ORBITAL HJ REACHABILITY - BRT COMPUTATION")
    logger.info("=" * 70)
    logger.info("")
    logger.info("Configuration Summary:")
    logger.info(f"  Grid resolution: {config.grid.N}")
    logger.info(f"  Grid memory: ~{compute_grid_memory(tuple(config.grid.N))}")
    logger.info(f"  Mean motion: n = {config.dynamics.n:.6f} rad/s")
    logger.info(f"  Control bound: u_max = {config.dynamics.u_max} m/s^2")
    logger.info(f"  Disturbance bound: d_max = {config.dynamics.d_max} m/s^2")
    logger.info(f"  Keep-out radius: R_KO = {config.target.R_KO} m")
    logger.info(f"  Time horizon: T = {config.time.T} s")
    logger.info(f"  Time step: dt = {config.time.dt} s")
    logger.info(f"  Solver accuracy: {config.solver.accuracy}")
    logger.info("")

    if args.dry_run:
        logger.info("Dry run mode - skipping solver execution")
        return 0

    # Create grid
    logger.info("Creating computational grid...")
    t_start = time.time()
    grid = create_grid(config)
    logger.info(f"  Grid shape: {grid.shape}")
    logger.info(f"  Grid created in {time.time() - t_start:.2f}s")

    # Create dynamics
    logger.info("Setting up CWH dynamics...")
    dynamics = create_dynamics_from_config(
        n=config.dynamics.n,
        u_max=config.dynamics.u_max,
        d_max=config.dynamics.d_max,
    )

    # Create target set
    logger.info("Defining target set...")
    target = create_target_from_config(
        target_type=config.target.type,
        R_KO=config.target.R_KO,
    )
    logger.info(f"  Target: {target}")

    # Solve BRT
    logger.info("")
    logger.info("Starting BRT computation...")
    logger.info("-" * 70)

    t_start = time.time()
    try:
        final_values, snapshots = solve_brt_from_config(
            grid=grid,
            dynamics=dynamics,
            target_fn=target,
            config=config,
        )
    except Exception as e:
        logger.error(f"BRT computation failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1

    elapsed = time.time() - t_start
    logger.info("-" * 70)
    logger.info(f"BRT computation completed in {format_time(elapsed)}")

    # Save results
    logger.info("")
    logger.info("Saving results...")
    save_results(final_values, snapshots, value_dir)

    logger.info("")
    logger.info("=" * 70)
    logger.info("SUCCESS!")
    logger.info(f"Results saved to: {value_dir}")
    logger.info(f"Log file: {log_file}")
    logger.info("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
