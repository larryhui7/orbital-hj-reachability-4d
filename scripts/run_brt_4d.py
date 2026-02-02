#!/usr/bin/env python3
"""
Run 4D BRT computation for orbital collision avoidance.

This script:
1. Loads configuration from YAML
2. Builds the BRT problem
3. Computes the backward reachable tube using hj_reachability
4. Saves outputs to a timestamped folder

Usage:
    python scripts/run_brt_4d.py
    python scripts/run_brt_4d.py --config configs/custom.yaml
    python scripts/run_brt_4d.py --dry-run  # Quick test with tiny grid
    python scripts/run_brt_4d.py --exp-name my_experiment

Output Structure:
    results/value/{exp_name}_{timestamp}/
    ├── config.yaml           # Copy of configuration
    ├── metadata.json         # Runtime info, versions, git hash
    ├── index.json            # Checkpoint index with file paths
    ├── checkpoints/
    │   ├── V_t0000.npz       # Value function at t=0
    │   ├── V_t0600.npz       # Value function at t=600s
    │   └── ...
    └── logs/
        └── run.log           # Detailed log file
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


# =============================================================================
# Logging setup
# =============================================================================


def setup_logging(log_file: Path | None = None, verbose: bool = False) -> logging.Logger:
    """Configure logging with console and optional file output."""
    logger = logging.getLogger("brt_4d")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.handlers.clear()

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console_fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )
    console.setFormatter(console_fmt)
    logger.addHandler(console)

    # File handler
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(file_fmt)
        logger.addHandler(file_handler)

    return logger


# =============================================================================
# Git utilities
# =============================================================================


def get_git_info() -> dict[str, str | None]:
    """Get git commit hash and status."""
    info: dict[str, str | None] = {
        "commit_hash": None,
        "commit_short": None,
        "branch": None,
        "dirty": None,
    }

    try:
        # Get commit hash
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            info["commit_hash"] = result.stdout.strip()
            info["commit_short"] = info["commit_hash"][:8]

        # Get branch name
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            info["branch"] = result.stdout.strip()

        # Check if dirty
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            info["dirty"] = "yes" if result.stdout.strip() else "no"

    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass

    return info


# =============================================================================
# Version utilities
# =============================================================================


def get_versions() -> dict[str, str]:
    """Get versions of key packages."""
    versions = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }

    try:
        import scipy
        versions["scipy"] = scipy.__version__
    except ImportError:
        pass

    try:
        import jax
        versions["jax"] = jax.__version__
    except ImportError:
        pass

    try:
        import hj_reachability
        versions["hj_reachability"] = getattr(hj_reachability, "__version__", "unknown")
    except ImportError:
        pass

    try:
        import orbital_hj
        versions["orbital_hj"] = orbital_hj.__version__
    except ImportError:
        pass

    return versions


# =============================================================================
# Configuration loading
# =============================================================================


def load_config(config_path: Path, dry_run: bool = False) -> dict[str, Any]:
    """Load and optionally modify configuration for dry run."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    if dry_run and "dry_run" in config:
        # Override with dry run settings
        dry_config = config["dry_run"]

        if "grid" in dry_config:
            config["grid"].update(dry_config["grid"])
        if "time" in dry_config:
            config["time"].update(dry_config["time"])

    return config


# =============================================================================
# Output directory setup
# =============================================================================


def create_output_dir(
    base_dir: Path,
    exp_name: str,
    timestamp: str,
) -> Path:
    """Create timestamped output directory."""
    folder_name = f"{exp_name}_{timestamp}"
    output_dir = base_dir / folder_name

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "checkpoints").mkdir(exist_ok=True)
    (output_dir / "logs").mkdir(exist_ok=True)

    return output_dir


# =============================================================================
# Save utilities
# =============================================================================


def save_checkpoint(
    values: np.ndarray,
    time_value: float,
    output_dir: Path,
    compress: bool = True,
) -> Path:
    """Save a value function checkpoint."""
    checkpoint_dir = output_dir / "checkpoints"

    # Format time as integer seconds for filename
    t_int = int(abs(time_value))
    filename = f"V_t{t_int:04d}.npz"
    filepath = checkpoint_dir / filename

    if compress:
        np.savez_compressed(filepath, values=values, time=time_value)
    else:
        np.savez(filepath, values=values, time=time_value)

    return filepath


def save_index(
    checkpoints: list[dict[str, Any]],
    output_dir: Path,
) -> Path:
    """Save checkpoint index file."""
    index = {
        "n_checkpoints": len(checkpoints),
        "checkpoints": checkpoints,
    }

    index_path = output_dir / "index.json"
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)

    return index_path


def save_metadata(
    metadata: dict[str, Any],
    output_dir: Path,
) -> Path:
    """Save metadata JSON."""
    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    return metadata_path


# =============================================================================
# Main computation
# =============================================================================


def run_brt_computation(
    config: dict[str, Any],
    output_dir: Path,
    logger: logging.Logger,
) -> dict[str, Any]:
    """
    Run the BRT computation and save results.

    Returns:
        Dictionary with computation results and statistics.
    """
    from orbital_hj.problem import (
        BRTConfig,
        OrbitParams,
        ControlParams,
        GridParams,
        TimeParams,
        build_problem,
    )

    # -------------------------------------------------------------------------
    # Build configuration objects
    # -------------------------------------------------------------------------
    logger.info("Building problem configuration...")

    # Orbit
    orbit_cfg = config.get("orbit", {})
    if "n" in orbit_cfg:
        orbit = OrbitParams(n=orbit_cfg["n"])
    elif "altitude_km" in orbit_cfg:
        orbit = OrbitParams.from_altitude_km(orbit_cfg["altitude_km"])
    else:
        orbit = OrbitParams.iss()

    # Control
    control_cfg = config.get("control", {})
    control = ControlParams(
        u_max=control_cfg.get("u_max", 0.01),
        d_max=control_cfg.get("d_max", 0.0),
    )

    # Grid
    grid_cfg = config.get("grid", {})
    grid = GridParams(
        x_bounds=tuple(grid_cfg.get("x_bounds", [-500, 500])),
        y_bounds=tuple(grid_cfg.get("y_bounds", [-500, 500])),
        vx_bounds=tuple(grid_cfg.get("vx_bounds", [-2, 2])),
        vy_bounds=tuple(grid_cfg.get("vy_bounds", [-2, 2])),
        N=tuple(grid_cfg.get("N", [45, 45, 25, 25])),
    )

    # Time
    time_cfg = config.get("time", {})
    checkpoints = time_cfg.get("checkpoints", None)
    if checkpoints is not None:
        checkpoints = tuple(checkpoints)
    time_params = TimeParams(
        T_final=time_cfg.get("T_final", 3600.0),
        dt=time_cfg.get("dt", 5.0),
        checkpoint_times=checkpoints,
    )

    # Keep-out
    keepout_cfg = config.get("keepout", {})
    keepout_radius = keepout_cfg.get("radius", 50.0)
    keepout_center = tuple(keepout_cfg.get("center", [0.0, 0.0]))

    # Solver
    solver_cfg = config.get("solver", {})

    # Build BRTConfig
    brt_config = BRTConfig(
        orbit=orbit,
        keepout_radius=keepout_radius,
        keepout_center=keepout_center,
        control=control,
        time=time_params,
        grid=grid,
        backend=solver_cfg.get("backend", "jax_hj"),
        solver_accuracy=solver_cfg.get("accuracy", "medium"),
        seed=solver_cfg.get("seed", 42),
        problem_name=config.get("name", "brt_orbital_4d"),
    )

    # -------------------------------------------------------------------------
    # Log configuration summary
    # -------------------------------------------------------------------------
    logger.info("=" * 70)
    logger.info("BRT COMPUTATION CONFIGURATION")
    logger.info("=" * 70)
    logger.info(f"Problem name:      {brt_config.problem_name}")
    logger.info(f"Mean motion:       n = {brt_config.n:.6f} rad/s")
    logger.info(f"Orbital period:    T = {orbit.orbital_period:.1f}s "
                f"({orbit.orbital_period / 60:.1f} min)")
    logger.info(f"Keep-out radius:   R_KO = {keepout_radius} m")
    logger.info(f"Control bound:     u_max = {control.u_max} m/s²")
    logger.info(f"Disturbance bound: d_max = {control.d_max} m/s²")
    logger.info(f"Time horizon:      T = {time_params.T_final}s "
                f"({time_params.T_final / 60:.1f} min)")
    logger.info(f"Time step:         dt = {time_params.dt}s")
    logger.info(f"Grid resolution:   {grid.N}")
    logger.info(f"Total grid points: {grid.total_points:,}")
    logger.info(f"Solver accuracy:   {brt_config.solver_accuracy}")
    logger.info("=" * 70)

    # -------------------------------------------------------------------------
    # Build and solve problem
    # -------------------------------------------------------------------------
    logger.info("Building problem...")
    problem = build_problem(brt_config)

    logger.info("Starting BRT computation...")
    logger.info("(This may take a while for large grids)")
    logger.info("-" * 70)

    start_time = time.time()
    solution = problem.solve()
    elapsed = time.time() - start_time

    logger.info("-" * 70)
    logger.info(f"Computation completed in {elapsed:.2f}s ({elapsed / 60:.2f} min)")

    # -------------------------------------------------------------------------
    # Save checkpoints
    # -------------------------------------------------------------------------
    logger.info("Saving checkpoints...")

    checkpoint_info = []

    # Save final value function
    final_path = save_checkpoint(solution.final_values, -brt_config.T_final, output_dir)
    checkpoint_info.append({
        "time": -brt_config.T_final,
        "time_label": f"t=-{brt_config.T_final:.0f}s",
        "file": str(final_path.relative_to(output_dir)),
        "shape": list(solution.final_values.shape),
    })
    logger.info(f"  Saved: {final_path.name} (t=-{brt_config.T_final:.0f}s)")

    # Save snapshots
    for t, values in sorted(solution.snapshots.items()):
        if abs(t - brt_config.T_final) > 1e-6:  # Skip if already saved as final
            filepath = save_checkpoint(np.asarray(values), -t, output_dir)
            checkpoint_info.append({
                "time": -t,
                "time_label": f"t=-{t:.0f}s",
                "file": str(filepath.relative_to(output_dir)),
                "shape": list(values.shape),
            })
            logger.info(f"  Saved: {filepath.name} (t=-{t:.0f}s)")

    # Sort checkpoints by time
    checkpoint_info.sort(key=lambda x: x["time"], reverse=True)

    # Save index
    save_index(checkpoint_info, output_dir)
    logger.info(f"Saved checkpoint index ({len(checkpoint_info)} checkpoints)")

    # -------------------------------------------------------------------------
    # Compute statistics
    # -------------------------------------------------------------------------
    stats = {
        "computation_time_seconds": elapsed,
        "final_value_min": float(solution.final_values.min()),
        "final_value_max": float(solution.final_values.max()),
        "n_checkpoints": len(checkpoint_info),
        "grid_shape": list(grid.N),
        "grid_total_points": grid.total_points,
    }

    logger.info("=" * 70)
    logger.info("COMPUTATION STATISTICS")
    logger.info("=" * 70)
    logger.info(f"Runtime:        {elapsed:.2f}s")
    logger.info(f"Value range:    [{stats['final_value_min']:.4f}, "
                f"{stats['final_value_max']:.4f}]")
    logger.info(f"Checkpoints:    {stats['n_checkpoints']}")
    logger.info("=" * 70)

    return stats


# =============================================================================
# Main entry point
# =============================================================================


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run 4D BRT computation for orbital collision avoidance",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-c", "--config",
        type=str,
        default="configs/brt_orbital_4d.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "-o", "--output-dir",
        type=str,
        default="results/value",
        help="Base output directory",
    )
    parser.add_argument(
        "-e", "--exp-name",
        type=str,
        default=None,
        help="Experiment name (overrides config)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use small grid for quick verification",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # Load configuration
    # -------------------------------------------------------------------------
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Configuration file not found: {config_path}")
        return 1

    config = load_config(config_path, dry_run=args.dry_run)

    # Experiment name
    exp_name = args.exp_name or config.get("name", "brt_4d")
    if args.dry_run:
        exp_name = f"{exp_name}_dryrun"

    # -------------------------------------------------------------------------
    # Create output directory
    # -------------------------------------------------------------------------
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = create_output_dir(Path(args.output_dir), exp_name, timestamp)

    # -------------------------------------------------------------------------
    # Setup logging
    # -------------------------------------------------------------------------
    log_file = output_dir / "logs" / "run.log"
    logger = setup_logging(log_file, verbose=args.verbose)

    logger.info("=" * 70)
    logger.info("4D BRT COMPUTATION FOR ORBITAL COLLISION AVOIDANCE")
    logger.info("=" * 70)
    logger.info(f"Config:     {config_path}")
    logger.info(f"Output:     {output_dir}")
    logger.info(f"Dry run:    {args.dry_run}")
    logger.info(f"Timestamp:  {timestamp}")
    logger.info("=" * 70)

    # -------------------------------------------------------------------------
    # Save config copy
    # -------------------------------------------------------------------------
    config_copy_path = output_dir / "config.yaml"
    shutil.copy(config_path, config_copy_path)

    # Also save the effective config (with dry run modifications)
    effective_config_path = output_dir / "config_effective.yaml"
    with open(effective_config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    logger.info(f"Saved config copy to {config_copy_path.name}")

    # -------------------------------------------------------------------------
    # Gather metadata
    # -------------------------------------------------------------------------
    metadata = {
        "experiment_name": exp_name,
        "timestamp": timestamp,
        "start_time": datetime.now().isoformat(),
        "config_file": str(config_path),
        "output_dir": str(output_dir),
        "dry_run": args.dry_run,
        "git": get_git_info(),
        "versions": get_versions(),
        "config_summary": {
            "grid_N": config["grid"]["N"],
            "time_T_final": config["time"]["T_final"],
            "time_dt": config["time"]["dt"],
            "keepout_radius": config["keepout"]["radius"],
            "control_u_max": config["control"]["u_max"],
            "control_d_max": config["control"]["d_max"],
        },
    }

    # -------------------------------------------------------------------------
    # Run computation
    # -------------------------------------------------------------------------
    try:
        stats = run_brt_computation(config, output_dir, logger)

        # Update metadata with results
        metadata["end_time"] = datetime.now().isoformat()
        metadata["status"] = "success"
        metadata["stats"] = stats

    except Exception as e:
        logger.exception("Computation failed with error:")
        metadata["end_time"] = datetime.now().isoformat()
        metadata["status"] = "failed"
        metadata["error"] = str(e)

        save_metadata(metadata, output_dir)
        return 1

    # -------------------------------------------------------------------------
    # Save metadata
    # -------------------------------------------------------------------------
    save_metadata(metadata, output_dir)
    logger.info(f"Saved metadata to metadata.json")

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    logger.info("")
    logger.info("=" * 70)
    logger.info("COMPLETE")
    logger.info("=" * 70)
    logger.info(f"Results saved to: {output_dir}")
    logger.info("")
    logger.info("Output files:")
    for f in sorted(output_dir.iterdir()):
        if f.is_file():
            logger.info(f"  {f.name}")
    logger.info("  checkpoints/")
    for f in sorted((output_dir / "checkpoints").iterdir()):
        logger.info(f"    {f.name}")
    logger.info("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
