#!/usr/bin/env python3
"""
Generate publication-quality reachability figures from BRT computation results.

This script loads computed BRT value functions and generates standard figures
for AIAA-style publications:

    Figure A1: x-y contours at zero velocity (vx=0, vy=0), multiple times
    Figure A2: x-y contours at closing velocity (vx=0, vy=-v_c), multiple times
    Figure B1: Velocity-plane contour (vx, vy) at fixed position
    Figure C1: Stacked x-y contours across multiple vy values

Output:
    results/figures/{exp_name}/
    ├── fig_A1_xy_zero_velocity.pdf
    ├── fig_A1_xy_zero_velocity.png
    ├── fig_A2_xy_closing_velocity.pdf
    ├── fig_A2_xy_closing_velocity.png
    ├── fig_B1_velocity_plane.pdf
    ├── fig_B1_velocity_plane.png
    ├── fig_C1_stacked_vy.pdf
    ├── fig_C1_stacked_vy.png
    └── slice_summary.txt

Usage:
    python scripts/make_reachability_figures.py --exp_dir results/value/brt_orbital_4d_20260201_143052
    python scripts/make_reachability_figures.py --exp_dir results/value/brt_orbital_4d_20260201_143052 --time_minutes 0 5 10 15
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
import yaml

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from orbital_hj.plotting import (
    slice_value_function,
    get_slice_indices,
    plot_zero_levelset_contour,
    plot_filled_contours,
    plot_keepout_zone,
    setup_publication_style,
    save_figure,
)
from orbital_hj.plotting.slices import get_axis_label


# =============================================================================
# Logging
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# =============================================================================
# Data classes for tracking slices
# =============================================================================


@dataclass
class SliceInfo:
    """Information about a slice for reproducibility."""
    
    figure_name: str
    fixed_dims: dict[int, float]
    actual_values: dict[int, float]
    grid_indices: dict[int, int]
    time_seconds: float | None = None
    checkpoint_file: str | None = None
    notes: str = ""


@dataclass
class FigureSet:
    """Collection of generated figures and their metadata."""
    
    figures: dict[str, Figure] = field(default_factory=dict)
    slice_infos: list[SliceInfo] = field(default_factory=list)
    
    def add(self, name: str, fig: Figure, info: SliceInfo) -> None:
        """Add a figure with its metadata."""
        self.figures[name] = fig
        self.slice_infos.append(info)


# =============================================================================
# Grid and checkpoint loading
# =============================================================================


def load_experiment(exp_dir: Path) -> dict[str, Any]:
    """
    Load experiment configuration and metadata.
    
    Returns:
        Dictionary with config, metadata, grid_axes, checkpoint_times.
    """
    logger.info(f"Loading experiment from: {exp_dir}")
    
    # Load config
    config_path = exp_dir / "config_effective.yaml"
    if not config_path.exists():
        config_path = exp_dir / "config.yaml"
    
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Load metadata
    metadata_path = exp_dir / "metadata.json"
    metadata = {}
    if metadata_path.exists():
        with open(metadata_path) as f:
            metadata = json.load(f)
    
    # Load index
    index_path = exp_dir / "index.json"
    index = {"checkpoints": []}
    if index_path.exists():
        with open(index_path) as f:
            index = json.load(f)
    
    # Build grid axes
    grid_cfg = config["grid"]
    x_axis = np.linspace(grid_cfg["x_bounds"][0], grid_cfg["x_bounds"][1], grid_cfg["N"][0])
    y_axis = np.linspace(grid_cfg["y_bounds"][0], grid_cfg["y_bounds"][1], grid_cfg["N"][1])
    vx_axis = np.linspace(grid_cfg["vx_bounds"][0], grid_cfg["vx_bounds"][1], grid_cfg["N"][2])
    vy_axis = np.linspace(grid_cfg["vy_bounds"][0], grid_cfg["vy_bounds"][1], grid_cfg["N"][3])
    
    grid_axes = (x_axis, y_axis, vx_axis, vy_axis)
    
    # Extract checkpoint times
    checkpoint_times = []
    for cp in index["checkpoints"]:
        checkpoint_times.append(abs(cp["time"]))  # Store as positive seconds
    
    logger.info(f"  Grid shape: {grid_cfg['N']}")
    logger.info(f"  Checkpoints available: {len(checkpoint_times)}")
    
    return {
        "config": config,
        "metadata": metadata,
        "index": index,
        "grid_axes": grid_axes,
        "checkpoint_times": sorted(checkpoint_times),
        "exp_dir": exp_dir,
    }


def load_checkpoint(exp_dir: Path, time_seconds: float) -> tuple[NDArray, float]:
    """
    Load value function checkpoint closest to requested time.
    
    Args:
        exp_dir: Experiment directory.
        time_seconds: Requested time in seconds (positive).
    
    Returns:
        (values, actual_time) tuple.
    """
    checkpoint_dir = exp_dir / "checkpoints"
    
    # Find closest checkpoint
    available = []
    for f in checkpoint_dir.glob("V_t*.npz"):
        # Extract time from filename (e.g., V_t0600.npz -> 600)
        t_str = f.stem.replace("V_t", "")
        try:
            available.append((int(t_str), f))
        except ValueError:
            continue
    
    if not available:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
    
    # Sort and find closest
    available.sort(key=lambda x: x[0])
    closest_t, closest_file = min(available, key=lambda x: abs(x[0] - time_seconds))
    
    if abs(closest_t - time_seconds) > 1:
        logger.warning(
            f"Requested t={time_seconds}s, using closest available t={closest_t}s"
        )
    
    # Load
    data = np.load(closest_file)
    values = data["values"]
    
    return values, float(closest_t)


def find_nearest_index(axis: NDArray, value: float) -> tuple[int, float]:
    """
    Find nearest grid index for a value.
    
    Returns:
        (index, actual_value) tuple.
    """
    idx = int(np.argmin(np.abs(axis - value)))
    return idx, float(axis[idx])


# =============================================================================
# Figure A1: x-y contours at zero velocity
# =============================================================================


def make_figure_A1(
    exp: dict[str, Any],
    time_minutes: list[float],
    output_dir: Path,
) -> SliceInfo:
    """
    Figure A1: x-y zero-level contours at vx=0, vy=0 for multiple times.
    """
    logger.info("Generating Figure A1: x-y contours at zero velocity")
    
    grid_axes = exp["grid_axes"]
    config = exp["config"]
    R_KO = config["keepout"]["radius"]
    
    # Find slice indices for vx=0, vy=0
    vx_idx, actual_vx = find_nearest_index(grid_axes[2], 0.0)
    vy_idx, actual_vy = find_nearest_index(grid_axes[3], 0.0)
    
    logger.info(f"  Slicing at vx={actual_vx:.3f} m/s (idx={vx_idx}), "
                f"vy={actual_vy:.3f} m/s (idx={vy_idx})")
    
    # Colors for different times
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    linestyles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 2))]
    
    # Create figure
    setup_publication_style()
    fig, ax = plt.subplots(figsize=(7, 6))
    
    time_info = []
    
    for i, t_min in enumerate(time_minutes):
        t_sec = t_min * 60
        V, actual_t = load_checkpoint(exp["exp_dir"], t_sec)
        
        # Slice
        X, Y, V2d = slice_value_function(
            V, grid_axes, fixed_dims={2: actual_vx, 3: actual_vy}
        )
        
        # Plot contour
        color = colors[i % len(colors)]
        linestyle = linestyles[i % len(linestyles)]
        label = f"$t = -{actual_t/60:.0f}$ min"
        
        plot_zero_levelset_contour(
            ax, X, Y, V2d,
            label=label,
            color=color,
            linestyle=linestyle,
            linewidth=2.0,
        )
        
        time_info.append(f"t=-{actual_t:.0f}s (requested -{ t_sec:.0f}s)")
    
    # Add keep-out zone
    plot_keepout_zone(ax, R_KO, alpha=0.2, label="Keep-out zone")
    
    # Styling
    ax.set_xlabel("$x$ (m)")
    ax.set_ylabel("$y$ (m)")
    ax.set_title(f"BRT at $v_x={actual_vx:.2f}$ m/s, $v_y={actual_vy:.2f}$ m/s")
    ax.set_aspect("equal")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    
    fig.tight_layout()
    
    # Save
    save_figure(fig, output_dir / "fig_A1_xy_zero_velocity", formats=["png", "pdf"])
    
    # Record info
    info = SliceInfo(
        figure_name="A1",
        fixed_dims={2: 0.0, 3: 0.0},
        actual_values={2: actual_vx, 3: actual_vy},
        grid_indices={2: vx_idx, 3: vy_idx},
        notes=f"Times: {', '.join(time_info)}",
    )
    
    return info


# =============================================================================
# Figure A2: x-y contours at closing velocity
# =============================================================================


def make_figure_A2(
    exp: dict[str, Any],
    time_minutes: list[float],
    v_close: float,
    output_dir: Path,
) -> SliceInfo:
    """
    Figure A2: x-y zero-level contours at vx=0, vy=-v_c (closing velocity).
    """
    logger.info(f"Generating Figure A2: x-y contours at closing velocity vy=-{v_close} m/s")
    
    grid_axes = exp["grid_axes"]
    config = exp["config"]
    R_KO = config["keepout"]["radius"]
    
    # Find slice indices
    vx_idx, actual_vx = find_nearest_index(grid_axes[2], 0.0)
    vy_idx, actual_vy = find_nearest_index(grid_axes[3], -v_close)
    
    logger.info(f"  Slicing at vx={actual_vx:.3f} m/s (idx={vx_idx}), "
                f"vy={actual_vy:.3f} m/s (idx={vy_idx})")
    
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    linestyles = ["-", "--", "-.", ":"]
    
    setup_publication_style()
    fig, ax = plt.subplots(figsize=(7, 6))
    
    time_info = []
    
    for i, t_min in enumerate(time_minutes):
        t_sec = t_min * 60
        V, actual_t = load_checkpoint(exp["exp_dir"], t_sec)
        
        X, Y, V2d = slice_value_function(
            V, grid_axes, fixed_dims={2: actual_vx, 3: actual_vy}
        )
        
        color = colors[i % len(colors)]
        linestyle = linestyles[i % len(linestyles)]
        label = f"$t = -{actual_t/60:.0f}$ min"
        
        plot_zero_levelset_contour(
            ax, X, Y, V2d,
            label=label,
            color=color,
            linestyle=linestyle,
            linewidth=2.0,
        )
        
        time_info.append(f"t=-{actual_t:.0f}s")
    
    plot_keepout_zone(ax, R_KO, alpha=0.2, label="Keep-out zone")
    
    ax.set_xlabel("$x$ (m)")
    ax.set_ylabel("$y$ (m)")
    ax.set_title(f"BRT at $v_x={actual_vx:.2f}$ m/s, $v_y={actual_vy:.2f}$ m/s (closing)")
    ax.set_aspect("equal")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    
    fig.tight_layout()
    
    save_figure(fig, output_dir / "fig_A2_xy_closing_velocity", formats=["png", "pdf"])
    
    info = SliceInfo(
        figure_name="A2",
        fixed_dims={2: 0.0, 3: -v_close},
        actual_values={2: actual_vx, 3: actual_vy},
        grid_indices={2: vx_idx, 3: vy_idx},
        notes=f"Closing velocity={v_close} m/s. Times: {', '.join(time_info)}",
    )
    
    return info


# =============================================================================
# Figure B1: Velocity-plane contour at fixed position
# =============================================================================


def make_figure_B1(
    exp: dict[str, Any],
    x_pos: float,
    y_pos: float,
    time_minutes: float,
    output_dir: Path,
) -> SliceInfo:
    """
    Figure B1: Velocity-plane contour (vx, vy) at fixed position.
    """
    logger.info(f"Generating Figure B1: velocity plane at x={x_pos}m, y={y_pos}m")
    
    grid_axes = exp["grid_axes"]
    config = exp["config"]
    
    # Find slice indices for position
    x_idx, actual_x = find_nearest_index(grid_axes[0], x_pos)
    y_idx, actual_y = find_nearest_index(grid_axes[1], y_pos)
    
    logger.info(f"  Slicing at x={actual_x:.1f} m (idx={x_idx}), "
                f"y={actual_y:.1f} m (idx={y_idx})")
    
    # Load checkpoint
    t_sec = time_minutes * 60
    V, actual_t = load_checkpoint(exp["exp_dir"], t_sec)
    
    logger.info(f"  Using t=-{actual_t:.0f}s")
    
    # Slice in velocity dimensions
    # Free dims will be 2 (vx) and 3 (vy)
    VX, VY, V2d = slice_value_function(
        V, grid_axes, fixed_dims={0: actual_x, 1: actual_y}
    )
    
    setup_publication_style()
    fig, ax = plt.subplots(figsize=(7, 6))
    
    # Filled contours
    plot_filled_contours(
        ax, VX, VY, V2d,
        cmap="RdBu",
        symmetric=True,
        colorbar_label="Value function $V$",
    )
    
    # Zero contour
    plot_zero_levelset_contour(
        ax, VX, VY, V2d,
        label="BRT boundary ($V=0$)",
        color="black",
        linewidth=2.5,
    )
    
    # Mark origin
    ax.plot(0, 0, "ko", markersize=8, label="Zero velocity")
    
    ax.set_xlabel("$v_x$ (m/s)")
    ax.set_ylabel("$v_y$ (m/s)")
    ax.set_title(f"BRT at $x={actual_x:.0f}$ m, $y={actual_y:.0f}$ m, $t=-{actual_t/60:.0f}$ min")
    ax.set_aspect("equal")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    
    fig.tight_layout()
    
    save_figure(fig, output_dir / "fig_B1_velocity_plane", formats=["png", "pdf"])
    
    info = SliceInfo(
        figure_name="B1",
        fixed_dims={0: x_pos, 1: y_pos},
        actual_values={0: actual_x, 1: actual_y},
        grid_indices={0: x_idx, 1: y_idx},
        time_seconds=actual_t,
        notes=f"Position slice at x={actual_x:.1f}m, y={actual_y:.1f}m",
    )
    
    return info


# =============================================================================
# Figure C1: Stacked x-y contours across vy values
# =============================================================================


def make_figure_C1(
    exp: dict[str, Any],
    vy_values: list[float],
    time_minutes: float,
    output_dir: Path,
) -> SliceInfo:
    """
    Figure C1: Stacked x-y contours across multiple vy values at vx=0.
    """
    logger.info(f"Generating Figure C1: stacked vy slices at t=-{time_minutes} min")
    
    grid_axes = exp["grid_axes"]
    config = exp["config"]
    R_KO = config["keepout"]["radius"]
    
    # Find vx=0 index
    vx_idx, actual_vx = find_nearest_index(grid_axes[2], 0.0)
    
    # Load checkpoint
    t_sec = time_minutes * 60
    V, actual_t = load_checkpoint(exp["exp_dir"], t_sec)
    
    # Colors for different vy values
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(vy_values)))
    
    setup_publication_style()
    fig, ax = plt.subplots(figsize=(8, 7))
    
    vy_info = []
    
    for i, vy_req in enumerate(vy_values):
        vy_idx, actual_vy = find_nearest_index(grid_axes[3], vy_req)
        
        X, Y, V2d = slice_value_function(
            V, grid_axes, fixed_dims={2: actual_vx, 3: actual_vy}
        )
        
        label = f"$v_y = {actual_vy:.2f}$ m/s"
        
        plot_zero_levelset_contour(
            ax, X, Y, V2d,
            label=label,
            color=colors[i],
            linewidth=2.0,
        )
        
        vy_info.append(f"vy={actual_vy:.3f} (requested {vy_req:.2f}, idx={vy_idx})")
    
    plot_keepout_zone(ax, R_KO, alpha=0.15, label="Keep-out zone")
    
    ax.set_xlabel("$x$ (m)")
    ax.set_ylabel("$y$ (m)")
    ax.set_title(f"BRT at $v_x={actual_vx:.2f}$ m/s, $t=-{actual_t/60:.0f}$ min")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    
    fig.tight_layout()
    
    save_figure(fig, output_dir / "fig_C1_stacked_vy", formats=["png", "pdf"])
    
    info = SliceInfo(
        figure_name="C1",
        fixed_dims={2: 0.0},
        actual_values={2: actual_vx},
        grid_indices={2: vx_idx},
        time_seconds=actual_t,
        notes=f"vy slices: {'; '.join(vy_info)}",
    )
    
    return info


# =============================================================================
# Figure C2 (bonus): Subplots for different vy values
# =============================================================================


def make_figure_C2(
    exp: dict[str, Any],
    vy_values: list[float],
    time_minutes: float,
    output_dir: Path,
) -> SliceInfo:
    """
    Figure C2: Subplot panel for different vy values at vx=0.
    """
    logger.info(f"Generating Figure C2: vy subplot panel at t=-{time_minutes} min")
    
    grid_axes = exp["grid_axes"]
    config = exp["config"]
    R_KO = config["keepout"]["radius"]
    
    vx_idx, actual_vx = find_nearest_index(grid_axes[2], 0.0)
    
    t_sec = time_minutes * 60
    V, actual_t = load_checkpoint(exp["exp_dir"], t_sec)
    
    n_plots = len(vy_values)
    ncols = min(3, n_plots)
    nrows = (n_plots + ncols - 1) // ncols
    
    setup_publication_style()
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(4 * ncols, 4 * nrows),
        squeeze=False,
    )
    axes_flat = axes.flatten()
    
    vy_info = []
    
    for i, vy_req in enumerate(vy_values):
        ax = axes_flat[i]
        vy_idx, actual_vy = find_nearest_index(grid_axes[3], vy_req)
        
        X, Y, V2d = slice_value_function(
            V, grid_axes, fixed_dims={2: actual_vx, 3: actual_vy}
        )
        
        # Filled contour
        plot_filled_contours(ax, X, Y, V2d, add_colorbar=False, cmap="RdBu")
        plot_zero_levelset_contour(ax, X, Y, V2d, color="black", linewidth=1.5)
        plot_keepout_zone(ax, R_KO, alpha=0.2, label=None)
        
        ax.set_xlabel("$x$ (m)")
        ax.set_ylabel("$y$ (m)")
        ax.set_title(f"$v_y = {actual_vy:.2f}$ m/s", fontsize=11)
        ax.set_aspect("equal")
        
        vy_info.append(f"vy={actual_vy:.3f} (idx={vy_idx})")
    
    # Hide extra axes
    for i in range(n_plots, len(axes_flat)):
        axes_flat[i].set_visible(False)
    
    fig.suptitle(
        f"BRT at $v_x={actual_vx:.2f}$ m/s, $t=-{actual_t/60:.0f}$ min",
        fontsize=13,
    )
    fig.tight_layout()
    
    save_figure(fig, output_dir / "fig_C2_vy_subplots", formats=["png", "pdf"])
    
    info = SliceInfo(
        figure_name="C2",
        fixed_dims={2: 0.0},
        actual_values={2: actual_vx},
        grid_indices={2: vx_idx},
        time_seconds=actual_t,
        notes=f"Subplot panel. {'; '.join(vy_info)}",
    )
    
    return info


# =============================================================================
# Summary generation
# =============================================================================


def write_summary(
    slice_infos: list[SliceInfo],
    exp: dict[str, Any],
    output_dir: Path,
) -> None:
    """Write a summary file describing all slices."""
    summary_path = output_dir / "slice_summary.txt"
    
    config = exp["config"]
    grid_cfg = config["grid"]
    
    with open(summary_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("REACHABILITY FIGURES - SLICE SUMMARY\n")
        f.write("=" * 70 + "\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n")
        f.write(f"Experiment: {exp['exp_dir']}\n")
        f.write("\n")
        
        f.write("-" * 70 + "\n")
        f.write("GRID CONFIGURATION\n")
        f.write("-" * 70 + "\n")
        f.write(f"Shape: {grid_cfg['N']}\n")
        f.write(f"x bounds: {grid_cfg['x_bounds']} m\n")
        f.write(f"y bounds: {grid_cfg['y_bounds']} m\n")
        f.write(f"vx bounds: {grid_cfg['vx_bounds']} m/s\n")
        f.write(f"vy bounds: {grid_cfg['vy_bounds']} m/s\n")
        f.write(f"Keep-out radius: {config['keepout']['radius']} m\n")
        f.write("\n")
        
        f.write("-" * 70 + "\n")
        f.write("GRID AXES\n")
        f.write("-" * 70 + "\n")
        for i, (name, axis) in enumerate(zip(
            ["x", "y", "vx", "vy"], exp["grid_axes"]
        )):
            f.write(f"Dim {i} ({name}): {len(axis)} points, "
                    f"[{axis[0]:.4f}, {axis[-1]:.4f}], "
                    f"step={axis[1]-axis[0]:.4f}\n")
        f.write("\n")
        
        f.write("-" * 70 + "\n")
        f.write("FIGURE SLICES\n")
        f.write("-" * 70 + "\n")
        
        for info in slice_infos:
            f.write(f"\nFigure {info.figure_name}:\n")
            f.write(f"  Requested fixed dims: {info.fixed_dims}\n")
            f.write(f"  Actual values:        {info.actual_values}\n")
            f.write(f"  Grid indices:         {info.grid_indices}\n")
            if info.time_seconds is not None:
                f.write(f"  Time: t=-{info.time_seconds}s\n")
            if info.notes:
                f.write(f"  Notes: {info.notes}\n")
        
        f.write("\n" + "=" * 70 + "\n")
        f.write("END OF SUMMARY\n")
        f.write("=" * 70 + "\n")
    
    logger.info(f"Wrote slice summary to {summary_path}")


# =============================================================================
# Main
# =============================================================================


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate publication reachability figures from BRT results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    
    parser.add_argument(
        "--exp_dir",
        type=str,
        required=True,
        help="Path to experiment directory (e.g., results/value/brt_orbital_4d_...)",
    )
    parser.add_argument(
        "--time_minutes",
        type=float,
        nargs="+",
        default=[0, 5, 10, 15],
        help="Time values in minutes for time-evolution plots (default: 0 5 10 15)",
    )
    parser.add_argument(
        "--v_close",
        type=float,
        default=1.0,
        help="Closing velocity for Figure A2 in m/s (default: 1.0)",
    )
    parser.add_argument(
        "--position_x",
        type=float,
        default=200.0,
        help="x position for Figure B1 in meters (default: 200)",
    )
    parser.add_argument(
        "--position_y",
        type=float,
        default=500.0,
        help="y position for Figure B1 in meters (default: 500)",
    )
    parser.add_argument(
        "--position_time",
        type=float,
        default=10.0,
        help="Time for Figure B1 in minutes (default: 10)",
    )
    parser.add_argument(
        "--vy_values",
        type=float,
        nargs="+",
        default=[-1.0, -0.5, 0.0, 0.5, 1.0],
        help="vy values for Figure C1 in m/s (default: -1 -0.5 0 0.5 1)",
    )
    parser.add_argument(
        "--vy_time",
        type=float,
        default=10.0,
        help="Time for Figure C1 in minutes (default: 10)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (default: results/figures/{exp_name})",
    )
    parser.add_argument(
        "--skip",
        type=str,
        nargs="*",
        choices=["A1", "A2", "B1", "C1", "C2"],
        default=[],
        help="Figures to skip",
    )
    
    args = parser.parse_args()
    
    # Validate experiment directory
    exp_dir = Path(args.exp_dir)
    if not exp_dir.exists():
        logger.error(f"Experiment directory not found: {exp_dir}")
        return 1
    
    # Determine output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        exp_name = exp_dir.name
        output_dir = Path("results/figures") / exp_name
    
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {output_dir}")
    
    # Load experiment
    try:
        exp = load_experiment(exp_dir)
    except Exception as e:
        logger.error(f"Failed to load experiment: {e}")
        return 1
    
    # Generate figures
    slice_infos = []
    
    try:
        if "A1" not in args.skip:
            info = make_figure_A1(exp, args.time_minutes, output_dir)
            slice_infos.append(info)
        
        if "A2" not in args.skip:
            info = make_figure_A2(exp, args.time_minutes, args.v_close, output_dir)
            slice_infos.append(info)
        
        if "B1" not in args.skip:
            info = make_figure_B1(
                exp, args.position_x, args.position_y, args.position_time, output_dir
            )
            slice_infos.append(info)
        
        if "C1" not in args.skip:
            info = make_figure_C1(exp, args.vy_values, args.vy_time, output_dir)
            slice_infos.append(info)
        
        if "C2" not in args.skip:
            info = make_figure_C2(exp, args.vy_values, args.vy_time, output_dir)
            slice_infos.append(info)
        
    except Exception as e:
        logger.exception(f"Error generating figures: {e}")
        return 1
    
    # Write summary
    write_summary(slice_infos, exp, output_dir)
    
    # Final summary
    logger.info("")
    logger.info("=" * 50)
    logger.info("FIGURE GENERATION COMPLETE")
    logger.info("=" * 50)
    logger.info(f"Generated {len(slice_infos)} figures in {output_dir}")
    logger.info("")
    for f in sorted(output_dir.glob("fig_*.png")):
        logger.info(f"  {f.name}")
    logger.info("")
    logger.info("See slice_summary.txt for detailed slice information.")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
