"""Visualization utilities for BRT results."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)


def plot_value_contours(
    values: NDArray,
    x_axis: NDArray,
    y_axis: NDArray,
    vx_idx: int | None = None,
    vy_idx: int | None = None,
    title: str = "Value Function Contours",
    xlabel: str = "x (m)",
    ylabel: str = "y (m)",
    colormap: str = "viridis",
    n_levels: int = 20,
    show_zero_level: bool = True,
    R_KO: float | None = None,
    figsize: tuple[float, float] = (8, 6),
    save_path: str | Path | None = None,
    dpi: int = 150,
) -> plt.Figure:
    """
    Plot contours of the value function for a 2D slice.

    Takes a 4D value function and plots a 2D slice at specified
    velocity indices.

    Args:
        values: 4D value function array (x, y, vx, vy).
        x_axis: 1D array of x coordinates.
        y_axis: 1D array of y coordinates.
        vx_idx: Index for vx slice (default: middle).
        vy_idx: Index for vy slice (default: middle).
        title: Plot title.
        xlabel: X-axis label.
        ylabel: Y-axis label.
        colormap: Matplotlib colormap name.
        n_levels: Number of contour levels.
        show_zero_level: Whether to highlight the zero level set.
        R_KO: Keep-out radius to overlay (optional).
        figsize: Figure size (width, height) in inches.
        save_path: Path to save figure (optional).
        dpi: Figure DPI for saving.

    Returns:
        Matplotlib figure object.
    """
    # Handle default indices (middle of velocity range)
    if vx_idx is None:
        vx_idx = values.shape[2] // 2
    if vy_idx is None:
        vy_idx = values.shape[3] // 2

    # Extract 2D slice
    slice_2d = values[:, :, vx_idx, vy_idx]

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Create meshgrid for contour plot
    X, Y = np.meshgrid(x_axis, y_axis, indexing="ij")

    # Plot filled contours
    cf = ax.contourf(X, Y, slice_2d, levels=n_levels, cmap=colormap)
    plt.colorbar(cf, ax=ax, label="Value")

    # Overlay zero level set (BRT boundary)
    if show_zero_level:
        cs = ax.contour(X, Y, slice_2d, levels=[0], colors="white", linewidths=2)
        ax.clabel(cs, inline=True, fontsize=8, fmt="BRT")

    # Overlay keep-out zone if specified
    if R_KO is not None:
        circle = plt.Circle((0, 0), R_KO, fill=False, color="red", linewidth=2, linestyle="--")
        ax.add_patch(circle)
        ax.text(0, -R_KO - 20, "Keep-Out", ha="center", color="red", fontsize=10)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save if path provided
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        logger.info(f"Saved figure to {save_path}")

    return fig


def plot_brt_slice(
    values: NDArray,
    x_axis: NDArray,
    y_axis: NDArray,
    vx_idx: int | None = None,
    vy_idx: int | None = None,
    title: str = "Backward Reachable Tube",
    xlabel: str = "x (m)",
    ylabel: str = "y (m)",
    R_KO: float | None = None,
    figsize: tuple[float, float] = (8, 6),
    save_path: str | Path | None = None,
    dpi: int = 150,
) -> plt.Figure:
    """
    Plot the BRT (zero level set only) for a 2D slice.

    Args:
        values: 4D value function array (x, y, vx, vy).
        x_axis: 1D array of x coordinates.
        y_axis: 1D array of y coordinates.
        vx_idx: Index for vx slice (default: middle).
        vy_idx: Index for vy slice (default: middle).
        title: Plot title.
        xlabel: X-axis label.
        ylabel: Y-axis label.
        R_KO: Keep-out radius to overlay (optional).
        figsize: Figure size (width, height) in inches.
        save_path: Path to save figure (optional).
        dpi: Figure DPI for saving.

    Returns:
        Matplotlib figure object.
    """
    if vx_idx is None:
        vx_idx = values.shape[2] // 2
    if vy_idx is None:
        vy_idx = values.shape[3] // 2

    slice_2d = values[:, :, vx_idx, vy_idx]

    fig, ax = plt.subplots(figsize=figsize)

    X, Y = np.meshgrid(x_axis, y_axis, indexing="ij")

    # Fill the BRT region (where value <= 0)
    ax.contourf(X, Y, slice_2d, levels=[-np.inf, 0], colors=["lightcoral"], alpha=0.5)

    # Draw the BRT boundary
    ax.contour(X, Y, slice_2d, levels=[0], colors=["red"], linewidths=2)

    # Overlay keep-out zone
    if R_KO is not None:
        circle = plt.Circle(
            (0, 0), R_KO, fill=True, facecolor="darkred", edgecolor="black",
            linewidth=2, alpha=0.7, label="Keep-Out Zone"
        )
        ax.add_patch(circle)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")

    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        logger.info(f"Saved figure to {save_path}")

    return fig


def plot_time_evolution(
    snapshots: dict[float, NDArray],
    x_axis: NDArray,
    y_axis: NDArray,
    vx_idx: int | None = None,
    vy_idx: int | None = None,
    R_KO: float | None = None,
    figsize: tuple[float, float] = (12, 4),
    save_path: str | Path | None = None,
    dpi: int = 150,
) -> plt.Figure:
    """
    Plot BRT evolution over time as a series of subplots.

    Args:
        snapshots: Dictionary mapping time to value function arrays.
        x_axis: 1D array of x coordinates.
        y_axis: 1D array of y coordinates.
        vx_idx: Index for vx slice (default: middle).
        vy_idx: Index for vy slice (default: middle).
        R_KO: Keep-out radius to overlay (optional).
        figsize: Figure size (width, height) in inches.
        save_path: Path to save figure (optional).
        dpi: Figure DPI for saving.

    Returns:
        Matplotlib figure object.
    """
    times = sorted(snapshots.keys())
    n_plots = len(times)

    if n_plots == 0:
        raise ValueError("No snapshots to plot")

    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    if n_plots == 1:
        axes = [axes]

    # Get a sample to determine vx_idx, vy_idx
    sample = snapshots[times[0]]
    if vx_idx is None:
        vx_idx = sample.shape[2] // 2
    if vy_idx is None:
        vy_idx = sample.shape[3] // 2

    X, Y = np.meshgrid(x_axis, y_axis, indexing="ij")

    for ax, t in zip(axes, times):
        values = snapshots[t]
        slice_2d = values[:, :, vx_idx, vy_idx]

        # Fill BRT region
        ax.contourf(X, Y, slice_2d, levels=[-np.inf, 0], colors=["lightcoral"], alpha=0.5)
        ax.contour(X, Y, slice_2d, levels=[0], colors=["red"], linewidths=1.5)

        if R_KO is not None:
            circle = plt.Circle((0, 0), R_KO, fill=True, facecolor="darkred",
                                edgecolor="black", linewidth=1, alpha=0.7)
            ax.add_patch(circle)

        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(f"t = {t:.0f}s")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        logger.info(f"Saved figure to {save_path}")

    return fig


def plot_velocity_slices(
    values: NDArray,
    x_axis: NDArray,
    y_axis: NDArray,
    vx_axis: NDArray,
    vy_axis: NDArray,
    vx_slices: list[float],
    vy_slices: list[float],
    R_KO: float | None = None,
    save_dir: str | Path | None = None,
    dpi: int = 150,
) -> list[plt.Figure]:
    """
    Generate BRT plots for multiple velocity slices.

    Args:
        values: 4D value function array.
        x_axis, y_axis: Position coordinate arrays.
        vx_axis, vy_axis: Velocity coordinate arrays.
        vx_slices: List of vx values to slice at.
        vy_slices: List of vy values to slice at.
        R_KO: Keep-out radius (optional).
        save_dir: Directory to save figures (optional).
        dpi: Figure DPI.

    Returns:
        List of figure objects.
    """
    figures = []

    for vx_val in vx_slices:
        # Find nearest index
        vx_idx = int(np.argmin(np.abs(vx_axis - vx_val)))
        actual_vx = vx_axis[vx_idx]

        for vy_val in vy_slices:
            vy_idx = int(np.argmin(np.abs(vy_axis - vy_val)))
            actual_vy = vy_axis[vy_idx]

            title = f"BRT Slice: vx={actual_vx:.2f} m/s, vy={actual_vy:.2f} m/s"

            save_path = None
            if save_dir is not None:
                save_dir = Path(save_dir)
                save_path = save_dir / f"brt_vx{actual_vx:.2f}_vy{actual_vy:.2f}.png"

            fig = plot_brt_slice(
                values=values,
                x_axis=x_axis,
                y_axis=y_axis,
                vx_idx=vx_idx,
                vy_idx=vy_idx,
                title=title,
                R_KO=R_KO,
                save_path=save_path,
                dpi=dpi,
            )
            figures.append(fig)

    return figures
