"""
Contour plotting utilities for reachability visualization.

This module provides publication-quality plotting functions for visualizing
Hamilton-Jacobi reachability results, specifically:
- Zero level set contours (BRT boundaries)
- Filled contour plots of value functions
- Multi-panel comparison figures

Style Guidelines
----------------
All plots follow publication conventions:
- Clear axis labels with units
- Equal aspect ratio for position (x-y) plots
- Consistent color schemes
- Legends when multiple curves shown
- LaTeX-compatible fonts

Functions
---------
plot_zero_levelset_contour
    Plot the V=0 contour (BRT boundary).
plot_filled_contours
    Plot filled contours of value function.
plot_brt_slice
    Complete BRT slice visualization with styling.
create_figure
    Create figure with publication defaults.
save_figure
    Save figure in multiple formats.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.colors import Normalize
from matplotlib.patches import Circle


# =============================================================================
# Style configuration
# =============================================================================

# Publication-quality defaults
PUBLICATION_STYLE = {
    # Figure
    "figure.figsize": (6, 5),
    "figure.dpi": 150,
    "figure.facecolor": "white",
    "figure.autolayout": True,
    # Fonts
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    # Lines
    "lines.linewidth": 1.5,
    "lines.markersize": 6,
    # Axes
    "axes.linewidth": 1.0,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    # Legend
    "legend.framealpha": 0.9,
    "legend.edgecolor": "0.8",
    # Saving
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
}

# Default colors for BRT boundaries at different times
TIME_COLORS = [
    "#1f77b4",  # blue
    "#ff7f0e",  # orange
    "#2ca02c",  # green
    "#d62728",  # red
    "#9467bd",  # purple
    "#8c564b",  # brown
    "#e377c2",  # pink
    "#7f7f7f",  # gray
]

# Linestyles for distinguishing curves
LINESTYLES = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]


def setup_publication_style() -> None:
    """Apply publication-quality matplotlib style settings."""
    plt.rcParams.update(PUBLICATION_STYLE)


# =============================================================================
# Core plotting functions
# =============================================================================


def plot_zero_levelset_contour(
    ax: Axes,
    X: NDArray[np.floating],
    Y: NDArray[np.floating],
    V2d: NDArray[np.floating],
    label: str | None = None,
    linestyle: str = "-",
    color: str | None = None,
    linewidth: float = 2.0,
    level: float = 0.0,
) -> Any:
    """
    Plot the zero level set contour (BRT boundary).

    The zero level set of the value function represents the boundary of
    the backward reachable tube. States inside (V < 0) are unsafe; states
    outside (V > 0) are safe.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to plot on.
    X : ndarray
        2D meshgrid of x-coordinates.
    Y : ndarray
        2D meshgrid of y-coordinates.
    V2d : ndarray
        2D value function array.
    label : str, optional
        Legend label for this contour.
    linestyle : str
        Line style ('-', '--', '-.', etc.).
    color : str, optional
        Line color. If None, uses next in color cycle.
    linewidth : float
        Line width.
    level : float
        Contour level (default 0.0 for BRT boundary).

    Returns
    -------
    contour
        Matplotlib contour object.

    Examples
    --------
    >>> fig, ax = plt.subplots()
    >>> cs = plot_zero_levelset_contour(ax, X, Y, V2d, label="t=0")
    >>> ax.legend()
    """
    contour_kwargs: dict[str, Any] = {
        "levels": [level],
        "linestyles": [linestyle],
        "linewidths": [linewidth],
    }

    if color is not None:
        contour_kwargs["colors"] = [color]

    cs = ax.contour(X, Y, V2d, **contour_kwargs)

    # Add label for legend
    if label is not None:
        # For matplotlib >= 3.8, use get_paths() approach
        # For older versions, use collections
        try:
            # matplotlib >= 3.8
            if hasattr(cs, 'legend_elements'):
                handles, _ = cs.legend_elements()
                if handles:
                    handles[0].set_label(label)
            else:
                # Fallback: create a proxy line for the legend
                from matplotlib.lines import Line2D
                proxy = Line2D([0], [0], color=color if color else cs.colors[0],
                              linestyle=linestyle, linewidth=linewidth, label=label)
                ax.add_line(proxy)
                proxy.set_visible(False)
        except (AttributeError, IndexError):
            # matplotlib < 3.8
            if hasattr(cs, 'collections') and len(cs.collections) > 0:
                cs.collections[0].set_label(label)

    return cs


def plot_filled_contours(
    ax: Axes,
    X: NDArray[np.floating],
    Y: NDArray[np.floating],
    V2d: NDArray[np.floating],
    levels: int | Sequence[float] = 20,
    cmap: str = "RdBu",
    vmin: float | None = None,
    vmax: float | None = None,
    symmetric: bool = True,
    add_colorbar: bool = True,
    colorbar_label: str = "Value function",
) -> tuple[Any, Any | None]:
    """
    Plot filled contours of the value function.

    Creates a filled contour plot showing the continuous value function,
    with optional colorbar. By default uses a symmetric colormap centered
    at zero.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to plot on.
    X : ndarray
        2D meshgrid of x-coordinates.
    Y : ndarray
        2D meshgrid of y-coordinates.
    V2d : ndarray
        2D value function array.
    levels : int or sequence
        Number of contour levels or explicit level values.
    cmap : str
        Colormap name.
    vmin : float, optional
        Minimum value for colormap.
    vmax : float, optional
        Maximum value for colormap.
    symmetric : bool
        If True, make colormap symmetric around zero.
    add_colorbar : bool
        Whether to add a colorbar.
    colorbar_label : str
        Label for colorbar.

    Returns
    -------
    contourf : QuadContourSet
        Filled contour object.
    cbar : Colorbar or None
        Colorbar object if add_colorbar=True.

    Examples
    --------
    >>> fig, ax = plt.subplots()
    >>> cf, cbar = plot_filled_contours(ax, X, Y, V2d)
    """
    # Determine color range
    if symmetric:
        abs_max = max(abs(np.nanmin(V2d)), abs(np.nanmax(V2d)))
        if vmin is None:
            vmin = -abs_max
        if vmax is None:
            vmax = abs_max

    # Create contour levels
    if isinstance(levels, int):
        if vmin is not None and vmax is not None:
            levels = np.linspace(vmin, vmax, levels)

    # Plot filled contours
    cf = ax.contourf(
        X, Y, V2d,
        levels=levels,
        cmap=cmap,
        norm=Normalize(vmin=vmin, vmax=vmax),
        extend="both",
    )

    # Add colorbar
    cbar = None
    if add_colorbar:
        cbar = plt.colorbar(cf, ax=ax, label=colorbar_label, shrink=0.9)

    return cf, cbar


def plot_keepout_zone(
    ax: Axes,
    R_KO: float,
    center: tuple[float, float] = (0.0, 0.0),
    color: str = "red",
    alpha: float = 0.3,
    label: str | None = "Keep-out zone",
    edgecolor: str | None = None,
    linewidth: float = 2.0,
    fill: bool = True,
) -> Circle:
    """
    Plot the keep-out zone as a circle.

    Parameters
    ----------
    ax : Axes
        Matplotlib axes.
    R_KO : float
        Keep-out radius (meters).
    center : tuple
        Center coordinates (x, y).
    color : str
        Fill color.
    alpha : float
        Fill transparency.
    label : str, optional
        Legend label.
    edgecolor : str, optional
        Edge color (defaults to same as fill).
    linewidth : float
        Edge line width.
    fill : bool
        Whether to fill the circle.

    Returns
    -------
    Circle
        The circle patch.
    """
    if edgecolor is None:
        edgecolor = color

    circle = Circle(
        center,
        R_KO,
        facecolor=color if fill else "none",
        edgecolor=edgecolor,
        alpha=alpha if fill else 1.0,
        linewidth=linewidth,
        label=label,
        linestyle="-",
    )
    ax.add_patch(circle)

    return circle


# =============================================================================
# High-level plotting functions
# =============================================================================


def plot_brt_slice(
    X: NDArray[np.floating],
    Y: NDArray[np.floating],
    V2d: NDArray[np.floating],
    xlabel: str = "$x$ (m)",
    ylabel: str = "$y$ (m)",
    title: str | None = None,
    R_KO: float | None = None,
    show_filled: bool = True,
    show_zero_contour: bool = True,
    equal_aspect: bool = True,
    figsize: tuple[float, float] = (7, 6),
    ax: Axes | None = None,
) -> tuple[Figure | None, Axes]:
    """
    Create a complete BRT slice visualization.

    Combines filled contours, zero level set, and optional keep-out zone
    with publication-quality styling.

    Parameters
    ----------
    X : ndarray
        2D meshgrid of x-coordinates.
    Y : ndarray
        2D meshgrid of y-coordinates.
    V2d : ndarray
        2D value function slice.
    xlabel : str
        X-axis label.
    ylabel : str
        Y-axis label.
    title : str, optional
        Plot title.
    R_KO : float, optional
        Keep-out radius to overlay.
    show_filled : bool
        Show filled contours.
    show_zero_contour : bool
        Show V=0 contour.
    equal_aspect : bool
        Use equal aspect ratio (recommended for x-y plots).
    figsize : tuple
        Figure size (width, height) in inches.
    ax : Axes, optional
        Existing axes to use. If None, creates new figure.

    Returns
    -------
    fig : Figure or None
        Figure (None if ax was provided).
    ax : Axes
        The axes with the plot.

    Examples
    --------
    >>> fig, ax = plot_brt_slice(X, Y, V2d, R_KO=50.0)
    >>> plt.savefig("brt_slice.png")
    """
    # Create figure if needed
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    # Plot filled contours
    if show_filled:
        plot_filled_contours(ax, X, Y, V2d, add_colorbar=True)

    # Plot zero level set
    if show_zero_contour:
        plot_zero_levelset_contour(
            ax, X, Y, V2d,
            label="BRT boundary",
            color="black",
            linewidth=2.5,
        )

    # Plot keep-out zone
    if R_KO is not None:
        plot_keepout_zone(ax, R_KO, alpha=0.2)

    # Styling
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)

    if equal_aspect:
        ax.set_aspect("equal")

    ax.legend(loc="upper right")

    if fig is not None:
        fig.tight_layout()

    return fig, ax


def plot_brt_time_evolution(
    slices: list[tuple[NDArray, NDArray, NDArray]],
    times: list[float],
    xlabel: str = "$x$ (m)",
    ylabel: str = "$y$ (m)",
    title: str | None = "BRT Evolution",
    R_KO: float | None = None,
    equal_aspect: bool = True,
    figsize: tuple[float, float] = (8, 7),
    time_unit: str = "s",
) -> tuple[Figure, Axes]:
    """
    Plot BRT evolution over multiple time snapshots.

    Shows how the backward reachable tube grows over time by overlaying
    zero level set contours from different time steps.

    Parameters
    ----------
    slices : list of (X, Y, V2d) tuples
        2D slices at each time.
    times : list of float
        Time values corresponding to each slice.
    xlabel : str
        X-axis label.
    ylabel : str
        Y-axis label.
    title : str, optional
        Plot title.
    R_KO : float, optional
        Keep-out radius to overlay.
    equal_aspect : bool
        Use equal aspect ratio.
    figsize : tuple
        Figure size.
    time_unit : str
        Unit for time in legend ("s" or "min").

    Returns
    -------
    fig : Figure
        The figure.
    ax : Axes
        The axes.
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Plot contours for each time
    for i, ((X, Y, V2d), t) in enumerate(zip(slices, times)):
        color = TIME_COLORS[i % len(TIME_COLORS)]
        linestyle = LINESTYLES[i % len(LINESTYLES)]

        if time_unit == "min":
            label = f"t = {t / 60:.1f} min"
        else:
            label = f"t = {t:.0f} s"

        plot_zero_levelset_contour(
            ax, X, Y, V2d,
            label=label,
            color=color,
            linestyle=linestyle,
            linewidth=2.0,
        )

    # Plot keep-out zone
    if R_KO is not None:
        plot_keepout_zone(ax, R_KO, alpha=0.2)

    # Styling
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)

    if equal_aspect:
        ax.set_aspect("equal")

    ax.legend(loc="upper right")
    fig.tight_layout()

    return fig, ax


def plot_velocity_panel(
    V: NDArray[np.floating],
    grid_axes: tuple[NDArray, NDArray, NDArray, NDArray],
    vx_values: list[float],
    vy_values: list[float],
    R_KO: float | None = None,
    figsize: tuple[float, float] | None = None,
    suptitle: str | None = "BRT Slices at Different Velocities",
) -> tuple[Figure, NDArray]:
    """
    Create a panel of BRT slices at different velocity values.

    Parameters
    ----------
    V : ndarray
        4D value function V[x, y, vx, vy].
    grid_axes : tuple
        (x_axis, y_axis, vx_axis, vy_axis).
    vx_values : list
        Values of vx for each column.
    vy_values : list
        Values of vy for each row.
    R_KO : float, optional
        Keep-out radius.
    figsize : tuple, optional
        Figure size. Auto-computed if None.
    suptitle : str, optional
        Super title.

    Returns
    -------
    fig : Figure
        The figure.
    axes : ndarray
        2D array of axes.
    """
    from orbital_hj.plotting.slices import slice_value_function

    nrows = len(vy_values)
    ncols = len(vx_values)

    if figsize is None:
        figsize = (3.5 * ncols, 3.5 * nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)

    for i, vy in enumerate(vy_values):
        for j, vx in enumerate(vx_values):
            ax = axes[i, j]

            # Get slice at this velocity
            X, Y, V2d = slice_value_function(V, grid_axes, {2: vx, 3: vy})

            # Plot
            plot_filled_contours(ax, X, Y, V2d, add_colorbar=False)
            plot_zero_levelset_contour(ax, X, Y, V2d, color="black", linewidth=1.5)

            if R_KO is not None:
                plot_keepout_zone(ax, R_KO, alpha=0.15, label=None)

            ax.set_aspect("equal")
            ax.set_title(f"$v_x$={vx:.1f}, $v_y$={vy:.1f} m/s", fontsize=10)

            # Only label outer axes
            if i == nrows - 1:
                ax.set_xlabel("$x$ (m)")
            if j == 0:
                ax.set_ylabel("$y$ (m)")

    if suptitle is not None:
        fig.suptitle(suptitle, fontsize=14)

    fig.tight_layout()

    return fig, axes


# =============================================================================
# Figure management
# =============================================================================


def create_figure(
    figsize: tuple[float, float] = (6, 5),
    nrows: int = 1,
    ncols: int = 1,
    **kwargs: Any,
) -> tuple[Figure, Axes | NDArray]:
    """
    Create a figure with publication defaults.

    Parameters
    ----------
    figsize : tuple
        Figure size in inches.
    nrows : int
        Number of subplot rows.
    ncols : int
        Number of subplot columns.
    **kwargs
        Additional arguments to plt.subplots.

    Returns
    -------
    fig : Figure
        The figure.
    axes : Axes or ndarray
        Single axes or array of axes.
    """
    setup_publication_style()

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, **kwargs)

    return fig, axes


def save_figure(
    fig: Figure,
    path: str | Path,
    formats: list[str] | None = None,
    dpi: int = 300,
    close: bool = True,
) -> list[Path]:
    """
    Save figure in multiple formats.

    Parameters
    ----------
    fig : Figure
        The figure to save.
    path : str or Path
        Output path (extension will be replaced).
    formats : list, optional
        List of formats to save. Default: ["png", "pdf"].
    dpi : int
        Resolution for raster formats.
    close : bool
        Whether to close the figure after saving.

    Returns
    -------
    list of Path
        Paths to saved files.

    Examples
    --------
    >>> fig, ax = plt.subplots()
    >>> ax.plot([1, 2, 3])
    >>> paths = save_figure(fig, "results/figures/my_plot")
    >>> # Creates my_plot.png and my_plot.pdf
    """
    if formats is None:
        formats = ["png", "pdf"]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    saved_paths = []
    for fmt in formats:
        output_path = path.with_suffix(f".{fmt}")
        fig.savefig(output_path, format=fmt, dpi=dpi, bbox_inches="tight")
        saved_paths.append(output_path)

    if close:
        plt.close(fig)

    return saved_paths
