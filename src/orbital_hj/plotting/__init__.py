"""
Plotting utilities for HJ reachability visualization.

This module provides functions for:
- Slicing 4D value functions to 2D for visualization
- Plotting zero level set contours (BRT boundaries)
- Creating publication-quality figures

Submodules
----------
slices
    Functions for extracting 2D slices from higher-dimensional value functions.
contours
    Functions for plotting contours and level sets.

Example Usage
-------------
>>> from orbital_hj.plotting import slice_value_function, plot_zero_levelset_contour
>>> import matplotlib.pyplot as plt
>>>
>>> # Slice 4D value function at vx=0, vy=0
>>> X, Y, V2d = slice_value_function(V, grid, fixed_dims={2: 0.0, 3: 0.0})
>>>
>>> # Plot the zero level set
>>> fig, ax = plt.subplots()
>>> plot_zero_levelset_contour(ax, X, Y, V2d, label="BRT boundary")
>>> plt.show()
"""

from orbital_hj.plotting.slices import (
    slice_value_function,
    get_slice_indices,
    interpolate_slice,
)

from orbital_hj.plotting.contours import (
    plot_zero_levelset_contour,
    plot_filled_contours,
    plot_keepout_zone,
    plot_brt_slice,
    plot_brt_time_evolution,
    plot_velocity_panel,
    create_figure,
    save_figure,
    setup_publication_style,
)

__all__ = [
    # Slicing
    "slice_value_function",
    "get_slice_indices",
    "interpolate_slice",
    # Contours
    "plot_zero_levelset_contour",
    "plot_filled_contours",
    "plot_keepout_zone",
    "plot_brt_slice",
    "plot_brt_time_evolution",
    "plot_velocity_panel",
    "create_figure",
    "save_figure",
    "setup_publication_style",
]
