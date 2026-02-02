"""Tests for the plotting subpackage."""

from __future__ import annotations

import numpy as np
import pytest

from orbital_hj.plotting.slices import (
    slice_value_function,
    get_slice_indices,
    get_slice_info,
    get_axis_label,
)
from orbital_hj.plotting.contours import (
    setup_publication_style,
    save_figure,
)


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def grid_axes_2d() -> tuple[np.ndarray, np.ndarray]:
    """Simple 2D grid axes."""
    x = np.linspace(-10, 10, 21)
    y = np.linspace(-5, 5, 11)
    return (x, y)


@pytest.fixture
def grid_axes_4d() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """4D grid axes for orbital dynamics."""
    x = np.linspace(-500, 500, 25)
    y = np.linspace(-500, 500, 25)
    vx = np.linspace(-2, 2, 15)
    vy = np.linspace(-2, 2, 15)
    return (x, y, vx, vy)


@pytest.fixture
def value_function_4d(grid_axes_4d) -> np.ndarray:
    """4D value function (signed distance to sphere)."""
    x, y, vx, vy = grid_axes_4d
    X, Y, VX, VY = np.meshgrid(x, y, vx, vy, indexing="ij")
    # Signed distance to a sphere of radius 100m (independent of velocity)
    R = 100.0
    V = np.sqrt(X**2 + Y**2) - R
    return V


# =============================================================================
# Test get_slice_indices
# =============================================================================


class TestGetSliceIndices:
    """Tests for get_slice_indices."""

    def test_finds_exact_value(self, grid_axes_2d):
        """Should find exact index when value is on grid."""
        indices = get_slice_indices(grid_axes_2d, {0: 0.0})
        # x = 0 is at index 10 (middle of 21 points from -10 to 10)
        assert indices[0] == 10

    def test_finds_nearest_value(self, grid_axes_2d):
        """Should find nearest index for off-grid value."""
        indices = get_slice_indices(grid_axes_2d, {0: 2.3})
        # x = 2.3 is nearest to x = 2.0 at index 12
        assert indices[0] == 12

    def test_multiple_dimensions(self, grid_axes_4d):
        """Should handle multiple fixed dimensions."""
        indices = get_slice_indices(grid_axes_4d, {2: 0.0, 3: 0.0})
        # vx = 0 and vy = 0 should be at middle indices
        assert 2 in indices
        assert 3 in indices

    def test_invalid_dimension(self, grid_axes_2d):
        """Should raise for invalid dimension."""
        with pytest.raises(ValueError, match="Invalid dimension"):
            get_slice_indices(grid_axes_2d, {5: 0.0})


# =============================================================================
# Test slice_value_function
# =============================================================================


class TestSliceValueFunction:
    """Tests for slice_value_function."""

    def test_returns_correct_shape(self, value_function_4d, grid_axes_4d):
        """Slice should have 2D shape matching free dimensions."""
        X, Y, V2d = slice_value_function(
            value_function_4d, grid_axes_4d, {2: 0.0, 3: 0.0}
        )

        # Free dims are 0 (25 pts) and 1 (25 pts)
        assert V2d.shape == (25, 25)
        assert X.shape == (25, 25)
        assert Y.shape == (25, 25)

    def test_meshgrid_consistency(self, value_function_4d, grid_axes_4d):
        """X and Y should form proper meshgrid."""
        X, Y, V2d = slice_value_function(
            value_function_4d, grid_axes_4d, {2: 0.0, 3: 0.0}
        )

        # First row of X should be all same value
        assert np.allclose(X[0, :], X[0, 0])

        # First column of Y should be all same value
        assert np.allclose(Y[:, 0], Y[0, 0])

    def test_velocity_slice(self, value_function_4d, grid_axes_4d):
        """Should correctly slice velocity dimensions."""
        X, Y, V2d = slice_value_function(
            value_function_4d, grid_axes_4d, {0: 0.0, 1: 0.0}
        )

        # Free dims are 2 (15 pts) and 3 (15 pts)
        assert V2d.shape == (15, 15)

    def test_value_preservation(self, value_function_4d, grid_axes_4d):
        """Sliced values should match original at slice location."""
        X, Y, V2d = slice_value_function(
            value_function_4d, grid_axes_4d, {2: 0.0, 3: 0.0}
        )

        # Get indices for vx=0, vy=0
        vx_idx = 15 // 2  # middle of 15 points
        vy_idx = 15 // 2

        # Check a few values
        assert np.allclose(V2d[0, 0], value_function_4d[0, 0, vx_idx, vy_idx])
        assert np.allclose(V2d[12, 12], value_function_4d[12, 12, vx_idx, vy_idx])

    def test_wrong_fixed_dims_count(self, value_function_4d, grid_axes_4d):
        """Should raise if not fixing exactly N-2 dimensions."""
        with pytest.raises(ValueError, match="fix exactly"):
            slice_value_function(
                value_function_4d, grid_axes_4d, {2: 0.0}
            )

    def test_grid_length_mismatch(self, value_function_4d):
        """Should raise if grid axes don't match V dimensions."""
        short_axes = (np.linspace(0, 1, 5),) * 3  # Only 3 axes
        with pytest.raises(ValueError, match="must match"):
            slice_value_function(value_function_4d, short_axes, {0: 0.0})


# =============================================================================
# Test get_slice_info
# =============================================================================


class TestGetSliceInfo:
    """Tests for get_slice_info."""

    def test_returns_labels(self, grid_axes_4d):
        """Should return axis labels for free dimensions."""
        info = get_slice_info(grid_axes_4d, {2: 0.0, 3: 0.0})

        assert info["free_dims"] == (0, 1)
        assert "$x$" in info["xlabel"]
        assert "$y$" in info["ylabel"]

    def test_title_suffix(self, grid_axes_4d):
        """Should create descriptive title suffix."""
        info = get_slice_info(grid_axes_4d, {2: 0.5, 3: -0.5})

        assert "v_x" in info["title_suffix"]
        assert "v_y" in info["title_suffix"]


# =============================================================================
# Test get_axis_label
# =============================================================================


class TestGetAxisLabel:
    """Tests for get_axis_label."""

    def test_with_units(self):
        """Should include units by default."""
        label = get_axis_label(0)
        assert "m" in label
        assert "$x$" in label

    def test_without_units(self):
        """Should omit units when requested."""
        label = get_axis_label(0, include_units=False)
        assert "m" not in label
        assert "$x$" in label

    def test_velocity_labels(self):
        """Should handle velocity dimensions."""
        assert "m/s" in get_axis_label(2)
        assert "m/s" in get_axis_label(3)

    def test_unknown_dimension(self):
        """Should return generic label for unknown dimension."""
        label = get_axis_label(99)
        assert "dim_99" in label


# =============================================================================
# Test publication style
# =============================================================================


class TestPublicationStyle:
    """Tests for style setup."""

    def test_setup_runs(self):
        """Should run without error."""
        setup_publication_style()


# =============================================================================
# Test save_figure
# =============================================================================


class TestSaveFigure:
    """Tests for save_figure."""

    def test_creates_files(self, tmp_path):
        """Should create PNG and PDF files."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.plot([1, 2, 3])

        paths = save_figure(
            fig,
            tmp_path / "test_fig",
            formats=["png", "pdf"],
            close=True,
        )

        assert len(paths) == 2
        assert (tmp_path / "test_fig.png").exists()
        assert (tmp_path / "test_fig.pdf").exists()

    def test_creates_parent_dirs(self, tmp_path):
        """Should create parent directories."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.plot([1, 2, 3])

        nested_path = tmp_path / "nested" / "dir" / "fig"
        paths = save_figure(fig, nested_path, formats=["png"])

        assert (tmp_path / "nested" / "dir" / "fig.png").exists()
