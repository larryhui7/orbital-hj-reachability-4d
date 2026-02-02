"""Tests for utility functions."""

from __future__ import annotations

import numpy as np

from orbital_hj.utils import set_seed, format_time, compute_grid_memory


class TestUtils:
    """Tests for utility functions."""

    def test_set_seed_reproducibility(self) -> None:
        """Test that set_seed produces reproducible results."""
        set_seed(42)
        values1 = np.random.rand(10)

        set_seed(42)
        values2 = np.random.rand(10)

        np.testing.assert_array_equal(values1, values2)

    def test_format_time_seconds(self) -> None:
        """Test time formatting for seconds."""
        assert format_time(30.5) == "30.5s"
        assert format_time(0.5) == "0.5s"

    def test_format_time_minutes(self) -> None:
        """Test time formatting for minutes."""
        result = format_time(120)
        assert "m" in result

    def test_format_time_hours(self) -> None:
        """Test time formatting for hours."""
        result = format_time(7200)
        assert "h" in result

    def test_compute_grid_memory_small(self) -> None:
        """Test memory computation for small grid."""
        result = compute_grid_memory((10, 10, 10, 10))
        assert "KB" in result or "MB" in result

    def test_compute_grid_memory_large(self) -> None:
        """Test memory computation for large grid."""
        result = compute_grid_memory((100, 100, 100, 100))
        assert "GB" in result or "MB" in result
