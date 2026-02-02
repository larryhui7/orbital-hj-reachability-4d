"""Tests for configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from orbital_hj.config import load_config, Config, get_default_config_path


class TestConfig:
    """Tests for configuration loading."""

    def test_load_default_config(self) -> None:
        """Test loading the default configuration file."""
        config_path = get_default_config_path()
        assert config_path.exists(), f"Default config not found: {config_path}"

        config = load_config(config_path)

        assert isinstance(config, Config)
        assert config.seed == 42
        assert len(config.grid.N) == 4

    def test_config_grid_bounds(self) -> None:
        """Test that grid bounds are properly parsed."""
        config = load_config(get_default_config_path())

        bounds = config.grid.state_bounds
        assert len(bounds) == 4

        # Check x bounds
        x_lo, x_hi = bounds[0]
        assert x_lo < x_hi

    def test_config_dynamics(self) -> None:
        """Test dynamics configuration."""
        config = load_config(get_default_config_path())

        assert config.dynamics.n > 0
        assert config.dynamics.u_max >= 0
        assert config.dynamics.d_max >= 0

    def test_config_time(self) -> None:
        """Test time configuration."""
        config = load_config(get_default_config_path())

        assert config.time.T > 0
        assert config.time.dt > 0
        assert config.time.dt < config.time.T
        assert len(config.time.save_times) > 0

    def test_load_nonexistent_config(self) -> None:
        """Test that loading nonexistent config raises error."""
        with pytest.raises(FileNotFoundError):
            load_config("nonexistent_config.yaml")
