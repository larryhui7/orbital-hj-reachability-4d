"""Tests for target set definitions."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
import hj_reachability as hj

from orbital_hj.target import KeepOutTarget, GoalTarget, create_target_from_config


class TestTargetSets:
    """Tests for target set functions."""

    @pytest.fixture
    def simple_grid(self) -> hj.Grid:
        """Create a simple test grid."""
        return hj.Grid.from_lattice_parameters_and_boundary_conditions(
            domain=hj.sets.Box(
                lo=jnp.array([-100.0, -100.0, -1.0, -1.0]),
                hi=jnp.array([100.0, 100.0, 1.0, 1.0]),
            ),
            shape=(21, 21, 5, 5),
        )

    def test_keep_out_target_creation(self) -> None:
        """Test KeepOutTarget instantiation."""
        target = KeepOutTarget(R_KO=50.0)
        assert target.R_KO == 50.0
        assert target.center == (0.0, 0.0)

    def test_keep_out_target_with_center(self) -> None:
        """Test KeepOutTarget with custom center."""
        target = KeepOutTarget(R_KO=50.0, center=(10.0, 20.0))
        assert target.center == (10.0, 20.0)

    def test_keep_out_signed_distance(self, simple_grid: hj.Grid) -> None:
        """Test that keep-out returns correct signed distance."""
        target = KeepOutTarget(R_KO=50.0)
        values = target(simple_grid)

        # Shape should match grid
        assert values.shape == simple_grid.shape

        # At origin (with zero velocity), value should be negative (inside)
        # Find center indices
        center_idx = tuple(s // 2 for s in simple_grid.shape)
        assert values[center_idx] < 0

    def test_goal_target_creation(self) -> None:
        """Test GoalTarget instantiation."""
        target = GoalTarget(R_goal=50.0)
        assert target.R_goal == 50.0

    def test_factory_keep_out(self) -> None:
        """Test factory function for keep-out."""
        target = create_target_from_config("keep_out", R_KO=30.0)
        assert isinstance(target, KeepOutTarget)
        assert target.R_KO == 30.0

    def test_factory_goal(self) -> None:
        """Test factory function for goal."""
        target = create_target_from_config("goal", R_KO=30.0)
        assert isinstance(target, GoalTarget)
        assert target.R_goal == 30.0

    def test_factory_invalid_type(self) -> None:
        """Test factory function with invalid type."""
        with pytest.raises(ValueError, match="Unknown target type"):
            create_target_from_config("invalid_type", R_KO=30.0)
