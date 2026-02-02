"""
Smoke tests for the HJ reachability backend.

These tests verify that:
1. The backend can be imported
2. A minimal 2D problem can be solved quickly
3. The BRTSolution class works correctly

Run with: pytest tests/test_backend_import.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

# Check if backend is available before running tests
try:
    import jax
    import hj_reachability as hj

    HJ_AVAILABLE = True
except ImportError:
    HJ_AVAILABLE = False


@pytest.mark.skipif(not HJ_AVAILABLE, reason="hj_reachability not installed")
class TestBackendImport:
    """Tests for backend module imports."""

    def test_import_backend_module(self) -> None:
        """Test that the backend module can be imported."""
        from orbital_hj import backend

        assert hasattr(backend, "BRTConfig")
        assert hasattr(backend, "BRTSolution")
        assert hasattr(backend, "compute_brt_value_function")

    def test_import_config_classes(self) -> None:
        """Test that configuration classes can be imported."""
        from orbital_hj.backend import (
            GridConfig,
            DynamicsConfig,
            SolverConfig,
            BRTConfig,
        )

        # Verify they are dataclasses
        assert hasattr(GridConfig, "__dataclass_fields__")
        assert hasattr(DynamicsConfig, "__dataclass_fields__")
        assert hasattr(SolverConfig, "__dataclass_fields__")
        assert hasattr(BRTConfig, "__dataclass_fields__")

    def test_check_backend_available(self) -> None:
        """Test the backend availability check function."""
        from orbital_hj.backend import check_backend_available, get_backend_version

        assert check_backend_available() is True
        version = get_backend_version()
        assert version != "unavailable"

    def test_grid_config_validation(self) -> None:
        """Test GridConfig validation."""
        from orbital_hj.backend import GridConfig

        # Valid config
        config = GridConfig(
            bounds=[(-1.0, 1.0), (-1.0, 1.0)],
            shape=(11, 11),
        )
        assert config.ndim == 2
        assert config.total_points == 121

        # Invalid: mismatched lengths
        with pytest.raises(ValueError, match="bounds length"):
            GridConfig(bounds=[(-1.0, 1.0)], shape=(11, 11))

        # Invalid: lo >= hi
        with pytest.raises(ValueError, match="lo.*must be < hi"):
            GridConfig(bounds=[(1.0, -1.0), (-1.0, 1.0)], shape=(11, 11))

    def test_solver_config_validation(self) -> None:
        """Test SolverConfig validation."""
        from orbital_hj.backend import SolverConfig

        # Valid config
        config = SolverConfig(time_horizon=1.0, time_step=0.1)
        assert config.accuracy == "medium"

        # Invalid: negative time horizon
        with pytest.raises(ValueError, match="time_horizon must be positive"):
            SolverConfig(time_horizon=-1.0, time_step=0.1)

        # Invalid: time_step > time_horizon
        with pytest.raises(ValueError, match="time_step must be <= time_horizon"):
            SolverConfig(time_horizon=0.1, time_step=1.0)


@pytest.mark.skipif(not HJ_AVAILABLE, reason="hj_reachability not installed")
class TestMinimal2DProblem:
    """
    Smoke test with a minimal 2D problem.

    This test runs a small double integrator problem to verify
    the full pipeline works correctly.
    """

    def test_double_integrator_dynamics(self) -> None:
        """Test that double integrator dynamics can be created."""
        from orbital_hj.backend.hj_jax import create_double_integrator_dynamics

        dynamics = create_double_integrator_dynamics(u_max=1.0)
        assert dynamics is not None

    def test_sphere_target(self) -> None:
        """Test that sphere target can be created."""
        from orbital_hj.backend.hj_jax import create_sphere_target

        target_fn = create_sphere_target(radius=0.5)
        assert callable(target_fn)

    def test_minimal_brt_computation(self) -> None:
        """
        Run a minimal 2D BRT computation.

        This is a smoke test to verify the pipeline works.
        Uses a very coarse grid and short time horizon for speed.
        """
        from orbital_hj.backend import (
            BRTConfig,
            GridConfig,
            DynamicsConfig,
            SolverConfig,
            compute_brt_value_function,
        )
        from orbital_hj.backend.hj_jax import (
            create_double_integrator_dynamics,
            create_sphere_target,
        )

        # Create a very small 2D problem
        grid_config = GridConfig(
            bounds=[(-2.0, 2.0), (-2.0, 2.0)],
            shape=(21, 21),  # Small grid for speed
        )

        # Get dynamics class
        dynamics = create_double_integrator_dynamics(u_max=1.0, d_max=0.0)

        dynamics_config = DynamicsConfig(
            dynamics_class=type(dynamics),
            params={"u_max": 1.0, "d_max": 0.0},
        )

        solver_config = SolverConfig(
            time_horizon=0.5,  # Short horizon
            time_step=0.1,
            accuracy="low",  # Fast computation
            seed=42,
        )

        target_fn = create_sphere_target(radius=0.5)

        config = BRTConfig(
            grid=grid_config,
            dynamics=dynamics_config,
            solver=solver_config,
            target_function=target_fn,
            problem_name="smoke_test_2d",
        )

        # Run computation
        solution = compute_brt_value_function(config)

        # Verify solution structure
        assert solution.final_values.shape == (21, 21)
        assert len(solution.times) > 1
        assert solution.values.shape[0] == len(solution.times)
        assert "computation_time_seconds" in solution.metadata
        assert solution.metadata["backend"] == "hj_reachability"

    def test_solution_slicing(self) -> None:
        """Test BRTSolution slicing methods."""
        from orbital_hj.backend import (
            BRTConfig,
            GridConfig,
            DynamicsConfig,
            SolverConfig,
            compute_brt_value_function,
        )
        from orbital_hj.backend.hj_jax import (
            create_double_integrator_dynamics,
            create_sphere_target,
        )

        # Create minimal problem
        grid_config = GridConfig(
            bounds=[(-2.0, 2.0), (-2.0, 2.0)],
            shape=(11, 11),
        )

        dynamics = create_double_integrator_dynamics(u_max=1.0)
        dynamics_config = DynamicsConfig(
            dynamics_class=type(dynamics),
            params={"u_max": 1.0, "d_max": 0.0},
        )

        solver_config = SolverConfig(
            time_horizon=0.2,
            time_step=0.1,
            accuracy="low",
            save_times=[0.0, 0.1, 0.2],
        )

        config = BRTConfig(
            grid=grid_config,
            dynamics=dynamics_config,
            solver=solver_config,
            target_function=create_sphere_target(radius=0.5),
        )

        solution = compute_brt_value_function(config)

        # Test axis extraction
        axes = solution.get_axes()
        assert len(axes) == 2
        assert len(axes[0]) == 11
        assert len(axes[1]) == 11

        # Test 2D slicing (for 2D problem, this returns the full array)
        ax1, ax2, values_2d = solution.slice_2d(0, 1)
        assert values_2d.shape == (11, 11)

    def test_solution_interpolation(self) -> None:
        """Test BRTSolution interpolation methods."""
        from orbital_hj.backend import (
            BRTConfig,
            GridConfig,
            DynamicsConfig,
            SolverConfig,
            compute_brt_value_function,
        )
        from orbital_hj.backend.hj_jax import (
            create_double_integrator_dynamics,
            create_sphere_target,
        )

        # Create minimal problem
        grid_config = GridConfig(
            bounds=[(-2.0, 2.0), (-2.0, 2.0)],
            shape=(11, 11),
        )

        dynamics = create_double_integrator_dynamics(u_max=1.0)
        dynamics_config = DynamicsConfig(
            dynamics_class=type(dynamics),
            params={"u_max": 1.0, "d_max": 0.0},
        )

        config = BRTConfig(
            grid=grid_config,
            dynamics=dynamics_config,
            solver=SolverConfig(time_horizon=0.2, time_step=0.1, accuracy="low"),
            target_function=create_sphere_target(radius=0.5),
        )

        solution = compute_brt_value_function(config)

        # Test interpolation at query points
        query_points = np.array([
            [0.0, 0.0],   # Origin (inside target)
            [1.5, 0.0],   # Far from target
            [0.3, 0.3],   # Near boundary
        ])

        values = solution.interpolate(query_points)
        assert values.shape == (3,)

        # Test is_in_brt
        in_brt = solution.is_in_brt(query_points)
        assert in_brt.shape == (3,)
        assert in_brt.dtype == bool


@pytest.mark.skipif(not HJ_AVAILABLE, reason="hj_reachability not installed")
class TestSolutionIO:
    """Tests for BRTSolution save/load functionality."""

    def test_save_and_load(self, tmp_path) -> None:
        """Test saving and loading a BRT solution."""
        from orbital_hj.backend import (
            BRTConfig,
            BRTSolution,
            GridConfig,
            DynamicsConfig,
            SolverConfig,
            compute_brt_value_function,
        )
        from orbital_hj.backend.hj_jax import (
            create_double_integrator_dynamics,
            create_sphere_target,
        )

        # Create and solve minimal problem
        grid_config = GridConfig(
            bounds=[(-2.0, 2.0), (-2.0, 2.0)],
            shape=(11, 11),
        )

        dynamics = create_double_integrator_dynamics(u_max=1.0)
        config = BRTConfig(
            grid=grid_config,
            dynamics=DynamicsConfig(
                dynamics_class=type(dynamics),
                params={"u_max": 1.0, "d_max": 0.0},
            ),
            solver=SolverConfig(time_horizon=0.2, time_step=0.1, accuracy="low"),
            target_function=create_sphere_target(radius=0.5),
        )

        solution = compute_brt_value_function(config)

        # Save
        saved_files = solution.save(tmp_path, prefix="test")
        assert "final_values" in saved_files
        assert "metadata" in saved_files
        assert "grid_info" in saved_files

        # Load
        loaded = BRTSolution.load(tmp_path, prefix="test")

        # Verify loaded solution
        np.testing.assert_array_equal(loaded.final_values, solution.final_values)
        assert loaded.final_values.shape == solution.final_values.shape


# Tests that don't require the backend
class TestBackendUnavailable:
    """Tests for graceful handling when backend is unavailable."""

    def test_check_backend_returns_bool(self) -> None:
        """Test that check_backend_available returns a boolean."""
        from orbital_hj.backend import check_backend_available

        result = check_backend_available()
        assert isinstance(result, bool)

    def test_get_version_returns_string(self) -> None:
        """Test that get_backend_version returns a string."""
        from orbital_hj.backend import get_backend_version

        result = get_backend_version()
        assert isinstance(result, str)
