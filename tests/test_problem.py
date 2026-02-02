"""
Unit tests for BRT collision avoidance problem definition.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from orbital_hj.problem import (
    BRTConfig,
    BRTProblem,
    OrbitParams,
    GridParams,
    TimeParams,
    ControlParams,
    build_problem,
)
from orbital_hj.problem.brt_collision_avoidance import create_iss_collision_avoidance


# =============================================================================
# Test: OrbitParams
# =============================================================================


class TestOrbitParams:
    """Tests for OrbitParams dataclass."""

    def test_direct_n_specification(self) -> None:
        """Test specifying n directly."""
        orbit = OrbitParams(n=0.00113)
        assert_allclose(orbit.mean_motion, 0.00113)

    def test_compute_n_from_a(self) -> None:
        """Test computing n from semi-major axis."""
        # ISS-like: a ≈ 6778 km, n ≈ 0.00113 rad/s
        orbit = OrbitParams(a=6778e3)
        assert_allclose(orbit.mean_motion, 0.00113, rtol=0.01)

    def test_orbital_period(self) -> None:
        """Test orbital period calculation."""
        orbit = OrbitParams(n=0.00113)
        T = orbit.orbital_period
        expected_T = 2 * np.pi / 0.00113
        assert_allclose(T, expected_T)

    def test_from_altitude_km(self) -> None:
        """Test factory from altitude."""
        orbit = OrbitParams.from_altitude_km(400)  # ISS altitude
        assert_allclose(orbit.mean_motion, 0.00113, rtol=0.01)

    def test_iss_factory(self) -> None:
        """Test ISS factory method."""
        orbit = OrbitParams.iss()
        assert orbit.mean_motion == 0.00113

    def test_geo_factory(self) -> None:
        """Test GEO factory method."""
        orbit = OrbitParams.geo()
        # GEO period ≈ 24 hours
        T_hours = orbit.orbital_period / 3600
        assert_allclose(T_hours, 24.0, rtol=0.01)

    def test_must_specify_n_or_a(self) -> None:
        """Test that either n or a must be specified."""
        with pytest.raises(ValueError, match="Either n or a"):
            OrbitParams()


# =============================================================================
# Test: ControlParams
# =============================================================================


class TestControlParams:
    """Tests for ControlParams dataclass."""

    def test_creation(self) -> None:
        """Test basic creation."""
        params = ControlParams(u_max=0.01, d_max=0.001)
        assert params.u_max == 0.01
        assert params.d_max == 0.001

    def test_default_d_max(self) -> None:
        """Test default d_max is zero."""
        params = ControlParams(u_max=0.01)
        assert params.d_max == 0.0

    def test_negative_u_max_raises(self) -> None:
        """Test that negative u_max raises error."""
        with pytest.raises(ValueError, match="non-negative"):
            ControlParams(u_max=-0.01)

    def test_negative_d_max_raises(self) -> None:
        """Test that negative d_max raises error."""
        with pytest.raises(ValueError, match="non-negative"):
            ControlParams(u_max=0.01, d_max=-0.001)


# =============================================================================
# Test: GridParams
# =============================================================================


class TestGridParams:
    """Tests for GridParams dataclass."""

    def test_creation(self) -> None:
        """Test basic creation."""
        grid = GridParams(
            x_bounds=(-100, 100),
            y_bounds=(-100, 100),
            vx_bounds=(-1, 1),
            vy_bounds=(-1, 1),
            N=(21, 21, 11, 11),
        )
        assert grid.shape == (21, 21, 11, 11)
        assert grid.total_points == 21 * 21 * 11 * 11

    def test_default_factory(self) -> None:
        """Test default grid factory."""
        grid = GridParams.default()
        assert len(grid.N) == 4
        assert all(n > 0 for n in grid.N)

    def test_get_axes(self) -> None:
        """Test axis generation."""
        grid = GridParams(
            x_bounds=(-100, 100),
            y_bounds=(-200, 200),
            vx_bounds=(-1, 1),
            vy_bounds=(-2, 2),
            N=(21, 41, 11, 21),
        )
        x, y, vx, vy = grid.get_axes()

        assert len(x) == 21
        assert len(y) == 41
        assert len(vx) == 11
        assert len(vy) == 21

        assert_allclose(x[0], -100)
        assert_allclose(x[-1], 100)

    def test_invalid_bounds_raises(self) -> None:
        """Test that invalid bounds raise error."""
        with pytest.raises(ValueError, match="lower bound must be < upper"):
            GridParams(
                x_bounds=(100, -100),  # Reversed
                y_bounds=(-100, 100),
                vx_bounds=(-1, 1),
                vy_bounds=(-1, 1),
                N=(21, 21, 11, 11),
            )

    def test_wrong_N_length_raises(self) -> None:
        """Test that wrong N length raises error."""
        with pytest.raises(ValueError, match="4 elements"):
            GridParams(
                x_bounds=(-100, 100),
                y_bounds=(-100, 100),
                vx_bounds=(-1, 1),
                vy_bounds=(-1, 1),
                N=(21, 21, 11),  # Only 3 elements
            )


# =============================================================================
# Test: TimeParams
# =============================================================================


class TestTimeParams:
    """Tests for TimeParams dataclass."""

    def test_creation(self) -> None:
        """Test basic creation."""
        time = TimeParams(T_final=3600.0, dt=5.0)
        assert time.T_final == 3600.0
        assert time.dt == 5.0
        assert time.n_steps == 720

    def test_from_minutes(self) -> None:
        """Test factory from minutes."""
        time = TimeParams.from_minutes(60.0, dt_seconds=10.0)
        assert time.T_final == 3600.0
        assert time.dt == 10.0

    def test_time_array(self) -> None:
        """Test time array generation."""
        time = TimeParams(T_final=100.0, dt=10.0)
        t = time.get_time_array()

        assert t[0] == 0.0
        assert t[-1] == -100.0
        assert len(t) == 11

    def test_checkpoint_times_default(self) -> None:
        """Test default checkpoint times."""
        time = TimeParams(T_final=1000.0, dt=10.0)
        checkpoints = time.get_checkpoint_times()

        assert 0.0 in checkpoints
        assert 1000.0 in checkpoints

    def test_checkpoint_times_custom(self) -> None:
        """Test custom checkpoint times."""
        time = TimeParams(
            T_final=1000.0,
            dt=10.0,
            checkpoint_times=(0, -250, -500, -750, -1000),
        )
        checkpoints = time.get_checkpoint_times()

        # Should be converted to positive
        assert 0.0 in checkpoints
        assert 250.0 in checkpoints
        assert 500.0 in checkpoints

    def test_invalid_T_raises(self) -> None:
        """Test that non-positive T raises error."""
        with pytest.raises(ValueError, match="positive"):
            TimeParams(T_final=-100.0, dt=5.0)

    def test_dt_larger_than_T_raises(self) -> None:
        """Test that dt > T raises error."""
        with pytest.raises(ValueError, match="dt must be <= T_final"):
            TimeParams(T_final=10.0, dt=20.0)


# =============================================================================
# Test: BRTConfig
# =============================================================================


class TestBRTConfig:
    """Tests for BRTConfig dataclass."""

    def test_creation(self) -> None:
        """Test basic creation."""
        config = BRTConfig(
            orbit=OrbitParams.iss(),
            keepout_radius=50.0,
            control=ControlParams(u_max=0.01, d_max=0.001),
            time=TimeParams(T_final=3600.0, dt=5.0),
            grid=GridParams.default(),
        )

        assert config.n == 0.00113
        assert config.keepout_radius == 50.0
        assert config.u_max == 0.01
        assert config.d_max == 0.001

    def test_convenience_properties(self) -> None:
        """Test convenience property access."""
        config = BRTConfig(
            orbit=OrbitParams.iss(),
            keepout_radius=50.0,
        )

        assert config.n > 0
        assert config.T_final > 0
        assert config.keepout_center == (0.0, 0.0)

    def test_to_dict(self) -> None:
        """Test serialization to dict."""
        config = BRTConfig(
            orbit=OrbitParams.iss(),
            keepout_radius=50.0,
        )

        d = config.to_dict()

        assert "orbit" in d
        assert "keepout" in d
        assert "control" in d
        assert "grid" in d
        assert d["keepout"]["radius"] == 50.0

    def test_summary(self) -> None:
        """Test summary string generation."""
        config = BRTConfig(
            orbit=OrbitParams.iss(),
            keepout_radius=50.0,
        )

        summary = config.summary()

        assert "BRT Collision Avoidance" in summary
        assert "Mean motion" in summary
        assert "50" in summary  # R_KO

    def test_invalid_keepout_radius_raises(self) -> None:
        """Test that non-positive R_KO raises error."""
        with pytest.raises(ValueError, match="positive"):
            BRTConfig(
                orbit=OrbitParams.iss(),
                keepout_radius=-50.0,
            )


# =============================================================================
# Test: build_problem
# =============================================================================


class TestBuildProblem:
    """Tests for build_problem function."""

    def test_build_problem_returns_BRTProblem(self) -> None:
        """Test that build_problem returns a BRTProblem."""
        config = BRTConfig(
            orbit=OrbitParams.iss(),
            keepout_radius=50.0,
            control=ControlParams(u_max=0.01, d_max=0.001),
            time=TimeParams(T_final=100.0, dt=5.0),
            grid=GridParams(
                x_bounds=(-200, 200),
                y_bounds=(-200, 200),
                vx_bounds=(-1, 1),
                vy_bounds=(-1, 1),
                N=(11, 11, 5, 5),
            ),
        )

        problem = build_problem(config)

        assert isinstance(problem, BRTProblem)
        assert problem.config is config

    def test_hamiltonian_rules_for_safety(self) -> None:
        """Test that Hamiltonian rules are set for safety game."""
        config = BRTConfig(
            orbit=OrbitParams.iss(),
            keepout_radius=50.0,
        )

        problem = build_problem(config)

        # Safety game: controller minimizes, disturbance maximizes
        assert problem.hamiltonian_rules["control"] == "min"
        assert problem.hamiltonian_rules["disturbance"] == "max"

    def test_target_function_callable(self) -> None:
        """Test that target function is callable."""
        config = BRTConfig(
            orbit=OrbitParams.iss(),
            keepout_radius=50.0,
        )

        problem = build_problem(config)

        assert callable(problem.target_function)

    def test_times_array(self) -> None:
        """Test times array is correct."""
        config = BRTConfig(
            orbit=OrbitParams.iss(),
            keepout_radius=50.0,
            time=TimeParams(T_final=100.0, dt=10.0),
        )

        problem = build_problem(config)

        assert problem.times[0] == 0.0
        assert problem.times[-1] == -100.0

    def test_get_initial_value_function(self) -> None:
        """Test V0 generation on grid."""
        config = BRTConfig(
            orbit=OrbitParams.iss(),
            keepout_radius=50.0,
            grid=GridParams(
                x_bounds=(-100, 100),
                y_bounds=(-100, 100),
                vx_bounds=(-1, 1),
                vy_bounds=(-1, 1),
                N=(11, 11, 5, 5),
            ),
        )

        problem = build_problem(config)
        V0 = problem.get_initial_value_function()

        assert V0.shape == (11, 11, 5, 5)

        # Center should be inside (negative)
        assert V0[5, 5, 2, 2] < 0


# =============================================================================
# Test: Convenience factories
# =============================================================================


class TestConvenienceFactories:
    """Tests for convenience factory functions."""

    def test_create_iss_collision_avoidance(self) -> None:
        """Test ISS collision avoidance factory."""
        problem = create_iss_collision_avoidance(
            keepout_radius=50.0,
            u_max=0.01,
            d_max=0.001,
            T_minutes=10.0,
            grid_resolution=(11, 11, 5, 5),
        )

        assert isinstance(problem, BRTProblem)
        assert problem.config.keepout_radius == 50.0
        assert problem.config.T_final == 600.0  # 10 minutes
