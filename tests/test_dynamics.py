"""Tests for CWH dynamics implementation."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from orbital_hj.dynamics_hj import CWHDynamics, create_dynamics_from_config


class TestCWHDynamics:
    """Tests for CWH dynamics."""

    @pytest.fixture
    def dynamics(self) -> CWHDynamics:
        """Create a test dynamics instance."""
        return CWHDynamics(
            n=0.001,  # rad/s
            u_max=0.01,  # m/s^2
            d_max=0.001,  # m/s^2
        )

    def test_dynamics_creation(self, dynamics: CWHDynamics) -> None:
        """Test that dynamics can be created."""
        assert dynamics.n == 0.001
        assert dynamics.u_max == 0.01
        assert dynamics.d_max == 0.001

    def test_state_dimension(self, dynamics: CWHDynamics) -> None:
        """Test state dimension is 4."""
        assert dynamics.state_dim == 4

    def test_control_dimension(self, dynamics: CWHDynamics) -> None:
        """Test control dimension is 2."""
        assert dynamics.control_dim == 2

    def test_disturbance_dimension(self, dynamics: CWHDynamics) -> None:
        """Test disturbance dimension is 2."""
        assert dynamics.disturbance_dim == 2

    def test_open_loop_dynamics_shape(self, dynamics: CWHDynamics) -> None:
        """Test open-loop dynamics output shape."""
        state = jnp.array([100.0, 200.0, 0.1, 0.2])
        f = dynamics.open_loop_dynamics(state, 0.0)

        assert f.shape == (4,)

    def test_open_loop_dynamics_at_origin(self, dynamics: CWHDynamics) -> None:
        """Test dynamics at origin with zero velocity."""
        state = jnp.array([0.0, 0.0, 0.0, 0.0])
        f = dynamics.open_loop_dynamics(state, 0.0)

        # At origin with zero velocity, drift should be zero
        np.testing.assert_allclose(f, jnp.zeros(4), atol=1e-10)

    def test_control_jacobian_shape(self, dynamics: CWHDynamics) -> None:
        """Test control Jacobian shape."""
        state = jnp.array([100.0, 200.0, 0.1, 0.2])
        B_u = dynamics.control_jacobian(state, 0.0)

        assert B_u.shape == (4, 2)

    def test_disturbance_jacobian_shape(self, dynamics: CWHDynamics) -> None:
        """Test disturbance Jacobian shape."""
        state = jnp.array([100.0, 200.0, 0.1, 0.2])
        B_d = dynamics.disturbance_jacobian(state, 0.0)

        assert B_d.shape == (4, 2)

    def test_control_affects_velocity_only(self, dynamics: CWHDynamics) -> None:
        """Test that control only affects velocity states."""
        state = jnp.array([100.0, 200.0, 0.1, 0.2])
        B_u = dynamics.control_jacobian(state, 0.0)

        # Position rows should be zero
        np.testing.assert_allclose(B_u[0, :], jnp.zeros(2))
        np.testing.assert_allclose(B_u[1, :], jnp.zeros(2))

        # Velocity rows should be identity
        np.testing.assert_allclose(B_u[2:, :], jnp.eye(2))

    def test_factory_function(self) -> None:
        """Test the factory function."""
        dynamics = create_dynamics_from_config(
            n=0.002,
            u_max=0.02,
            d_max=0.002,
        )

        assert dynamics.n == 0.002
        assert dynamics.u_max == 0.02
        assert dynamics.d_max == 0.002
