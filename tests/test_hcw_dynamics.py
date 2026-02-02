"""
Unit tests for 4D planar HCW dynamics.

These tests verify:
1. Zero input reduces to linear HCW drift
2. Dimensions are correct for all matrices/vectors
3. Stability sanity checks for small x,y with n>0
4. Control-affine form is correctly implemented
5. Bounds structs work correctly
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from orbital_hj.dynamics import (
    HCWPlanar4D,
    HCWPlanar4DState,
    drift,
    control_jacobian,
    disturbance_jacobian,
    dynamics,
    linearization_matrix,
    ControlBounds,
    DisturbanceBounds,
    BoxBounds2D,
)
from orbital_hj.dynamics.hcw_planar_4d import (
    create_iss_dynamics,
    create_geo_dynamics,
    mean_motion_from_altitude,
)


# =============================================================================
# Test fixtures
# =============================================================================


@pytest.fixture
def n_iss() -> float:
    """Mean motion for ISS-like orbit."""
    return 0.00113  # rad/s


@pytest.fixture
def dyn(n_iss: float) -> HCWPlanar4D:
    """Create default HCW dynamics."""
    return HCWPlanar4D(n=n_iss, u_max=0.01, d_max=0.001)


@pytest.fixture
def zero_state() -> np.ndarray:
    """State at origin with zero velocity."""
    return np.array([0.0, 0.0, 0.0, 0.0])


@pytest.fixture
def sample_state() -> np.ndarray:
    """Sample non-zero state."""
    return np.array([100.0, 200.0, 0.1, 0.2])


# =============================================================================
# Test: Drift dynamics
# =============================================================================


class TestDrift:
    """Tests for drift (open-loop) dynamics."""

    def test_drift_at_origin(self, n_iss: float, zero_state: np.ndarray) -> None:
        """Test that drift at origin with zero velocity is zero."""
        z_dot = drift(zero_state, n_iss)
        assert_allclose(z_dot, np.zeros(4), atol=1e-15)

    def test_drift_shape(self, n_iss: float, sample_state: np.ndarray) -> None:
        """Test that drift output has correct shape."""
        z_dot = drift(sample_state, n_iss)
        assert z_dot.shape == (4,)

    def test_drift_velocity_passthrough(self, n_iss: float) -> None:
        """Test that position derivatives equal velocities."""
        z = np.array([0.0, 0.0, 1.5, -0.5])  # zero position, non-zero velocity
        z_dot = drift(z, n_iss)

        # x_dot = vx, y_dot = vy
        assert z_dot[0] == z[2]  # x_dot = vx
        assert z_dot[1] == z[3]  # y_dot = vy

    def test_drift_radial_coupling(self, n_iss: float) -> None:
        """Test the 3n²x coupling term in vx_dot."""
        # State with only x displacement
        z = np.array([100.0, 0.0, 0.0, 0.0])
        z_dot = drift(z, n_iss)

        # vx_dot should be 3*n²*x (no velocity terms)
        expected_vx_dot = 3 * n_iss**2 * 100.0
        assert_allclose(z_dot[2], expected_vx_dot, rtol=1e-10)

    def test_drift_coriolis_vy_to_vx(self, n_iss: float) -> None:
        """Test the 2*n*vy coupling in vx_dot."""
        # State with only vy
        z = np.array([0.0, 0.0, 0.0, 1.0])
        z_dot = drift(z, n_iss)

        # vx_dot should be 2*n*vy
        expected_vx_dot = 2 * n_iss * 1.0
        assert_allclose(z_dot[2], expected_vx_dot, rtol=1e-10)

    def test_drift_coriolis_vx_to_vy(self, n_iss: float) -> None:
        """Test the -2*n*vx coupling in vy_dot."""
        # State with only vx
        z = np.array([0.0, 0.0, 1.0, 0.0])
        z_dot = drift(z, n_iss)

        # vy_dot should be -2*n*vx
        expected_vy_dot = -2 * n_iss * 1.0
        assert_allclose(z_dot[3], expected_vy_dot, rtol=1e-10)

    def test_drift_batch(self, n_iss: float) -> None:
        """Test drift with batch of states."""
        z_batch = np.array([
            [0.0, 0.0, 0.0, 0.0],
            [100.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
        ])
        z_dot_batch = drift(z_batch, n_iss)

        assert z_dot_batch.shape == (3, 4)

        # First row should be zeros
        assert_allclose(z_dot_batch[0], np.zeros(4), atol=1e-15)

    def test_drift_negative_n_raises(self) -> None:
        """Test that negative mean motion raises error."""
        z = np.array([0.0, 0.0, 0.0, 0.0])
        with pytest.raises(ValueError, match="must be positive"):
            drift(z, n=-0.001)


# =============================================================================
# Test: Jacobians
# =============================================================================


class TestJacobians:
    """Tests for control and disturbance Jacobians."""

    def test_control_jacobian_shape(self) -> None:
        """Test control Jacobian has shape (4, 2)."""
        G_u = control_jacobian()
        assert G_u.shape == (4, 2)

    def test_disturbance_jacobian_shape(self) -> None:
        """Test disturbance Jacobian has shape (4, 2)."""
        G_d = disturbance_jacobian()
        assert G_d.shape == (4, 2)

    def test_control_jacobian_structure(self) -> None:
        """Test that control only affects velocity states."""
        G_u = control_jacobian()

        # Position rows should be zero
        assert_array_equal(G_u[0, :], [0.0, 0.0])
        assert_array_equal(G_u[1, :], [0.0, 0.0])

        # Velocity rows should be identity
        assert_array_equal(G_u[2, :], [1.0, 0.0])
        assert_array_equal(G_u[3, :], [0.0, 1.0])

    def test_disturbance_jacobian_structure(self) -> None:
        """Test that disturbance only affects velocity states."""
        G_d = disturbance_jacobian()

        # Same structure as control Jacobian
        assert_array_equal(G_d[0, :], [0.0, 0.0])
        assert_array_equal(G_d[1, :], [0.0, 0.0])
        assert_array_equal(G_d[2, :], [1.0, 0.0])
        assert_array_equal(G_d[3, :], [0.0, 1.0])

    def test_control_jacobian_application(self) -> None:
        """Test applying control through Jacobian."""
        G_u = control_jacobian()
        u = np.array([0.01, 0.02])

        z_dot_control = G_u @ u

        assert_allclose(z_dot_control, [0.0, 0.0, 0.01, 0.02])


# =============================================================================
# Test: Full dynamics
# =============================================================================


class TestDynamics:
    """Tests for full closed-loop dynamics."""

    def test_zero_input_equals_drift(
        self, n_iss: float, sample_state: np.ndarray
    ) -> None:
        """Test that zero control/disturbance reduces to drift."""
        u_zero = np.array([0.0, 0.0])
        d_zero = np.array([0.0, 0.0])

        z_dot_full = dynamics(sample_state, u_zero, d_zero, n_iss)
        z_dot_drift = drift(sample_state, n_iss)

        assert_allclose(z_dot_full, z_dot_drift, atol=1e-15)

    def test_dynamics_output_shape(
        self, n_iss: float, sample_state: np.ndarray
    ) -> None:
        """Test dynamics output has correct shape."""
        u = np.array([0.01, 0.02])
        d = np.array([0.001, 0.002])

        z_dot = dynamics(sample_state, u, d, n_iss)
        assert z_dot.shape == (4,)

    def test_dynamics_control_effect(self, n_iss: float) -> None:
        """Test that control adds to velocity derivatives."""
        z = np.array([0.0, 0.0, 0.0, 0.0])
        u = np.array([0.01, 0.02])
        d = np.array([0.0, 0.0])

        z_dot = dynamics(z, u, d, n_iss)

        # vx_dot should be u_x, vy_dot should be u_y
        assert_allclose(z_dot[2], 0.01)
        assert_allclose(z_dot[3], 0.02)

    def test_dynamics_disturbance_effect(self, n_iss: float) -> None:
        """Test that disturbance adds to velocity derivatives."""
        z = np.array([0.0, 0.0, 0.0, 0.0])
        u = np.array([0.0, 0.0])
        d = np.array([0.001, -0.001])

        z_dot = dynamics(z, u, d, n_iss)

        assert_allclose(z_dot[2], 0.001)
        assert_allclose(z_dot[3], -0.001)

    def test_dynamics_superposition(self, n_iss: float, sample_state: np.ndarray) -> None:
        """Test that dynamics follow control-affine superposition."""
        u = np.array([0.01, 0.02])
        d = np.array([0.001, 0.002])

        # Full dynamics
        z_dot_full = dynamics(sample_state, u, d, n_iss)

        # Compute separately
        z_dot_drift = drift(sample_state, n_iss)
        G_u = control_jacobian()
        G_d = disturbance_jacobian()
        z_dot_expected = z_dot_drift + G_u @ u + G_d @ d

        assert_allclose(z_dot_full, z_dot_expected, atol=1e-15)

    def test_dynamics_wrong_state_shape_raises(self, n_iss: float) -> None:
        """Test that wrong state shape raises error."""
        z_wrong = np.array([1.0, 2.0, 3.0])  # shape (3,) instead of (4,)
        u = np.array([0.0, 0.0])
        d = np.array([0.0, 0.0])

        with pytest.raises(ValueError, match="State z must have shape"):
            dynamics(z_wrong, u, d, n_iss)


# =============================================================================
# Test: Linearization matrix
# =============================================================================


class TestLinearizationMatrix:
    """Tests for the linearized system matrix."""

    def test_linearization_shape(self, n_iss: float) -> None:
        """Test linearization matrix has shape (4, 4)."""
        A = linearization_matrix(n_iss)
        assert A.shape == (4, 4)

    def test_linearization_structure(self, n_iss: float) -> None:
        """Test structure of the A matrix."""
        A = linearization_matrix(n_iss)

        # Position rows: z_dot = [I 0] @ z (velocity part)
        assert_array_equal(A[0, :2], [0.0, 0.0])
        assert_array_equal(A[0, 2:], [1.0, 0.0])
        assert_array_equal(A[1, :2], [0.0, 0.0])
        assert_array_equal(A[1, 2:], [0.0, 1.0])

        # Velocity rows: orbital coupling
        assert_allclose(A[2, 0], 3 * n_iss**2)  # 3n²
        assert_allclose(A[2, 3], 2 * n_iss)     # 2n
        assert_allclose(A[3, 2], -2 * n_iss)    # -2n

    def test_drift_equals_A_times_z(self, n_iss: float, sample_state: np.ndarray) -> None:
        """Test that drift(z) = A @ z."""
        A = linearization_matrix(n_iss)
        z_dot_A = A @ sample_state
        z_dot_f = drift(sample_state, n_iss)

        assert_allclose(z_dot_A, z_dot_f, atol=1e-12)


# =============================================================================
# Test: Stability
# =============================================================================


class TestStability:
    """Stability sanity checks for HCW dynamics."""

    def test_eigenvalues_count(self, dyn: HCWPlanar4D) -> None:
        """Test that there are 4 eigenvalues."""
        eigvals = dyn.eigenvalues()
        assert len(eigvals) == 4

    def test_marginal_stability(self, dyn: HCWPlanar4D) -> None:
        """Test that system is marginally stable."""
        assert dyn.is_marginally_stable()

    def test_no_unstable_eigenvalues(self, dyn: HCWPlanar4D) -> None:
        """Test that no eigenvalues have positive real part."""
        eigvals = dyn.eigenvalues()
        assert np.all(np.real(eigvals) <= 1e-10)

    def test_eigenvalue_structure(self, n_iss: float) -> None:
        """Test expected eigenvalue structure: 0, 0, ±jn."""
        A = linearization_matrix(n_iss)
        eigvals = np.linalg.eigvals(A)

        # Sort by real then imaginary parts for consistent ordering
        eigvals_sorted = sorted(eigvals, key=lambda x: (np.real(x), np.imag(x)))

        # Should have two zeros and two purely imaginary ±jn
        real_parts = np.real(eigvals_sorted)
        imag_parts = np.abs(np.imag(eigvals_sorted))

        # Two should be near zero (double zero eigenvalue)
        zero_count = np.sum(np.abs(eigvals) < 1e-10)
        assert zero_count >= 2  # At least two zero eigenvalues

        # Remaining should be ±jn (imaginary part ≈ n)
        nonzero_eigvals = [e for e in eigvals if np.abs(e) > 1e-10]
        for e in nonzero_eigvals:
            assert np.abs(np.real(e)) < 1e-10  # Purely imaginary
            assert_allclose(np.abs(np.imag(e)), n_iss, rtol=1e-6)

    def test_small_displacement_bounded_evolution(self, dyn: HCWPlanar4D) -> None:
        """Test that small displacements lead to bounded drift rates."""
        # Small state near origin
        z_small = np.array([1.0, 1.0, 0.001, 0.001])  # 1m, 1mm/s

        z_dot = dyn.drift(z_small)

        # Drift rates should be small and bounded
        assert np.all(np.abs(z_dot) < 1.0)  # Reasonable bound for small state


# =============================================================================
# Test: HCWPlanar4D class
# =============================================================================


class TestHCWPlanar4DClass:
    """Tests for the HCWPlanar4D dynamics class."""

    def test_creation(self, n_iss: float) -> None:
        """Test basic class creation."""
        dyn = HCWPlanar4D(n=n_iss, u_max=0.01, d_max=0.001)

        assert dyn.n == n_iss
        assert dyn.u_max == 0.01
        assert dyn.d_max == 0.001

    def test_dimensions(self, dyn: HCWPlanar4D) -> None:
        """Test dimension properties."""
        assert dyn.state_dim == 4
        assert dyn.control_dim == 2
        assert dyn.disturbance_dim == 2

    def test_invalid_n_raises(self) -> None:
        """Test that non-positive n raises error."""
        with pytest.raises(ValueError, match="must be positive"):
            HCWPlanar4D(n=0.0)

        with pytest.raises(ValueError, match="must be positive"):
            HCWPlanar4D(n=-0.001)

    def test_orbital_period(self, n_iss: float) -> None:
        """Test orbital period calculation."""
        dyn = HCWPlanar4D(n=n_iss)
        T = dyn.orbital_period

        expected_T = 2 * np.pi / n_iss
        assert_allclose(T, expected_T)

    def test_validate_state(self, dyn: HCWPlanar4D) -> None:
        """Test state validation."""
        assert dyn.validate_state(np.array([1, 2, 3, 4]))
        assert not dyn.validate_state(np.array([1, 2, 3]))
        assert not dyn.validate_state(np.array([1, 2, 3, 4, 5]))

    def test_validate_control(self, dyn: HCWPlanar4D) -> None:
        """Test control validation."""
        assert dyn.validate_control(np.array([0.0, 0.0]))
        assert dyn.validate_control(np.array([0.005, -0.005]))
        assert not dyn.validate_control(np.array([0.02, 0.0]))  # exceeds u_max

    def test_clip_control(self, dyn: HCWPlanar4D) -> None:
        """Test control clipping."""
        u_large = np.array([0.05, -0.05])
        u_clipped = dyn.clip_control(u_large)

        assert_allclose(u_clipped, [0.01, -0.01])  # clipped to u_max

    def test_summary(self, dyn: HCWPlanar4D) -> None:
        """Test summary string generation."""
        summary = dyn.summary()
        assert "HCW Planar 4D" in summary
        assert "Mean motion" in summary
        assert "Marginally stable" in summary


# =============================================================================
# Test: State class
# =============================================================================


class TestHCWPlanar4DState:
    """Tests for the state named tuple."""

    def test_from_array(self) -> None:
        """Test creation from numpy array."""
        z = np.array([1.0, 2.0, 3.0, 4.0])
        state = HCWPlanar4DState.from_array(z)

        assert state.x == 1.0
        assert state.y == 2.0
        assert state.vx == 3.0
        assert state.vy == 4.0

    def test_to_array(self) -> None:
        """Test conversion to numpy array."""
        state = HCWPlanar4DState(x=1.0, y=2.0, vx=3.0, vy=4.0)
        z = state.to_array()

        assert_array_equal(z, [1.0, 2.0, 3.0, 4.0])

    def test_position_velocity(self) -> None:
        """Test position and velocity properties."""
        state = HCWPlanar4DState(x=1.0, y=2.0, vx=3.0, vy=4.0)

        assert_array_equal(state.position, [1.0, 2.0])
        assert_array_equal(state.velocity, [3.0, 4.0])

    def test_wrong_shape_raises(self) -> None:
        """Test that wrong array shape raises error."""
        with pytest.raises(ValueError, match="shape"):
            HCWPlanar4DState.from_array(np.array([1, 2, 3]))


# =============================================================================
# Test: Bounds structs
# =============================================================================


class TestBounds:
    """Tests for control and disturbance bounds."""

    def test_control_bounds_creation(self) -> None:
        """Test ControlBounds creation."""
        bounds = ControlBounds(u_max=0.01)

        assert bounds.u_max == 0.01
        assert_array_equal(bounds.lo, [-0.01, -0.01])
        assert_array_equal(bounds.hi, [0.01, 0.01])

    def test_disturbance_bounds_creation(self) -> None:
        """Test DisturbanceBounds creation."""
        bounds = DisturbanceBounds(d_max=0.001)

        assert bounds.d_max == 0.001
        assert_array_equal(bounds.lo, [-0.001, -0.001])
        assert_array_equal(bounds.hi, [0.001, 0.001])

    def test_negative_bounds_raises(self) -> None:
        """Test that negative bounds raise error."""
        with pytest.raises(ValueError, match="non-negative"):
            ControlBounds(u_max=-0.01)

        with pytest.raises(ValueError, match="non-negative"):
            DisturbanceBounds(d_max=-0.001)

    def test_box_contains(self) -> None:
        """Test box containment check."""
        box = BoxBounds2D.symmetric(1.0)

        assert box.contains(np.array([0.0, 0.0]))
        assert box.contains(np.array([0.5, -0.5]))
        assert box.contains(np.array([1.0, 1.0]))
        assert not box.contains(np.array([1.1, 0.0]))

    def test_box_clip(self) -> None:
        """Test box clipping."""
        box = BoxBounds2D.symmetric(1.0)

        v = np.array([2.0, -2.0])
        v_clipped = box.clip(v)

        assert_array_equal(v_clipped, [1.0, -1.0])

    def test_box_vertices(self) -> None:
        """Test box vertex generation."""
        box = BoxBounds2D.symmetric(1.0)
        vertices = box.vertices()

        assert vertices.shape == (4, 2)
        # Check corners exist
        assert np.any(np.all(vertices == [-1, -1], axis=1))
        assert np.any(np.all(vertices == [1, 1], axis=1))


# =============================================================================
# Test: Factory functions
# =============================================================================


class TestFactoryFunctions:
    """Tests for factory functions."""

    def test_create_iss_dynamics(self) -> None:
        """Test ISS dynamics factory."""
        dyn = create_iss_dynamics(u_max=0.01, d_max=0.001)

        assert_allclose(dyn.n, 0.00113)
        assert dyn.u_max == 0.01
        assert dyn.d_max == 0.001

    def test_create_geo_dynamics(self) -> None:
        """Test GEO dynamics factory."""
        dyn = create_geo_dynamics()

        assert_allclose(dyn.n, 7.29e-5, rtol=1e-3)

    def test_mean_motion_from_altitude_iss(self) -> None:
        """Test mean motion calculation for ISS altitude."""
        n = mean_motion_from_altitude(400)  # km

        # Should be close to ISS value
        assert_allclose(n, 0.00113, rtol=0.01)

    def test_mean_motion_from_altitude_geo(self) -> None:
        """Test mean motion calculation for GEO altitude."""
        n = mean_motion_from_altitude(35786)  # km

        # Should be close to GEO value (~7.29e-5)
        assert_allclose(n, 7.29e-5, rtol=0.02)
