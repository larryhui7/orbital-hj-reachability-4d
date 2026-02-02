"""
Unit tests for Hamiltonian optimization with box-bounded inputs.

These tests verify:
1. Analytic optimal control/disturbance formulas are correct
2. Brute-force verification confirms optimality
3. Robust sign handling works for near-zero values
4. Vectorized versions match scalar versions
5. Game conventions are correctly implemented
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from orbital_hj.hamiltonian import (
    robust_sign,
    optimal_control,
    optimal_disturbance,
    hamiltonian_value,
)
from orbital_hj.hamiltonian.box_opt import (
    optimal_control_vectorized,
    optimal_disturbance_vectorized,
    verify_optimal_control_brute_force,
)


# =============================================================================
# Test fixtures
# =============================================================================


@pytest.fixture
def G_u_hcw() -> np.ndarray:
    """Control Jacobian for HCW dynamics (4x2)."""
    return np.array([
        [0.0, 0.0],
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
    ])


@pytest.fixture
def G_d_hcw() -> np.ndarray:
    """Disturbance Jacobian for HCW dynamics (4x2)."""
    return np.array([
        [0.0, 0.0],
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
    ])


@pytest.fixture
def u_max() -> float:
    """Standard control bound."""
    return 0.01


@pytest.fixture
def d_max() -> float:
    """Standard disturbance bound."""
    return 0.001


# =============================================================================
# Test: robust_sign
# =============================================================================


class TestRobustSign:
    """Tests for robust_sign function."""

    def test_positive_values(self) -> None:
        """Test sign of positive values."""
        assert robust_sign(1.0) == 1.0
        assert robust_sign(0.1) == 1.0
        assert robust_sign(1e-6) == 1.0

    def test_negative_values(self) -> None:
        """Test sign of negative values."""
        assert robust_sign(-1.0) == -1.0
        assert robust_sign(-0.1) == -1.0
        assert robust_sign(-1e-6) == -1.0

    def test_near_zero_values(self) -> None:
        """Test that near-zero values return 0."""
        tol = 1e-12
        assert robust_sign(1e-13, tol=tol) == 0.0
        assert robust_sign(-1e-13, tol=tol) == 0.0
        assert robust_sign(0.0, tol=tol) == 0.0

    def test_array_input(self) -> None:
        """Test with array input."""
        x = np.array([1.0, -1.0, 1e-15, 0.5, -0.5])
        signs = robust_sign(x, tol=1e-12)

        assert_array_equal(signs, [1.0, -1.0, 0.0, 1.0, -1.0])

    def test_custom_tolerance(self) -> None:
        """Test with custom tolerance."""
        assert robust_sign(1e-5, tol=1e-4) == 0.0  # Below tolerance
        assert robust_sign(1e-5, tol=1e-6) == 1.0  # Above tolerance


# =============================================================================
# Test: optimal_control (minimizing player)
# =============================================================================


class TestOptimalControlMinimize:
    """Tests for optimal_control with mode='min'."""

    def test_positive_gradient_gives_negative_control(
        self, G_u_hcw: np.ndarray, u_max: float
    ) -> None:
        """When gradient is positive, minimizing control is negative."""
        # p such that G_u^T @ p = [1, 1] (positive)
        p = np.array([0.0, 0.0, 1.0, 1.0])

        u_star = optimal_control(p, G_u_hcw, u_max, mode="min")

        # Should be [-u_max, -u_max]
        assert_allclose(u_star, [-u_max, -u_max])

    def test_negative_gradient_gives_positive_control(
        self, G_u_hcw: np.ndarray, u_max: float
    ) -> None:
        """When gradient is negative, minimizing control is positive."""
        # p such that G_u^T @ p = [-1, -1] (negative)
        p = np.array([0.0, 0.0, -1.0, -1.0])

        u_star = optimal_control(p, G_u_hcw, u_max, mode="min")

        # Should be [+u_max, +u_max]
        assert_allclose(u_star, [u_max, u_max])

    def test_mixed_gradient(self, G_u_hcw: np.ndarray, u_max: float) -> None:
        """Test with mixed positive/negative gradient components."""
        # p such that G_u^T @ p = [1, -1]
        p = np.array([0.0, 0.0, 1.0, -1.0])

        u_star = optimal_control(p, G_u_hcw, u_max, mode="min")

        # Should be [-u_max, +u_max]
        assert_allclose(u_star, [-u_max, u_max])

    def test_zero_gradient_gives_zero_control(
        self, G_u_hcw: np.ndarray, u_max: float
    ) -> None:
        """When gradient is zero, control is zero (singular surface)."""
        # p such that G_u^T @ p = [0, 0]
        p = np.array([1.0, 2.0, 0.0, 0.0])

        u_star = optimal_control(p, G_u_hcw, u_max, mode="min")

        assert_allclose(u_star, [0.0, 0.0])

    def test_actually_minimizes_objective(
        self, G_u_hcw: np.ndarray, u_max: float
    ) -> None:
        """Verify that the returned control actually minimizes p^T @ G_u @ u."""
        p = np.array([0.5, -0.3, 1.2, -0.8])

        u_star = optimal_control(p, G_u_hcw, u_max, mode="min")

        # Compute objective at optimal
        obj_star = p @ (G_u_hcw @ u_star)

        # Compare with corners of the box
        corners = [
            np.array([u_max, u_max]),
            np.array([u_max, -u_max]),
            np.array([-u_max, u_max]),
            np.array([-u_max, -u_max]),
        ]

        for u_corner in corners:
            obj_corner = p @ (G_u_hcw @ u_corner)
            assert obj_star <= obj_corner + 1e-10


# =============================================================================
# Test: optimal_control (maximizing player)
# =============================================================================


class TestOptimalControlMaximize:
    """Tests for optimal_control with mode='max'."""

    def test_positive_gradient_gives_positive_control(
        self, G_u_hcw: np.ndarray, u_max: float
    ) -> None:
        """When gradient is positive, maximizing control is positive."""
        p = np.array([0.0, 0.0, 1.0, 1.0])

        u_star = optimal_control(p, G_u_hcw, u_max, mode="max")

        assert_allclose(u_star, [u_max, u_max])

    def test_negative_gradient_gives_negative_control(
        self, G_u_hcw: np.ndarray, u_max: float
    ) -> None:
        """When gradient is negative, maximizing control is negative."""
        p = np.array([0.0, 0.0, -1.0, -1.0])

        u_star = optimal_control(p, G_u_hcw, u_max, mode="max")

        assert_allclose(u_star, [-u_max, -u_max])

    def test_actually_maximizes_objective(
        self, G_u_hcw: np.ndarray, u_max: float
    ) -> None:
        """Verify that the returned control actually maximizes p^T @ G_u @ u."""
        p = np.array([0.5, -0.3, 1.2, -0.8])

        u_star = optimal_control(p, G_u_hcw, u_max, mode="max")

        obj_star = p @ (G_u_hcw @ u_star)

        corners = [
            np.array([u_max, u_max]),
            np.array([u_max, -u_max]),
            np.array([-u_max, u_max]),
            np.array([-u_max, -u_max]),
        ]

        for u_corner in corners:
            obj_corner = p @ (G_u_hcw @ u_corner)
            assert obj_star >= obj_corner - 1e-10


# =============================================================================
# Test: optimal_disturbance
# =============================================================================


class TestOptimalDisturbance:
    """Tests for optimal_disturbance function."""

    def test_adversarial_disturbance_maximizes(
        self, G_d_hcw: np.ndarray, d_max: float
    ) -> None:
        """Adversarial disturbance (mode='max') maximizes objective."""
        p = np.array([0.0, 0.0, 1.0, 0.5])

        d_star = optimal_disturbance(p, G_d_hcw, d_max, mode="max")

        # q = G_d^T @ p = [1.0, 0.5] (positive)
        # Maximizing: d* = +d_max * sign(q) = [+d_max, +d_max]
        assert_allclose(d_star, [d_max, d_max])

    def test_cooperative_disturbance_minimizes(
        self, G_d_hcw: np.ndarray, d_max: float
    ) -> None:
        """Cooperative disturbance (mode='min') minimizes objective."""
        p = np.array([0.0, 0.0, 1.0, 0.5])

        d_star = optimal_disturbance(p, G_d_hcw, d_max, mode="min")

        # Minimizing: d* = -d_max * sign(q) = [-d_max, -d_max]
        assert_allclose(d_star, [-d_max, -d_max])


# =============================================================================
# Test: hamiltonian_value
# =============================================================================


class TestHamiltonianValue:
    """Tests for hamiltonian_value function."""

    def test_returns_correct_structure(
        self, G_u_hcw: np.ndarray, G_d_hcw: np.ndarray
    ) -> None:
        """Test that hamiltonian_value returns (H, u*, d*)."""
        p = np.array([0.1, -0.2, 1.0, 0.5])
        f = np.array([0.1, 0.2, 0.01, 0.02])

        H, u_star, d_star = hamiltonian_value(
            p, f, G_u_hcw, G_d_hcw,
            u_max=0.01, d_max=0.001,
        )

        assert isinstance(H, float)
        assert u_star.shape == (2,)
        assert d_star.shape == (2,)

    def test_safety_game_min_max(
        self, G_u_hcw: np.ndarray, G_d_hcw: np.ndarray
    ) -> None:
        """Test safety game with controller min, disturbance max."""
        p = np.array([0.0, 0.0, 1.0, 1.0])
        f = np.zeros(4)

        H, u_star, d_star = hamiltonian_value(
            p, f, G_u_hcw, G_d_hcw,
            u_max=0.01, d_max=0.001,
            control_mode="min",
            disturbance_mode="max",
        )

        # Controller minimizes: u* = [-0.01, -0.01]
        # Disturbance maximizes: d* = [+0.001, +0.001]
        assert_allclose(u_star, [-0.01, -0.01])
        assert_allclose(d_star, [0.001, 0.001])

        # H = p^T @ (G_u @ u* + G_d @ d*)
        # = [1, 1] @ ([-0.01, -0.01] + [0.001, 0.001])
        # = [1, 1] @ [-0.009, -0.009] = -0.018
        expected_H = p @ (G_u_hcw @ u_star + G_d_hcw @ d_star)
        assert_allclose(H, expected_H)


# =============================================================================
# Test: Brute-force verification
# =============================================================================


class TestBruteForceVerification:
    """Tests that verify analytic solution against brute-force search."""

    def test_random_gradients_minimize(
        self, G_u_hcw: np.ndarray, u_max: float
    ) -> None:
        """Verify with many random gradients (minimize mode)."""
        np.random.seed(42)

        for _ in range(50):
            p = np.random.randn(4)

            is_optimal, u_analytic, u_brute = verify_optimal_control_brute_force(
                p, G_u_hcw, u_max, mode="min", n_samples=50
            )

            assert is_optimal, f"Failed for p={p}, u_analytic={u_analytic}, u_brute={u_brute}"

    def test_random_gradients_maximize(
        self, G_u_hcw: np.ndarray, u_max: float
    ) -> None:
        """Verify with many random gradients (maximize mode)."""
        np.random.seed(42)

        for _ in range(50):
            p = np.random.randn(4)

            is_optimal, u_analytic, u_brute = verify_optimal_control_brute_force(
                p, G_u_hcw, u_max, mode="max", n_samples=50
            )

            assert is_optimal, f"Failed for p={p}"

    def test_edge_cases(self, G_u_hcw: np.ndarray, u_max: float) -> None:
        """Test edge cases like axis-aligned gradients."""
        test_cases = [
            np.array([0, 0, 1, 0]),   # Only x component
            np.array([0, 0, 0, 1]),   # Only y component
            np.array([0, 0, -1, 0]),  # Negative x
            np.array([0, 0, 0, -1]),  # Negative y
            np.array([0, 0, 1, 1]),   # Diagonal
            np.array([0, 0, -1, 1]),  # Anti-diagonal
        ]

        for p in test_cases:
            for mode in ["min", "max"]:
                is_optimal, _, _ = verify_optimal_control_brute_force(
                    p, G_u_hcw, u_max, mode=mode, n_samples=50
                )
                assert is_optimal, f"Failed for p={p}, mode={mode}"


# =============================================================================
# Test: Vectorized versions
# =============================================================================


class TestVectorized:
    """Tests for vectorized optimization functions."""

    def test_vectorized_matches_scalar(
        self, G_u_hcw: np.ndarray, u_max: float
    ) -> None:
        """Vectorized version should match scalar version."""
        np.random.seed(42)

        # Batch of co-states
        p_batch = np.random.randn(10, 4)

        # Vectorized
        u_vectorized = optimal_control_vectorized(p_batch, G_u_hcw, u_max, mode="min")

        # Scalar (loop)
        u_scalar = np.array([
            optimal_control(p, G_u_hcw, u_max, mode="min")
            for p in p_batch
        ])

        assert_allclose(u_vectorized, u_scalar)

    def test_vectorized_grid_shape(
        self, G_u_hcw: np.ndarray, u_max: float
    ) -> None:
        """Test with 4D grid of co-states."""
        # Simulate a small grid
        p_grid = np.random.randn(5, 5, 3, 3, 4)

        u_grid = optimal_control_vectorized(p_grid, G_u_hcw, u_max, mode="min")

        assert u_grid.shape == (5, 5, 3, 3, 2)

    def test_disturbance_vectorized(
        self, G_d_hcw: np.ndarray, d_max: float
    ) -> None:
        """Test vectorized disturbance optimization."""
        p_batch = np.random.randn(10, 4)

        d_vectorized = optimal_disturbance_vectorized(p_batch, G_d_hcw, d_max, mode="max")

        d_scalar = np.array([
            optimal_disturbance(p, G_d_hcw, d_max, mode="max")
            for p in p_batch
        ])

        assert_allclose(d_vectorized, d_scalar)


# =============================================================================
# Test: Game convention consistency
# =============================================================================


class TestGameConvention:
    """Tests to verify safety game convention is consistent."""

    def test_safety_game_controller_wants_positive_V(
        self, G_u_hcw: np.ndarray, G_d_hcw: np.ndarray
    ) -> None:
        """
        In safety game:
        - V > 0 is safe
        - Controller (min) tries to keep V positive (decrease V slowly)
        - Disturbance (max) tries to make V negative (increase rate of V decrease)
        """
        # Consider p pointing "outward" (toward increasing V)
        p = np.array([0, 0, 1.0, 0])  # ∇V points in +vx direction

        u_star = optimal_control(p, G_u_hcw, 0.01, mode="min")
        d_star = optimal_disturbance(p, G_d_hcw, 0.001, mode="max")

        # Controller: minimizes p^T @ G_u @ u
        # Since p^T @ G_u = [1, 0], u* should be [-0.01, 0]
        # This pushes dynamics opposite to ∇V, slowing V decrease
        assert u_star[0] == -0.01

        # Disturbance: maximizes p^T @ G_d @ d
        # Since p^T @ G_d = [1, 0], d* should be [+0.001, 0]
        # This pushes dynamics along ∇V... wait, that would increase V
        # Actually for safety game, we want disturbance to DECREASE V
        # Maximizing H = p^T @ z_dot when p points to safe means
        # disturbance pushes z_dot along p, which increases V
        # This seems wrong for collision...

        # Let me reconsider: 
        # H = ∂V/∂t + p^T @ z_dot = 0 at optimal
        # If disturbance increases p^T @ z_dot (H increases),
        # then ∂V/∂t must become more negative (V decreases faster)
        # So maximizing H makes V decrease faster -> collision more likely
        # This is correct for adversarial disturbance!
        assert d_star[0] == 0.001

    def test_min_u_max_d_is_upper_value(
        self, G_u_hcw: np.ndarray, G_d_hcw: np.ndarray
    ) -> None:
        """
        min_u max_d H corresponds to the upper value of the game,
        which is the conservative estimate for the evader (controller).
        """
        p = np.array([0.1, 0.2, 1.0, 0.5])
        f = np.array([0.1, 0.2, 0.01, -0.02])

        H_safety, _, _ = hamiltonian_value(
            p, f, G_u_hcw, G_d_hcw,
            u_max=0.01, d_max=0.001,
            control_mode="min",
            disturbance_mode="max",
        )

        # Compare with max_u min_d (lower value)
        H_opposite, _, _ = hamiltonian_value(
            p, f, G_u_hcw, G_d_hcw,
            u_max=0.01, d_max=0.001,
            control_mode="max",
            disturbance_mode="min",
        )

        # Upper value >= Lower value (by saddle point theorem for zero-sum games)
        assert H_safety >= H_opposite - 1e-10


# =============================================================================
# Test: Input validation
# =============================================================================


class TestInputValidation:
    """Tests for input validation."""

    def test_dimension_mismatch_raises(self, G_u_hcw: np.ndarray) -> None:
        """Test that dimension mismatch raises error."""
        p_wrong = np.array([1, 2, 3])  # 3D instead of 4D

        with pytest.raises(ValueError, match="must match"):
            optimal_control(p_wrong, G_u_hcw, 0.01)

    def test_wrong_p_ndim_raises(self, G_u_hcw: np.ndarray) -> None:
        """Test that non-1D p raises error."""
        p_2d = np.array([[1, 2, 3, 4]])

        with pytest.raises(ValueError, match="1D"):
            optimal_control(p_2d, G_u_hcw, 0.01)

    def test_wrong_G_ndim_raises(self) -> None:
        """Test that non-2D G raises error."""
        p = np.array([1, 2, 3, 4])
        G_1d = np.array([1, 2, 3, 4])

        with pytest.raises(ValueError, match="2D"):
            optimal_control(p, G_1d, 0.01)

    def test_invalid_mode_raises(self, G_u_hcw: np.ndarray) -> None:
        """Test that invalid mode raises error."""
        p = np.array([1, 2, 3, 4])

        with pytest.raises(ValueError, match="mode must be"):
            optimal_control(p, G_u_hcw, 0.01, mode="invalid")
