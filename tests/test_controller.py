"""
Tests for the safety controller module.

Uses synthetic quadratic value functions where gradients are analytically known
to verify interpolation accuracy and optimal control directionality.
"""

from __future__ import annotations

import numpy as np
import pytest

from orbital_hj.controller import (
    compute_gradients,
    interpolate_V_and_grad,
    u_star,
    shield_policy,
    SafetyController,
    ControllerConfig,
)


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def simple_grid_2d() -> tuple[np.ndarray, ...]:
    """Simple 2D grid for testing."""
    x = np.linspace(-10, 10, 41)
    y = np.linspace(-10, 10, 41)
    return (x, y)


@pytest.fixture
def quadratic_V_2d(simple_grid_2d) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """
    Quadratic value function V = x^2 + y^2 - R^2.
    
    Gradient: [2x, 2y]
    """
    x, y = simple_grid_2d
    X, Y = np.meshgrid(x, y, indexing="ij")
    R = 5.0
    V = X**2 + Y**2 - R**2
    return V, simple_grid_2d


@pytest.fixture
def grid_axes_4d() -> tuple[np.ndarray, ...]:
    """4D grid for orbital dynamics."""
    x = np.linspace(-100, 100, 21)
    y = np.linspace(-100, 100, 21)
    vx = np.linspace(-1, 1, 11)
    vy = np.linspace(-1, 1, 11)
    return (x, y, vx, vy)


@pytest.fixture
def quadratic_V_4d(grid_axes_4d) -> np.ndarray:
    """
    Quadratic value function V = x^2 + y^2 - R^2 (velocity independent).
    
    Gradient: [2x, 2y, 0, 0]
    """
    x, y, vx, vy = grid_axes_4d
    X, Y, VX, VY = np.meshgrid(x, y, vx, vy, indexing="ij")
    R = 50.0
    V = X**2 + Y**2 - R**2
    return V


@pytest.fixture
def linear_V_4d(grid_axes_4d) -> np.ndarray:
    """
    Linear value function V = x + 2*y - 3*vx + 4*vy.
    
    Gradient: [1, 2, -3, 4] (constant everywhere)
    """
    x, y, vx, vy = grid_axes_4d
    X, Y, VX, VY = np.meshgrid(x, y, vx, vy, indexing="ij")
    V = X + 2*Y - 3*VX + 4*VY
    return V


# =============================================================================
# Test gradient computation
# =============================================================================


class TestComputeGradients:
    """Tests for compute_gradients."""
    
    def test_constant_function(self, grid_axes_4d):
        """Gradient of constant function should be zero."""
        V = np.ones((21, 21, 11, 11)) * 42.0
        grad_V = compute_gradients(V, grid_axes_4d)
        
        for i, g in enumerate(grad_V):
            assert np.allclose(g, 0, atol=1e-10), f"Dim {i} gradient not zero"
    
    def test_linear_function(self, linear_V_4d, grid_axes_4d):
        """Gradient of linear function should be constant."""
        grad_V = compute_gradients(linear_V_4d, grid_axes_4d)
        
        # Expected: [1, 2, -3, 4]
        expected = [1.0, 2.0, -3.0, 4.0]
        
        for i, (g, exp) in enumerate(zip(grad_V, expected)):
            # Check interior points (boundary may have numerical artifacts)
            interior = g[2:-2, 2:-2, 2:-2, 2:-2]
            assert np.allclose(interior, exp, rtol=1e-4), \
                f"Dim {i} gradient: expected {exp}, got mean {interior.mean():.4f}"
    
    def test_quadratic_function(self, quadratic_V_4d, grid_axes_4d):
        """Gradient of x^2 + y^2 should be [2x, 2y, 0, 0]."""
        grad_V = compute_gradients(quadratic_V_4d, grid_axes_4d)
        
        x, y, vx, vy = grid_axes_4d
        X, Y, VX, VY = np.meshgrid(x, y, vx, vy, indexing="ij")
        
        # ∂V/∂x = 2x
        expected_gx = 2 * X
        # ∂V/∂y = 2y
        expected_gy = 2 * Y
        
        # Check interior points
        interior_slice = (slice(2, -2), slice(2, -2), slice(2, -2), slice(2, -2))
        
        assert np.allclose(
            grad_V[0][interior_slice], 
            expected_gx[interior_slice], 
            rtol=0.05
        ), "∂V/∂x incorrect"
        
        assert np.allclose(
            grad_V[1][interior_slice], 
            expected_gy[interior_slice], 
            rtol=0.05
        ), "∂V/∂y incorrect"
        
        # Velocity gradients should be ~0
        assert np.allclose(grad_V[2][interior_slice], 0, atol=1e-8), "∂V/∂vx should be 0"
        assert np.allclose(grad_V[3][interior_slice], 0, atol=1e-8), "∂V/∂vy should be 0"
    
    def test_output_shape(self, quadratic_V_4d, grid_axes_4d):
        """Gradient arrays should have same shape as V."""
        grad_V = compute_gradients(quadratic_V_4d, grid_axes_4d)
        
        assert len(grad_V) == 4
        for g in grad_V:
            assert g.shape == quadratic_V_4d.shape
    
    def test_different_methods(self, linear_V_4d, grid_axes_4d):
        """All methods should give similar results for linear function."""
        grad_central = compute_gradients(linear_V_4d, grid_axes_4d, method="central")
        grad_forward = compute_gradients(linear_V_4d, grid_axes_4d, method="forward")
        grad_backward = compute_gradients(linear_V_4d, grid_axes_4d, method="backward")
        
        # Interior should match
        interior = (slice(2, -2), slice(2, -2), slice(2, -2), slice(2, -2))
        for i in range(4):
            assert np.allclose(
                grad_central[i][interior], 
                grad_forward[i][interior], 
                rtol=0.1
            )
            assert np.allclose(
                grad_central[i][interior], 
                grad_backward[i][interior], 
                rtol=0.1
            )


# =============================================================================
# Test interpolation
# =============================================================================


class TestInterpolation:
    """Tests for interpolate_V_and_grad."""
    
    def test_at_grid_points(self, linear_V_4d, grid_axes_4d):
        """Interpolation at grid points should match exactly."""
        grad_V = compute_gradients(linear_V_4d, grid_axes_4d)
        
        # Query at a grid point
        z = np.array([[0.0, 0.0, 0.0, 0.0]])
        V_interp, grad_interp = interpolate_V_and_grad(z, linear_V_4d, grad_V, grid_axes_4d)
        
        # V = 0 + 0 - 0 + 0 = 0
        assert np.isclose(V_interp[0], 0.0, atol=1e-6)
    
    def test_between_grid_points(self, linear_V_4d, grid_axes_4d):
        """Interpolation between grid points should be accurate for linear V."""
        grad_V = compute_gradients(linear_V_4d, grid_axes_4d)
        
        # Query at midpoint
        z = np.array([[5.0, 10.0, 0.5, -0.5]])
        V_interp, grad_interp = interpolate_V_and_grad(z, linear_V_4d, grad_V, grid_axes_4d)
        
        # V = 5 + 2*10 - 3*0.5 + 4*(-0.5) = 5 + 20 - 1.5 - 2 = 21.5
        expected_V = 5.0 + 2*10.0 - 3*0.5 + 4*(-0.5)
        assert np.isclose(V_interp[0], expected_V, rtol=0.01)
        
        # Gradient should be [1, 2, -3, 4]
        expected_grad = np.array([1.0, 2.0, -3.0, 4.0])
        assert np.allclose(grad_interp[0], expected_grad, rtol=0.1)
    
    def test_quadratic_gradient(self, quadratic_V_4d, grid_axes_4d):
        """Gradient of quadratic V should match analytic."""
        grad_V = compute_gradients(quadratic_V_4d, grid_axes_4d)
        
        # Query at known point
        z = np.array([[30.0, 40.0, 0.0, 0.0]])
        V_interp, grad_interp = interpolate_V_and_grad(z, quadratic_V_4d, grad_V, grid_axes_4d)
        
        # V = 30^2 + 40^2 - 50^2 = 900 + 1600 - 2500 = 0
        expected_V = 30**2 + 40**2 - 50**2
        assert np.isclose(V_interp[0], expected_V, rtol=0.1)
        
        # Gradient = [2*30, 2*40, 0, 0] = [60, 80, 0, 0]
        assert np.isclose(grad_interp[0, 0], 60, rtol=0.1)  # ∂V/∂x
        assert np.isclose(grad_interp[0, 1], 80, rtol=0.1)  # ∂V/∂y
        assert np.isclose(grad_interp[0, 2], 0, atol=1)     # ∂V/∂vx
        assert np.isclose(grad_interp[0, 3], 0, atol=1)     # ∂V/∂vy
    
    def test_batch_interpolation(self, linear_V_4d, grid_axes_4d):
        """Should handle batch queries."""
        grad_V = compute_gradients(linear_V_4d, grid_axes_4d)
        
        # Multiple queries
        z = np.array([
            [0.0, 0.0, 0.0, 0.0],
            [10.0, 20.0, 0.5, -0.5],
            [-10.0, -20.0, -0.5, 0.5],
        ])
        V_interp, grad_interp = interpolate_V_and_grad(z, linear_V_4d, grad_V, grid_axes_4d)
        
        assert V_interp.shape == (3,)
        assert grad_interp.shape == (3, 4)


# =============================================================================
# Test optimal control
# =============================================================================


class TestUstar:
    """Tests for u_star optimal control."""
    
    def test_basic_directionality(self):
        """Control should oppose gradient direction."""
        # Default G_u: control affects dims 2 and 3
        G_u = np.array([
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ])
        
        # Gradient pointing in +vx direction
        grad_V = np.array([0.0, 0.0, 1.0, 0.0])
        u = u_star(grad_V, u_max=0.01, G_u=G_u)
        
        # Should apply -u_max in u_x direction (to decrease V)
        assert u[0] == -0.01
        assert u[1] == 0.0
    
    def test_both_directions(self):
        """Control should handle both components."""
        G_u = np.array([[0, 0], [0, 0], [1, 0], [0, 1]])
        
        # Gradient pointing +vx and -vy
        grad_V = np.array([0.0, 0.0, 1.0, -1.0])
        u = u_star(grad_V, u_max=0.01, G_u=G_u)
        
        # u_x opposes +1: u_x = -0.01
        # u_y opposes -1: u_y = +0.01
        assert u[0] == -0.01
        assert u[1] == +0.01
    
    def test_zero_gradient(self):
        """Zero gradient should give zero control."""
        grad_V = np.array([0.0, 0.0, 0.0, 0.0])
        u = u_star(grad_V, u_max=0.01)
        
        assert np.allclose(u, 0.0)
    
    def test_batch_computation(self):
        """Should handle batch queries."""
        grad_V = np.array([
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        u = u_star(grad_V, u_max=0.01)
        
        assert u.shape == (3, 2)
        assert u[0, 0] == -0.01  # Opposes +1
        assert u[1, 0] == +0.01  # Opposes -1
        assert u[2, 1] == -0.01  # Opposes +1 in y
    
    def test_safety_game_convention(self):
        """
        Verify control minimizes Hamiltonian (safety game).
        
        H = p^T @ (f + G_u @ u)
        For u affecting vx only: H_u = p_vx * u_x
        To minimize H when p_vx > 0: choose u_x = -u_max
        """
        G_u = np.array([[0, 0], [0, 0], [1, 0], [0, 1]])
        u_max = 1.0
        
        # Test case: p_vx = +1
        grad_V = np.array([0.0, 0.0, 1.0, 0.0])
        u = u_star(grad_V, u_max=u_max, G_u=G_u)
        
        # Compute Hamiltonian contribution from control
        # H_control = grad_V @ G_u @ u = [0,0,1,0] @ [[0,0],[0,0],[1,0],[0,1]] @ u
        #           = [1, 0] @ u = u[0]
        H_control = grad_V @ G_u @ u
        
        # This should be minimized (negative or as small as possible)
        assert H_control == -u_max, "Control should minimize Hamiltonian"
        
        # Compare with opposite control
        u_opp = np.array([u_max, 0])
        H_opp = grad_V @ G_u @ u_opp
        
        assert H_control < H_opp, "Optimal u should give smaller H than opposite"


# =============================================================================
# Test shield policy
# =============================================================================


class TestShieldPolicy:
    """Tests for shield_policy."""
    
    def test_nominal_mode(self):
        """Far from boundary should use nominal control."""
        u_nom = np.array([0.005, -0.003])
        grad_V = np.array([0.0, 0.0, 1.0, 1.0])
        
        u, info = shield_policy(
            z_query=np.array([0, 0, 0, 0]),
            u_nominal=u_nom,
            V_query=100.0,  # Far from boundary
            grad_V_query=grad_V,
            u_max=0.01,
            margin=50.0,
            blend_width=10.0,
        )
        
        assert info["mode"] == "nominal"
        assert np.allclose(u, u_nom)
        assert info["blend_factor"] == 0.0
    
    def test_safe_mode(self):
        """Inside margin should use safe control."""
        u_nom = np.array([0.005, -0.003])
        grad_V = np.array([0.0, 0.0, 1.0, 1.0])
        
        u, info = shield_policy(
            z_query=np.array([0, 0, 0, 0]),
            u_nominal=u_nom,
            V_query=40.0,  # Inside margin (< 50)
            grad_V_query=grad_V,
            u_max=0.01,
            margin=50.0,
            blend_width=10.0,
        )
        
        assert info["mode"] == "safe"
        assert info["blend_factor"] == 1.0
        
        # Should be opposite direction of gradient
        assert u[0] == -0.01
        assert u[1] == -0.01
    
    def test_blend_mode(self):
        """In blend region should interpolate."""
        u_nom = np.array([0.0, 0.0])
        grad_V = np.array([0.0, 0.0, 1.0, 0.0])
        
        u, info = shield_policy(
            z_query=np.array([0, 0, 0, 0]),
            u_nominal=u_nom,
            V_query=55.0,  # In blend region (50 < V < 60)
            grad_V_query=grad_V,
            u_max=0.01,
            margin=50.0,
            blend_width=10.0,
        )
        
        assert info["mode"] == "blend"
        assert 0 < info["blend_factor"] < 1
        
        # blend_factor = (60 - 55) / 10 = 0.5
        assert np.isclose(info["blend_factor"], 0.5)
    
    def test_negative_V(self):
        """Already unsafe (V < 0) should still apply safe control."""
        u_nom = np.array([0.0, 0.0])
        grad_V = np.array([0.0, 0.0, -1.0, 0.0])
        
        u, info = shield_policy(
            z_query=np.array([0, 0, 0, 0]),
            u_nominal=u_nom,
            V_query=-10.0,  # Inside BRT
            grad_V_query=grad_V,
            u_max=0.01,
            margin=50.0,
        )
        
        assert info["mode"] == "safe"
        # Gradient is -1 in vx, so optimal u_x = +0.01
        assert u[0] == +0.01


# =============================================================================
# Test SafetyController class
# =============================================================================


class TestSafetyController:
    """Tests for SafetyController class."""
    
    def test_from_value_function(self, quadratic_V_4d, grid_axes_4d):
        """Create controller from value function."""
        config = ControllerConfig(u_max=0.01, margin=50.0)
        controller = SafetyController.from_value_function(
            quadratic_V_4d, grid_axes_4d, config
        )
        
        assert controller.V.shape == quadratic_V_4d.shape
        assert len(controller.grad_V) == 4
    
    def test_query(self, quadratic_V_4d, grid_axes_4d):
        """Test querying V and gradient."""
        config = ControllerConfig(u_max=0.01)
        controller = SafetyController.from_value_function(
            quadratic_V_4d, grid_axes_4d, config
        )
        
        z = np.array([30.0, 40.0, 0.0, 0.0])
        V_val, grad_val = controller.query(z)
        
        # V = 30^2 + 40^2 - 50^2 = 0
        assert np.isclose(V_val, 0, atol=100)  # Interpolation error
        
        # Gradient ~ [60, 80, 0, 0]
        assert grad_val[0] > 0  # ∂V/∂x > 0 for x > 0
        assert grad_val[1] > 0  # ∂V/∂y > 0 for y > 0
    
    def test_check_safety(self, quadratic_V_4d, grid_axes_4d):
        """Test safety check."""
        config = ControllerConfig()
        controller = SafetyController.from_value_function(
            quadratic_V_4d, grid_axes_4d, config
        )
        
        # Inside circle (V < 0)
        z_inside = np.array([10.0, 10.0, 0.0, 0.0])
        is_safe, margin = controller.check_safety(z_inside)
        assert not is_safe
        assert margin < 0
        
        # Outside circle (V > 0)
        z_outside = np.array([60.0, 60.0, 0.0, 0.0])
        is_safe, margin = controller.check_safety(z_outside)
        assert is_safe
        assert margin > 0
    
    def test_get_control(self, quadratic_V_4d, grid_axes_4d):
        """Test control computation."""
        config = ControllerConfig(u_max=0.01, margin=100.0, blend_width=20.0)
        controller = SafetyController.from_value_function(
            quadratic_V_4d, grid_axes_4d, config
        )
        
        u_nom = np.array([0.0, 0.0])
        
        # Outside boundary and margin
        z_safe = np.array([80.0, 0.0, 0.0, 0.0])
        u, info = controller.get_control(z_safe, u_nom)
        # V = 80^2 - 50^2 = 6400 - 2500 = 3900 > margin + blend
        assert info["mode"] == "nominal"
        
        # Near boundary (inside margin)
        z_near = np.array([55.0, 0.0, 0.0, 0.0])
        u, info = controller.get_control(z_near, u_nom)
        # V = 55^2 - 50^2 = 525 > margin but may be in blend
        # With margin=100, V=525 > 120, so still nominal
    
    def test_get_safe_control_direction(self, quadratic_V_4d, grid_axes_4d):
        """Safe control should push away from center."""
        config = ControllerConfig(u_max=0.01)
        controller = SafetyController.from_value_function(
            quadratic_V_4d, grid_axes_4d, config
        )
        
        # At positive x, gradient points outward (+x direction in position)
        # But control only affects velocity, so u* depends on velocity gradient
        z = np.array([60.0, 0.0, 0.0, 0.0])
        u = controller.get_safe_control(z)
        
        # For V = x^2 + y^2 - R^2, ∂V/∂vx = 0, so u should be ~0
        # (This V doesn't depend on velocity)
        assert np.allclose(u, 0.0, atol=0.001)


class TestControllerWithVelocityDependentV:
    """Test with V that depends on velocity (more realistic)."""
    
    @pytest.fixture
    def velocity_dependent_V(self, grid_axes_4d):
        """V = x^2 + y^2 + vx^2 + vy^2 - R^2."""
        x, y, vx, vy = grid_axes_4d
        X, Y, VX, VY = np.meshgrid(x, y, vx, vy, indexing="ij")
        R = 50.0
        V = X**2 + Y**2 + VX**2 + VY**2 - R**2
        return V
    
    def test_safe_control_opposes_velocity_gradient(
        self, velocity_dependent_V, grid_axes_4d
    ):
        """Control should oppose velocity gradient direction."""
        config = ControllerConfig(u_max=0.01)
        controller = SafetyController.from_value_function(
            velocity_dependent_V, grid_axes_4d, config
        )
        
        # At vx > 0, vy > 0, gradient in velocity directions is positive
        # Safe control should oppose this
        z = np.array([0.0, 0.0, 0.5, 0.5])
        u = controller.get_safe_control(z)
        
        # ∂V/∂vx = 2*vx = 2*0.5 = 1 > 0, so u_x should be negative
        # ∂V/∂vy = 2*vy = 2*0.5 = 1 > 0, so u_y should be negative
        assert u[0] < 0, f"u_x={u[0]} should be negative"
        assert u[1] < 0, f"u_y={u[1]} should be negative"
    
    def test_safe_control_magnitude(self, velocity_dependent_V, grid_axes_4d):
        """Control magnitude should be u_max (bang-bang)."""
        config = ControllerConfig(u_max=0.01)
        controller = SafetyController.from_value_function(
            velocity_dependent_V, grid_axes_4d, config
        )
        
        z = np.array([0.0, 0.0, 0.5, 0.5])
        u = controller.get_safe_control(z)
        
        # Each component should be ±u_max
        assert np.abs(u[0]) == pytest.approx(0.01)
        assert np.abs(u[1]) == pytest.approx(0.01)
