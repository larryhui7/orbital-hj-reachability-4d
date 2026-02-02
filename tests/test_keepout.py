"""
Unit tests for keep-out set signed distance functions.

These tests verify:
1. V0 == 0 on the boundary (||pos|| = R_KO)
2. V0 < 0 inside the disk (||pos|| < R_KO)
3. V0 > 0 outside the disk (||pos|| > R_KO)
4. Vectorized operations work correctly
5. Grid generation produces correct shapes and values
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_less

from orbital_hj.sets import (
    KeepOutSet,
    signed_distance_keepout,
    signed_distance_keepout_batch,
    generate_V0_on_grid,
)
from orbital_hj.sets.keepout import (
    create_keepout_target_function,
    multiple_keepout_union,
)


# =============================================================================
# Test fixtures
# =============================================================================


@pytest.fixture
def R_KO() -> float:
    """Standard keep-out radius for tests."""
    return 50.0


@pytest.fixture
def keepout(R_KO: float) -> KeepOutSet:
    """Standard KeepOutSet instance."""
    return KeepOutSet(R_KO=R_KO)


@pytest.fixture
def state_at_origin() -> np.ndarray:
    """State at the origin (inside any keep-out zone)."""
    return np.array([0.0, 0.0, 0.0, 0.0])


@pytest.fixture
def state_on_boundary(R_KO: float) -> np.ndarray:
    """State exactly on the keep-out boundary."""
    # ||pos|| = R_KO (use 3-4-5 triangle scaled to R_KO)
    scale = R_KO / 5.0
    return np.array([3.0 * scale, 4.0 * scale, 0.0, 0.0])


@pytest.fixture
def state_outside(R_KO: float) -> np.ndarray:
    """State clearly outside the keep-out zone."""
    return np.array([2 * R_KO, 0.0, 0.0, 0.0])


# =============================================================================
# Test: Core signed distance function
# =============================================================================


class TestSignedDistanceKeepout:
    """Tests for the scalar signed_distance_keepout function."""

    def test_zero_on_boundary(self, R_KO: float, state_on_boundary: np.ndarray) -> None:
        """V0 == 0 exactly on the boundary."""
        V0 = signed_distance_keepout(state_on_boundary, R_KO)
        assert_allclose(V0, 0.0, atol=1e-12)

    def test_negative_inside(self, R_KO: float, state_at_origin: np.ndarray) -> None:
        """V0 < 0 inside the disk."""
        V0 = signed_distance_keepout(state_at_origin, R_KO)
        assert V0 < 0
        assert_allclose(V0, -R_KO)  # At origin, V0 = 0 - R_KO

    def test_positive_outside(self, R_KO: float, state_outside: np.ndarray) -> None:
        """V0 > 0 outside the disk."""
        V0 = signed_distance_keepout(state_outside, R_KO)
        assert V0 > 0
        assert_allclose(V0, R_KO)  # At 2*R_KO, V0 = 2*R_KO - R_KO = R_KO

    def test_boundary_points_x_axis(self, R_KO: float) -> None:
        """Test boundary points along x-axis."""
        z_pos = np.array([R_KO, 0.0, 0.0, 0.0])
        z_neg = np.array([-R_KO, 0.0, 0.0, 0.0])

        assert_allclose(signed_distance_keepout(z_pos, R_KO), 0.0, atol=1e-12)
        assert_allclose(signed_distance_keepout(z_neg, R_KO), 0.0, atol=1e-12)

    def test_boundary_points_y_axis(self, R_KO: float) -> None:
        """Test boundary points along y-axis."""
        z_pos = np.array([0.0, R_KO, 0.0, 0.0])
        z_neg = np.array([0.0, -R_KO, 0.0, 0.0])

        assert_allclose(signed_distance_keepout(z_pos, R_KO), 0.0, atol=1e-12)
        assert_allclose(signed_distance_keepout(z_neg, R_KO), 0.0, atol=1e-12)

    def test_boundary_diagonal(self, R_KO: float) -> None:
        """Test boundary point at 45 degrees."""
        r = R_KO / np.sqrt(2)  # ||[r, r]|| = R_KO
        z = np.array([r, r, 0.0, 0.0])

        assert_allclose(signed_distance_keepout(z, R_KO), 0.0, atol=1e-12)

    def test_velocity_independence(self, R_KO: float) -> None:
        """V0 should not depend on velocity states."""
        z1 = np.array([R_KO, 0.0, 0.0, 0.0])
        z2 = np.array([R_KO, 0.0, 1.5, -2.3])
        z3 = np.array([R_KO, 0.0, -100.0, 100.0])

        V0_1 = signed_distance_keepout(z1, R_KO)
        V0_2 = signed_distance_keepout(z2, R_KO)
        V0_3 = signed_distance_keepout(z3, R_KO)

        assert_allclose(V0_1, V0_2, atol=1e-12)
        assert_allclose(V0_1, V0_3, atol=1e-12)

    def test_specific_distance_values(self, R_KO: float) -> None:
        """Test specific distance calculations."""
        # At origin: distance = 0 - R_KO = -R_KO
        z_origin = np.array([0.0, 0.0, 0.0, 0.0])
        assert_allclose(signed_distance_keepout(z_origin, R_KO), -R_KO)

        # At (R_KO/2, 0): distance = R_KO/2 - R_KO = -R_KO/2
        z_half = np.array([R_KO / 2, 0.0, 0.0, 0.0])
        assert_allclose(signed_distance_keepout(z_half, R_KO), -R_KO / 2)

        # At (2*R_KO, 0): distance = 2*R_KO - R_KO = R_KO
        z_double = np.array([2 * R_KO, 0.0, 0.0, 0.0])
        assert_allclose(signed_distance_keepout(z_double, R_KO), R_KO)

    def test_with_offset_center(self) -> None:
        """Test with non-origin center."""
        R_KO = 50.0
        center = (100.0, 200.0)

        # State at the center (should be -R_KO)
        z_center = np.array([100.0, 200.0, 0.0, 0.0])
        assert_allclose(signed_distance_keepout(z_center, R_KO, center), -R_KO)

        # State on boundary
        z_boundary = np.array([100.0 + R_KO, 200.0, 0.0, 0.0])
        assert_allclose(signed_distance_keepout(z_boundary, R_KO, center), 0.0, atol=1e-12)

        # State outside
        z_outside = np.array([100.0 + 2 * R_KO, 200.0, 0.0, 0.0])
        assert_allclose(signed_distance_keepout(z_outside, R_KO, center), R_KO)

    def test_invalid_state_shape_raises(self, R_KO: float) -> None:
        """Test that wrong state shape raises error."""
        z_wrong = np.array([1.0, 2.0, 3.0])  # shape (3,)
        with pytest.raises(ValueError, match="shape"):
            signed_distance_keepout(z_wrong, R_KO)

    def test_invalid_R_KO_raises(self) -> None:
        """Test that non-positive R_KO raises error."""
        z = np.array([0.0, 0.0, 0.0, 0.0])

        with pytest.raises(ValueError, match="positive"):
            signed_distance_keepout(z, R_KO=0.0)

        with pytest.raises(ValueError, match="positive"):
            signed_distance_keepout(z, R_KO=-50.0)


# =============================================================================
# Test: Batch signed distance function
# =============================================================================


class TestSignedDistanceBatch:
    """Tests for the vectorized signed_distance_keepout_batch function."""

    def test_batch_matches_single(self, R_KO: float) -> None:
        """Batch evaluation should match individual evaluations."""
        states = np.array([
            [0.0, 0.0, 0.0, 0.0],
            [R_KO, 0.0, 0.0, 0.0],
            [2 * R_KO, 0.0, 0.5, -0.5],
        ])

        V0_batch = signed_distance_keepout_batch(states, R_KO)

        for i, z in enumerate(states):
            V0_single = signed_distance_keepout(z, R_KO)
            assert_allclose(V0_batch[i], V0_single)

    def test_batch_output_shape(self, R_KO: float) -> None:
        """Test that batch output has correct shape."""
        n = 100
        states = np.random.randn(n, 4) * 100

        V0 = signed_distance_keepout_batch(states, R_KO)
        assert V0.shape == (n,)

    def test_single_state_in_batch(self, R_KO: float) -> None:
        """Test batch function with single state (1D input)."""
        z = np.array([R_KO, 0.0, 0.0, 0.0])

        V0 = signed_distance_keepout_batch(z, R_KO)
        assert np.isscalar(V0) or V0.shape == ()
        assert_allclose(V0, 0.0, atol=1e-12)

    def test_all_inside(self, R_KO: float) -> None:
        """Test batch where all states are inside."""
        n = 50
        # Random positions with ||pos|| < R_KO
        angles = np.random.uniform(0, 2 * np.pi, n)
        radii = np.random.uniform(0, R_KO * 0.9, n)
        x = radii * np.cos(angles)
        y = radii * np.sin(angles)
        vx = np.random.randn(n)
        vy = np.random.randn(n)

        states = np.column_stack([x, y, vx, vy])
        V0 = signed_distance_keepout_batch(states, R_KO)

        assert np.all(V0 < 0), "All states inside should have V0 < 0"

    def test_all_outside(self, R_KO: float) -> None:
        """Test batch where all states are outside."""
        n = 50
        # Random positions with ||pos|| > R_KO
        angles = np.random.uniform(0, 2 * np.pi, n)
        radii = np.random.uniform(R_KO * 1.1, R_KO * 5, n)
        x = radii * np.cos(angles)
        y = radii * np.sin(angles)
        vx = np.random.randn(n)
        vy = np.random.randn(n)

        states = np.column_stack([x, y, vx, vy])
        V0 = signed_distance_keepout_batch(states, R_KO)

        assert np.all(V0 > 0), "All states outside should have V0 > 0"


# =============================================================================
# Test: Grid generation
# =============================================================================


class TestGenerateV0OnGrid:
    """Tests for generate_V0_on_grid function."""

    def test_output_shape(self, R_KO: float) -> None:
        """Test that output has correct shape."""
        x = np.linspace(-100, 100, 21)
        y = np.linspace(-100, 100, 21)
        vx = np.linspace(-1, 1, 5)
        vy = np.linspace(-1, 1, 5)

        V0 = generate_V0_on_grid((x, y, vx, vy), R_KO)

        assert V0.shape == (21, 21, 5, 5)

    def test_origin_value(self, R_KO: float) -> None:
        """Test value at origin (center of grid)."""
        x = np.linspace(-100, 100, 21)  # 0 is at index 10
        y = np.linspace(-100, 100, 21)  # 0 is at index 10
        vx = np.linspace(-1, 1, 5)
        vy = np.linspace(-1, 1, 5)

        V0 = generate_V0_on_grid((x, y, vx, vy), R_KO)

        # At origin (x=0, y=0), V0 should be -R_KO for all velocities
        V0_origin = V0[10, 10, :, :]
        assert_allclose(V0_origin, -R_KO)

    def test_boundary_values(self, R_KO: float) -> None:
        """Test values near the boundary."""
        # Create grid that includes boundary point
        x = np.array([-R_KO, 0, R_KO])
        y = np.array([-R_KO, 0, R_KO])
        vx = np.array([0.0])
        vy = np.array([0.0])

        V0 = generate_V0_on_grid((x, y, vx, vy), R_KO)

        # Corners: ||pos|| = R_KO * sqrt(2) > R_KO (outside)
        # Edges: ||pos|| = R_KO (boundary)
        # Center: ||pos|| = 0 (inside)

        # Center (x=0, y=0): V0 = -R_KO
        assert_allclose(V0[1, 1, 0, 0], -R_KO)

        # Edge (x=R_KO, y=0): V0 = 0
        assert_allclose(V0[2, 1, 0, 0], 0.0, atol=1e-12)

        # Edge (x=0, y=R_KO): V0 = 0
        assert_allclose(V0[1, 2, 0, 0], 0.0, atol=1e-12)

    def test_velocity_independence_on_grid(self, R_KO: float) -> None:
        """V0 grid values should be constant across velocity dimensions."""
        x = np.linspace(-100, 100, 11)
        y = np.linspace(-100, 100, 11)
        vx = np.linspace(-2, 2, 5)
        vy = np.linspace(-2, 2, 5)

        V0 = generate_V0_on_grid((x, y, vx, vy), R_KO)

        # For any fixed (i, j), V0[i, j, :, :] should be constant
        for i in range(11):
            for j in range(11):
                V0_slice = V0[i, j, :, :]
                assert_allclose(V0_slice, V0_slice[0, 0])

    def test_sign_regions(self, R_KO: float) -> None:
        """Test that sign regions are correct."""
        x = np.linspace(-100, 100, 41)
        y = np.linspace(-100, 100, 41)
        vx = np.array([0.0])
        vy = np.array([0.0])

        V0 = generate_V0_on_grid((x, y, vx, vy), R_KO)
        V0_2d = V0[:, :, 0, 0]

        # Check some inside points
        mid = 20  # Index of origin
        assert V0_2d[mid, mid] < 0  # origin

        # Check some boundary-ish points (R_KO = 50, grid spacing = 5)
        # At index 20 ± 10, x = ±50

        # Check some outside points
        assert V0_2d[0, 0] > 0  # corner (-100, -100)
        assert V0_2d[-1, -1] > 0  # corner (100, 100)


# =============================================================================
# Test: KeepOutSet class
# =============================================================================


class TestKeepOutSetClass:
    """Tests for the KeepOutSet class."""

    def test_creation(self, R_KO: float) -> None:
        """Test basic class creation."""
        keepout = KeepOutSet(R_KO=R_KO)
        assert keepout.R_KO == R_KO
        assert keepout.center == (0.0, 0.0)

    def test_creation_with_center(self) -> None:
        """Test creation with non-origin center."""
        keepout = KeepOutSet(R_KO=50.0, center=(100.0, 200.0))
        assert keepout.center == (100.0, 200.0)

    def test_invalid_R_KO_raises(self) -> None:
        """Test that non-positive R_KO raises error."""
        with pytest.raises(ValueError, match="positive"):
            KeepOutSet(R_KO=0.0)

        with pytest.raises(ValueError, match="positive"):
            KeepOutSet(R_KO=-10.0)

    def test_callable_interface(self, keepout: KeepOutSet, R_KO: float) -> None:
        """Test that class is callable."""
        z = np.array([R_KO, 0.0, 0.0, 0.0])
        V0 = keepout(z)
        assert_allclose(V0, 0.0, atol=1e-12)

    def test_is_inside(self, keepout: KeepOutSet) -> None:
        """Test is_inside method."""
        z_inside = np.array([0.0, 0.0, 0.0, 0.0])
        z_outside = np.array([100.0, 0.0, 0.0, 0.0])

        assert keepout.is_inside(z_inside) is True
        assert keepout.is_inside(z_outside) is False

    def test_is_outside(self, keepout: KeepOutSet) -> None:
        """Test is_outside method."""
        z_inside = np.array([0.0, 0.0, 0.0, 0.0])
        z_outside = np.array([100.0, 0.0, 0.0, 0.0])

        assert keepout.is_outside(z_inside) is False
        assert keepout.is_outside(z_outside) is True

    def test_is_on_boundary(self, keepout: KeepOutSet, R_KO: float) -> None:
        """Test is_on_boundary method."""
        z_boundary = np.array([R_KO, 0.0, 0.0, 0.0])
        z_inside = np.array([0.0, 0.0, 0.0, 0.0])
        z_outside = np.array([100.0, 0.0, 0.0, 0.0])

        assert keepout.is_on_boundary(z_boundary) is True
        assert keepout.is_on_boundary(z_inside) is False
        assert keepout.is_on_boundary(z_outside) is False

    def test_batch_classification(self, keepout: KeepOutSet, R_KO: float) -> None:
        """Test batch is_inside/is_outside."""
        states = np.array([
            [0.0, 0.0, 0.0, 0.0],      # inside
            [R_KO, 0.0, 0.0, 0.0],     # boundary
            [2 * R_KO, 0.0, 0.0, 0.0],  # outside
        ])

        inside = keepout.is_inside(states)
        outside = keepout.is_outside(states)

        assert inside[0] is True or inside[0] == True
        assert inside[2] is False or inside[2] == False
        assert outside[0] is False or outside[0] == False
        assert outside[2] is True or outside[2] == True

    def test_boundary_points_2d(self, keepout: KeepOutSet, R_KO: float) -> None:
        """Test boundary point generation."""
        points = keepout.boundary_points_2d(n_points=100)

        assert points.shape == (100, 2)

        # All points should be at distance R_KO from center
        distances = np.linalg.norm(points, axis=1)
        assert_allclose(distances, R_KO, rtol=1e-10)

    def test_area_and_circumference(self, keepout: KeepOutSet, R_KO: float) -> None:
        """Test geometric properties."""
        assert_allclose(keepout.area, np.pi * R_KO**2)
        assert_allclose(keepout.circumference, 2 * np.pi * R_KO)

    def test_on_grid(self, keepout: KeepOutSet, R_KO: float) -> None:
        """Test on_grid method."""
        x = np.linspace(-100, 100, 11)
        y = np.linspace(-100, 100, 11)
        vx = np.array([0.0])
        vy = np.array([0.0])

        V0 = keepout.on_grid((x, y, vx, vy))

        assert V0.shape == (11, 11, 1, 1)


# =============================================================================
# Test: Utility functions
# =============================================================================


class TestUtilityFunctions:
    """Tests for utility functions."""

    def test_create_keepout_target_function(self) -> None:
        """Test target function factory."""
        target_fn = create_keepout_target_function(R_KO=50.0)
        assert callable(target_fn)

    def test_multiple_keepout_union(self) -> None:
        """Test union of multiple keep-out zones."""
        keepouts = [
            KeepOutSet(R_KO=50.0, center=(0.0, 0.0)),
            KeepOutSet(R_KO=30.0, center=(100.0, 0.0)),
        ]

        # State at origin: inside first zone
        z1 = np.array([0.0, 0.0, 0.0, 0.0])
        V0_1 = multiple_keepout_union(z1, keepouts)
        assert V0_1 < 0

        # State at (100, 0): inside second zone
        z2 = np.array([100.0, 0.0, 0.0, 0.0])
        V0_2 = multiple_keepout_union(z2, keepouts)
        assert V0_2 < 0

        # State far away: outside both
        z3 = np.array([200.0, 200.0, 0.0, 0.0])
        V0_3 = multiple_keepout_union(z3, keepouts)
        assert V0_3 > 0

    def test_union_takes_minimum(self) -> None:
        """Test that union uses minimum distance."""
        keepouts = [
            KeepOutSet(R_KO=50.0, center=(0.0, 0.0)),
            KeepOutSet(R_KO=50.0, center=(200.0, 0.0)),
        ]

        # State equidistant from both centers
        z = np.array([100.0, 0.0, 0.0, 0.0])

        # Distance from each center is 100m, so V0 = 100 - 50 = 50 for each
        V0_union = multiple_keepout_union(z, keepouts)
        V0_expected = 100.0 - 50.0  # = 50
        assert_allclose(V0_union, V0_expected)

    def test_empty_keepouts_raises(self) -> None:
        """Test that empty keepout list raises error."""
        z = np.array([0.0, 0.0, 0.0, 0.0])

        with pytest.raises(ValueError, match="At least one"):
            multiple_keepout_union(z, [])


# =============================================================================
# Test: Edge cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases and numerical precision."""

    def test_very_small_radius(self) -> None:
        """Test with very small keep-out radius."""
        R_KO = 1e-6
        keepout = KeepOutSet(R_KO=R_KO)

        z_in = np.array([0.0, 0.0, 0.0, 0.0])
        z_out = np.array([1e-5, 0.0, 0.0, 0.0])

        assert keepout.is_inside(z_in)
        assert keepout.is_outside(z_out)

    def test_very_large_radius(self) -> None:
        """Test with very large keep-out radius."""
        R_KO = 1e6
        keepout = KeepOutSet(R_KO=R_KO)

        z_in = np.array([1e5, 1e5, 0.0, 0.0])  # ||pos|| = sqrt(2)*1e5 < 1e6
        z_out = np.array([1e6, 1e6, 0.0, 0.0])  # ||pos|| = sqrt(2)*1e6 > 1e6

        assert keepout.is_inside(z_in)
        assert keepout.is_outside(z_out)

    def test_very_small_distance_from_boundary(self) -> None:
        """Test numerical precision near boundary."""
        R_KO = 50.0
        eps = 1e-12

        z_inside = np.array([R_KO - eps, 0.0, 0.0, 0.0])
        z_outside = np.array([R_KO + eps, 0.0, 0.0, 0.0])

        V0_inside = signed_distance_keepout(z_inside, R_KO)
        V0_outside = signed_distance_keepout(z_outside, R_KO)

        assert V0_inside < 0
        assert V0_outside > 0
