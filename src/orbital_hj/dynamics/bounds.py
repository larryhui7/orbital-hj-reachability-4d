"""
Bounds structures for control and disturbance sets.

This module defines box constraint sets for the 2D control and disturbance
inputs used in the HCW planar dynamics.

The control set U and disturbance set D are defined as:
    U = {u ∈ R² : |u_x| ≤ u_max, |u_y| ≤ u_max}
    D = {d ∈ R² : |d_x| ≤ d_max, |d_y| ≤ d_max}
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass(frozen=True)
class BoxBounds2D:
    """
    2D box (hyperrectangle) constraint set.

    Represents the set: {v ∈ R² : lo ≤ v ≤ hi} (element-wise).

    Attributes:
        lo: Lower bounds array of shape (2,).
        hi: Upper bounds array of shape (2,).
    """

    lo: NDArray[np.floating]
    hi: NDArray[np.floating]

    def __post_init__(self) -> None:
        """Validate bounds."""
        if self.lo.shape != (2,) or self.hi.shape != (2,):
            raise ValueError("Bounds must have shape (2,)")
        if np.any(self.lo > self.hi):
            raise ValueError("lo must be <= hi element-wise")

    @classmethod
    def symmetric(cls, max_val: float) -> "BoxBounds2D":
        """
        Create symmetric box bounds: [-max_val, max_val] × [-max_val, max_val].

        Args:
            max_val: Maximum magnitude (must be non-negative).

        Returns:
            BoxBounds2D with symmetric bounds.
        """
        if max_val < 0:
            raise ValueError("max_val must be non-negative")
        return cls(
            lo=np.array([-max_val, -max_val]),
            hi=np.array([max_val, max_val]),
        )

    @classmethod
    def asymmetric(
        cls,
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
    ) -> "BoxBounds2D":
        """
        Create asymmetric box bounds.

        Args:
            x_bounds: (lo_x, hi_x) bounds for first component.
            y_bounds: (lo_y, hi_y) bounds for second component.

        Returns:
            BoxBounds2D with specified bounds.
        """
        return cls(
            lo=np.array([x_bounds[0], y_bounds[0]]),
            hi=np.array([x_bounds[1], y_bounds[1]]),
        )

    def contains(self, v: NDArray[np.floating]) -> bool:
        """
        Check if a vector is inside the bounds.

        Args:
            v: Vector of shape (2,) or (n, 2).

        Returns:
            True if v is inside bounds (for single vector) or
            boolean array of shape (n,) for multiple vectors.
        """
        v = np.atleast_2d(v)
        inside = np.all((v >= self.lo) & (v <= self.hi), axis=-1)
        if inside.shape == (1,):
            return bool(inside[0])
        return inside

    def clip(self, v: NDArray[np.floating]) -> NDArray[np.floating]:
        """
        Clip a vector to the bounds.

        Args:
            v: Vector of shape (2,) or (n, 2).

        Returns:
            Clipped vector with same shape as input.
        """
        return np.clip(v, self.lo, self.hi)

    def sample_uniform(
        self,
        n: int = 1,
        rng: np.random.Generator | None = None,
    ) -> NDArray[np.floating]:
        """
        Sample uniformly from the box.

        Args:
            n: Number of samples.
            rng: Random number generator (uses default if None).

        Returns:
            Array of shape (n, 2) with uniform samples.
        """
        if rng is None:
            rng = np.random.default_rng()
        return rng.uniform(self.lo, self.hi, size=(n, 2))

    def vertices(self) -> NDArray[np.floating]:
        """
        Get the 4 vertices of the 2D box.

        Returns:
            Array of shape (4, 2) with corner vertices.
        """
        return np.array([
            [self.lo[0], self.lo[1]],
            [self.lo[0], self.hi[1]],
            [self.hi[0], self.lo[1]],
            [self.hi[0], self.hi[1]],
        ])

    @property
    def volume(self) -> float:
        """Area of the 2D box."""
        return float(np.prod(self.hi - self.lo))

    @property
    def center(self) -> NDArray[np.floating]:
        """Center point of the box."""
        return (self.lo + self.hi) / 2

    def __repr__(self) -> str:
        return f"BoxBounds2D(lo={self.lo.tolist()}, hi={self.hi.tolist()})"


@dataclass(frozen=True)
class ControlBounds:
    """
    Control input bounds for HCW dynamics.

    The control set U is defined as:
        U = {u ∈ R² : |u_x| ≤ u_max, |u_y| ≤ u_max}

    where u = [u_x, u_y] are thrust accelerations in m/s².

    Attributes:
        u_max: Maximum control acceleration magnitude (m/s²).
        box: Underlying BoxBounds2D representation.
    """

    u_max: float
    box: BoxBounds2D

    def __init__(self, u_max: float) -> None:
        """
        Create control bounds.

        Args:
            u_max: Maximum control acceleration magnitude (m/s², must be ≥ 0).
        """
        if u_max < 0:
            raise ValueError(f"u_max must be non-negative, got {u_max}")
        object.__setattr__(self, "u_max", u_max)
        object.__setattr__(self, "box", BoxBounds2D.symmetric(u_max))

    @property
    def lo(self) -> NDArray[np.floating]:
        """Lower bounds [-u_max, -u_max]."""
        return self.box.lo

    @property
    def hi(self) -> NDArray[np.floating]:
        """Upper bounds [u_max, u_max]."""
        return self.box.hi

    def contains(self, u: NDArray[np.floating]) -> bool:
        """Check if control input is admissible."""
        return self.box.contains(u)

    def clip(self, u: NDArray[np.floating]) -> NDArray[np.floating]:
        """Clip control to admissible set."""
        return self.box.clip(u)

    def __repr__(self) -> str:
        return f"ControlBounds(u_max={self.u_max})"


@dataclass(frozen=True)
class DisturbanceBounds:
    """
    Disturbance input bounds for HCW dynamics.

    The disturbance set D is defined as:
        D = {d ∈ R² : |d_x| ≤ d_max, |d_y| ≤ d_max}

    where d = [d_x, d_y] are disturbance accelerations in m/s².

    Attributes:
        d_max: Maximum disturbance acceleration magnitude (m/s²).
        box: Underlying BoxBounds2D representation.
    """

    d_max: float
    box: BoxBounds2D

    def __init__(self, d_max: float) -> None:
        """
        Create disturbance bounds.

        Args:
            d_max: Maximum disturbance acceleration magnitude (m/s², must be ≥ 0).
        """
        if d_max < 0:
            raise ValueError(f"d_max must be non-negative, got {d_max}")
        object.__setattr__(self, "d_max", d_max)
        object.__setattr__(self, "box", BoxBounds2D.symmetric(d_max))

    @property
    def lo(self) -> NDArray[np.floating]:
        """Lower bounds [-d_max, -d_max]."""
        return self.box.lo

    @property
    def hi(self) -> NDArray[np.floating]:
        """Upper bounds [d_max, d_max]."""
        return self.box.hi

    def contains(self, d: NDArray[np.floating]) -> bool:
        """Check if disturbance is within bounds."""
        return self.box.contains(d)

    def worst_case_vertices(self) -> NDArray[np.floating]:
        """
        Get the 4 vertices (extreme disturbances).

        For adversarial analysis, the worst-case disturbance
        is always at a vertex of the box.

        Returns:
            Array of shape (4, 2) with corner disturbances.
        """
        return self.box.vertices()

    def __repr__(self) -> str:
        return f"DisturbanceBounds(d_max={self.d_max})"
