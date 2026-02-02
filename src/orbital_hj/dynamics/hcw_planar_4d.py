"""
4D Planar Hill-Clohessy-Wiltshire (HCW) relative motion dynamics.

This module implements the linearized relative motion equations for a deputy
spacecraft with respect to a chief spacecraft in a circular orbit. Only the
in-plane (x-y) dynamics are modeled, resulting in a 4-dimensional state space.

State Vector:
    z = [x, y, vx, vy]
    
    x  : Radial position (m), positive outward from Earth center
    y  : Along-track position (m), positive in direction of chief velocity
    vx : Radial velocity (m/s)
    vy : Along-track velocity (m/s)

Control Input:
    u = [u_x, u_y]
    
    u_x : Radial thrust acceleration (m/s²)
    u_y : Along-track thrust acceleration (m/s²)

Disturbance Input:
    d = [d_x, d_y]
    
    d_x : Radial disturbance acceleration (m/s²)
    d_y : Along-track disturbance acceleration (m/s²)

Dynamics (Control-Affine Form):
    z_dot = f(z) + G_u @ u + G_d @ d

where:
    f(z) = [vx, vy, 2*n*vy + 3*n²*x, -2*n*vx]  (drift/open-loop dynamics)
    G_u = [[0, 0], [0, 0], [1, 0], [0, 1]]     (control input matrix)
    G_d = [[0, 0], [0, 0], [1, 0], [0, 1]]     (disturbance input matrix)

The parameter n is the mean motion (rad/s) of the chief's orbit:
    n = sqrt(mu / a³)
    
where mu is Earth's gravitational parameter and a is the orbital semi-major axis.

References:
    [1] Clohessy, W. H., & Wiltshire, R. S. (1960). Terminal guidance system
        for satellite rendezvous. Journal of the Aerospace Sciences.
    [2] Hill, G. W. (1878). Researches in the Lunar Theory. American Journal
        of Mathematics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

from orbital_hj.dynamics.bounds import ControlBounds, DisturbanceBounds


# =============================================================================
# State representation
# =============================================================================


class HCWPlanar4DState(NamedTuple):
    """
    Named tuple for HCW 4D planar state.

    Provides convenient access to state components by name.

    Attributes:
        x: Radial position (m).
        y: Along-track position (m).
        vx: Radial velocity (m/s).
        vy: Along-track velocity (m/s).
    """

    x: float
    y: float
    vx: float
    vy: float

    @classmethod
    def from_array(cls, z: NDArray[np.floating]) -> "HCWPlanar4DState":
        """
        Create state from numpy array.

        Args:
            z: State array of shape (4,).

        Returns:
            HCWPlanar4DState instance.
        """
        if z.shape != (4,):
            raise ValueError(f"State array must have shape (4,), got {z.shape}")
        return cls(x=float(z[0]), y=float(z[1]), vx=float(z[2]), vy=float(z[3]))

    def to_array(self) -> NDArray[np.floating]:
        """Convert to numpy array of shape (4,)."""
        return np.array([self.x, self.y, self.vx, self.vy])

    @property
    def position(self) -> NDArray[np.floating]:
        """Position vector [x, y]."""
        return np.array([self.x, self.y])

    @property
    def velocity(self) -> NDArray[np.floating]:
        """Velocity vector [vx, vy]."""
        return np.array([self.vx, self.vy])


# =============================================================================
# Functional interface (pure functions)
# =============================================================================


def drift(z: NDArray[np.floating], n: float) -> NDArray[np.floating]:
    """
    Compute the drift (open-loop) dynamics f(z).

    This is the state derivative with zero control and zero disturbance.

    The drift dynamics are:
        x_dot  = vx
        y_dot  = vy
        vx_dot = 2*n*vy + 3*n²*x
        vy_dot = -2*n*vx

    Args:
        z: State vector [x, y, vx, vy] of shape (4,) or (batch, 4).
        n: Mean motion of the chief orbit (rad/s). Must be positive.

    Returns:
        State derivative f(z) with same shape as input z.

    Raises:
        ValueError: If n is not positive.

    Example:
        >>> z = np.array([100.0, 200.0, 0.1, 0.2])
        >>> n = 0.001  # rad/s
        >>> z_dot = drift(z, n)
        >>> print(z_dot)
        [0.1  0.2  0.0004003  -0.0002]
    """
    if n <= 0:
        raise ValueError(f"Mean motion n must be positive, got {n}")

    z = np.asarray(z)
    if z.ndim == 1:
        # Single state
        x, y, vx, vy = z
        return np.array([
            vx,                          # x_dot = vx
            vy,                          # y_dot = vy
            2 * n * vy + 3 * n**2 * x,   # vx_dot = 2*n*vy + 3*n²*x
            -2 * n * vx,                 # vy_dot = -2*n*vx
        ])
    else:
        # Batch of states: shape (batch, 4)
        x = z[..., 0]
        y = z[..., 1]
        vx = z[..., 2]
        vy = z[..., 3]
        return np.stack([
            vx,
            vy,
            2 * n * vy + 3 * n**2 * x,
            -2 * n * vx,
        ], axis=-1)


def control_jacobian() -> NDArray[np.floating]:
    """
    Return the control input matrix G_u.

    The control enters the dynamics as: z_dot = f(z) + G_u @ u

    G_u maps the 2D control acceleration [u_x, u_y] into the 4D state
    derivative. Since control only affects velocities:

        G_u = [[0, 0],    # x_dot (position, no direct effect)
               [0, 0],    # y_dot (position, no direct effect)
               [1, 0],    # vx_dot = u_x
               [0, 1]]    # vy_dot = u_y

    Returns:
        Control Jacobian matrix of shape (4, 2).

    Example:
        >>> G_u = control_jacobian()
        >>> u = np.array([0.01, 0.02])  # control
        >>> z_dot_control = G_u @ u
        >>> print(z_dot_control)
        [0.   0.   0.01 0.02]
    """
    return np.array([
        [0.0, 0.0],  # x_dot: no direct control influence
        [0.0, 0.0],  # y_dot: no direct control influence
        [1.0, 0.0],  # vx_dot: u_x influence
        [0.0, 1.0],  # vy_dot: u_y influence
    ], dtype=np.float64)


def disturbance_jacobian() -> NDArray[np.floating]:
    """
    Return the disturbance input matrix G_d.

    The disturbance enters the dynamics as: z_dot = f(z) + G_u @ u + G_d @ d

    G_d has the same structure as G_u since disturbances also act as
    accelerations on the velocity states:

        G_d = [[0, 0],    # x_dot
               [0, 0],    # y_dot
               [1, 0],    # vx_dot = d_x
               [0, 1]]    # vy_dot = d_y

    Returns:
        Disturbance Jacobian matrix of shape (4, 2).

    Example:
        >>> G_d = disturbance_jacobian()
        >>> d = np.array([0.001, -0.001])  # disturbance
        >>> z_dot_disturbance = G_d @ d
        >>> print(z_dot_disturbance)
        [ 0.     0.     0.001 -0.001]
    """
    return np.array([
        [0.0, 0.0],  # x_dot: no direct disturbance influence
        [0.0, 0.0],  # y_dot: no direct disturbance influence
        [1.0, 0.0],  # vx_dot: d_x influence
        [0.0, 1.0],  # vy_dot: d_y influence
    ], dtype=np.float64)


def dynamics(
    z: NDArray[np.floating],
    u: NDArray[np.floating],
    d: NDArray[np.floating],
    n: float,
) -> NDArray[np.floating]:
    """
    Compute the full closed-loop dynamics.

    z_dot = f(z) + G_u @ u + G_d @ d

    where:
        x_dot  = vx
        y_dot  = vy
        vx_dot = 2*n*vy + 3*n²*x + u_x + d_x
        vy_dot = -2*n*vx + u_y + d_y

    Args:
        z: State vector [x, y, vx, vy] of shape (4,).
        u: Control input [u_x, u_y] of shape (2,).
        d: Disturbance input [d_x, d_y] of shape (2,).
        n: Mean motion of the chief orbit (rad/s).

    Returns:
        State derivative z_dot of shape (4,).

    Example:
        >>> z = np.array([100.0, 200.0, 0.1, 0.2])
        >>> u = np.array([0.01, 0.0])
        >>> d = np.array([0.001, 0.0])
        >>> n = 0.001
        >>> z_dot = dynamics(z, u, d, n)
    """
    z = np.asarray(z)
    u = np.asarray(u)
    d = np.asarray(d)

    if z.shape != (4,):
        raise ValueError(f"State z must have shape (4,), got {z.shape}")
    if u.shape != (2,):
        raise ValueError(f"Control u must have shape (2,), got {u.shape}")
    if d.shape != (2,):
        raise ValueError(f"Disturbance d must have shape (2,), got {d.shape}")

    # Compute drift
    f_z = drift(z, n)

    # Add control and disturbance effects
    G_u = control_jacobian()
    G_d = disturbance_jacobian()

    return f_z + G_u @ u + G_d @ d


def linearization_matrix(n: float) -> NDArray[np.floating]:
    """
    Return the linearized system matrix A for the HCW dynamics.

    The HCW dynamics are linear: z_dot = A @ z + B @ u + E @ d

    where A is the state transition matrix:

        A = [[0,    0,    1,    0   ],
             [0,    0,    0,    1   ],
             [3n²,  0,    0,    2n  ],
             [0,    0,   -2n,   0   ]]

    This matrix captures the orbital coupling terms.

    Args:
        n: Mean motion of the chief orbit (rad/s).

    Returns:
        State matrix A of shape (4, 4).

    Example:
        >>> n = 0.001
        >>> A = linearization_matrix(n)
        >>> # Eigenvalue analysis for stability
        >>> eigvals = np.linalg.eigvals(A)
    """
    n2 = n**2
    return np.array([
        [0.0,    0.0,    1.0,    0.0  ],
        [0.0,    0.0,    0.0,    1.0  ],
        [3*n2,   0.0,    0.0,    2*n  ],
        [0.0,    0.0,   -2*n,    0.0  ],
    ], dtype=np.float64)


# =============================================================================
# Main dynamics class
# =============================================================================


@dataclass
class HCWPlanar4D:
    """
    4D Planar HCW (Hill-Clohessy-Wiltshire) dynamics model.

    This class encapsulates the dynamics parameters and provides methods
    for computing state derivatives in the control-affine form.

    Attributes:
        n: Mean motion of the chief orbit (rad/s).
        control_bounds: Box bounds for admissible control inputs.
        disturbance_bounds: Box bounds for disturbance inputs.

    Example:
        >>> # Create dynamics for ISS-like orbit
        >>> n = 0.00113  # rad/s
        >>> dyn = HCWPlanar4D(
        ...     n=n,
        ...     u_max=0.01,
        ...     d_max=0.001,
        ... )
        >>> 
        >>> # Compute state derivative
        >>> z = np.array([100.0, 0.0, 0.0, 0.0])
        >>> u = np.array([0.0, 0.0])
        >>> d = np.array([0.0, 0.0])
        >>> z_dot = dyn.dynamics(z, u, d)
    """

    n: float
    control_bounds: ControlBounds
    disturbance_bounds: DisturbanceBounds

    def __init__(
        self,
        n: float,
        u_max: float = 0.0,
        d_max: float = 0.0,
    ) -> None:
        """
        Initialize HCW planar dynamics.

        Args:
            n: Mean motion of the chief orbit (rad/s). Must be positive.
            u_max: Maximum control acceleration magnitude (m/s²). Default: 0.
            d_max: Maximum disturbance acceleration magnitude (m/s²). Default: 0.

        Raises:
            ValueError: If n is not positive.
        """
        if n <= 0:
            raise ValueError(f"Mean motion n must be positive, got {n}")

        self.n = n
        self.control_bounds = ControlBounds(u_max)
        self.disturbance_bounds = DisturbanceBounds(d_max)

    # -------------------------------------------------------------------------
    # Properties
    # -------------------------------------------------------------------------

    @property
    def state_dim(self) -> int:
        """State dimension (4)."""
        return 4

    @property
    def control_dim(self) -> int:
        """Control dimension (2)."""
        return 2

    @property
    def disturbance_dim(self) -> int:
        """Disturbance dimension (2)."""
        return 2

    @property
    def u_max(self) -> float:
        """Maximum control acceleration."""
        return self.control_bounds.u_max

    @property
    def d_max(self) -> float:
        """Maximum disturbance acceleration."""
        return self.disturbance_bounds.d_max

    @property
    def orbital_period(self) -> float:
        """Orbital period T = 2π/n (seconds)."""
        return 2 * np.pi / self.n

    # -------------------------------------------------------------------------
    # Dynamics methods
    # -------------------------------------------------------------------------

    def drift(self, z: NDArray[np.floating]) -> NDArray[np.floating]:
        """
        Compute drift dynamics f(z).

        Args:
            z: State vector of shape (4,) or (batch, 4).

        Returns:
            Drift state derivative with same shape as z.
        """
        return drift(z, self.n)

    def control_jacobian(self) -> NDArray[np.floating]:
        """
        Get the control input matrix G_u.

        Returns:
            Matrix of shape (4, 2).
        """
        return control_jacobian()

    def disturbance_jacobian(self) -> NDArray[np.floating]:
        """
        Get the disturbance input matrix G_d.

        Returns:
            Matrix of shape (4, 2).
        """
        return disturbance_jacobian()

    def dynamics(
        self,
        z: NDArray[np.floating],
        u: NDArray[np.floating],
        d: NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """
        Compute full closed-loop dynamics.

        Args:
            z: State vector of shape (4,).
            u: Control input of shape (2,).
            d: Disturbance input of shape (2,).

        Returns:
            State derivative of shape (4,).
        """
        return dynamics(z, u, d, self.n)

    def linearization_matrix(self) -> NDArray[np.floating]:
        """
        Get the state matrix A for z_dot = A @ z + B @ u + E @ d.

        Returns:
            Matrix of shape (4, 4).
        """
        return linearization_matrix(self.n)

    # -------------------------------------------------------------------------
    # Validation methods
    # -------------------------------------------------------------------------

    def validate_state(self, z: NDArray[np.floating]) -> bool:
        """
        Check if state has correct dimension.

        Args:
            z: State vector.

        Returns:
            True if z has shape (4,).
        """
        return np.asarray(z).shape == (4,)

    def validate_control(self, u: NDArray[np.floating]) -> bool:
        """
        Check if control is within bounds.

        Args:
            u: Control vector of shape (2,).

        Returns:
            True if u is admissible.
        """
        return self.control_bounds.contains(np.asarray(u))

    def clip_control(self, u: NDArray[np.floating]) -> NDArray[np.floating]:
        """
        Clip control to admissible set.

        Args:
            u: Control vector of shape (2,).

        Returns:
            Clipped control within bounds.
        """
        return self.control_bounds.clip(np.asarray(u))

    # -------------------------------------------------------------------------
    # Analysis methods
    # -------------------------------------------------------------------------

    def eigenvalues(self) -> NDArray[np.complexfloating]:
        """
        Compute eigenvalues of the linearized system matrix.

        The HCW dynamics have characteristic eigenvalues:
            λ = 0 (double), ±jn (oscillatory pair)

        Returns:
            Array of 4 complex eigenvalues.
        """
        A = self.linearization_matrix()
        return np.linalg.eigvals(A)

    def is_marginally_stable(self, tol: float = 1e-10) -> bool:
        """
        Check if the system is marginally stable.

        The HCW dynamics are marginally stable (no eigenvalues in RHP,
        but not asymptotically stable due to zero eigenvalues).

        Args:
            tol: Tolerance for checking real parts.

        Returns:
            True if all eigenvalues have Re(λ) ≤ 0.
        """
        eigvals = self.eigenvalues()
        return bool(np.all(np.real(eigvals) <= tol))

    # -------------------------------------------------------------------------
    # String representation
    # -------------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"HCWPlanar4D(n={self.n:.6f}, "
            f"u_max={self.u_max}, d_max={self.d_max})"
        )

    def summary(self) -> str:
        """
        Return a detailed summary string.

        Returns:
            Multi-line summary of the dynamics model.
        """
        T = self.orbital_period
        eigvals = self.eigenvalues()
        return (
            f"HCW Planar 4D Dynamics\n"
            f"  Mean motion:      n = {self.n:.6f} rad/s\n"
            f"  Orbital period:   T = {T:.1f} s ({T/60:.1f} min)\n"
            f"  Control bound:    u_max = {self.u_max} m/s²\n"
            f"  Disturbance bound: d_max = {self.d_max} m/s²\n"
            f"  Eigenvalues:      {np.round(eigvals, 6)}\n"
            f"  Marginally stable: {self.is_marginally_stable()}"
        )


# =============================================================================
# Factory functions
# =============================================================================


def create_iss_dynamics(
    u_max: float = 0.01,
    d_max: float = 0.001,
) -> HCWPlanar4D:
    """
    Create HCW dynamics for ISS-like orbit.

    ISS parameters:
        Altitude: ~400 km
        Semi-major axis: a ≈ 6778 km
        Mean motion: n ≈ 0.00113 rad/s
        Orbital period: T ≈ 92.6 min

    Args:
        u_max: Maximum control acceleration (m/s²).
        d_max: Maximum disturbance acceleration (m/s²).

    Returns:
        HCWPlanar4D configured for ISS-like orbit.
    """
    n_iss = 0.00113  # rad/s
    return HCWPlanar4D(n=n_iss, u_max=u_max, d_max=d_max)


def create_geo_dynamics(
    u_max: float = 0.001,
    d_max: float = 0.0001,
) -> HCWPlanar4D:
    """
    Create HCW dynamics for GEO-like orbit.

    GEO parameters:
        Altitude: ~35,786 km
        Semi-major axis: a ≈ 42,164 km
        Mean motion: n ≈ 7.29e-5 rad/s
        Orbital period: T ≈ 24 hours

    Args:
        u_max: Maximum control acceleration (m/s²).
        d_max: Maximum disturbance acceleration (m/s²).

    Returns:
        HCWPlanar4D configured for GEO-like orbit.
    """
    n_geo = 7.29e-5  # rad/s
    return HCWPlanar4D(n=n_geo, u_max=u_max, d_max=d_max)


def mean_motion_from_altitude(altitude_km: float) -> float:
    """
    Compute mean motion from orbital altitude.

    Uses Earth parameters:
        mu = 3.986e14 m³/s² (gravitational parameter)
        R_E = 6371 km (Earth radius)

    Args:
        altitude_km: Orbital altitude above Earth surface (km).

    Returns:
        Mean motion n in rad/s.

    Example:
        >>> n = mean_motion_from_altitude(400)  # ISS altitude
        >>> print(f"n = {n:.6f} rad/s")
        n = 0.001131 rad/s
    """
    mu = 3.986e14  # m³/s²
    R_E = 6371e3   # m
    a = R_E + altitude_km * 1000  # semi-major axis in meters
    return np.sqrt(mu / a**3)
