"""
Clohessy-Wiltshire-Hill (CWH) dynamics for planar orbital relative motion.

The CWH equations describe the linearized relative motion of a deputy spacecraft
with respect to a chief spacecraft in a circular orbit. This module implements
the 4D planar (in-plane) version.

State: [x, y, vx, vy]
    x  : radial position (m), positive outward from Earth
    y  : along-track position (m), positive in velocity direction
    vx : radial velocity (m/s)
    vy : along-track velocity (m/s)

Control: [ux, uy]
    ux : radial thrust acceleration (m/s^2)
    uy : along-track thrust acceleration (m/s^2)

Disturbance: [dx, dy]
    dx : radial disturbance acceleration (m/s^2)
    dy : along-track disturbance acceleration (m/s^2)

The dynamics are:
    dx/dt  = vx
    dy/dt  = vy
    dvx/dt = 3*n^2*x + 2*n*vy + ux + dx
    dvy/dt = -2*n*vx + uy + dy

where n is the mean motion of the chief's orbit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
import hj_reachability as hj

if TYPE_CHECKING:
    from jax import Array


class CWHDynamics(hj.ControlAndDisturbanceAffineDynamics):
    """
    4D Planar CWH dynamics for HJ reachability analysis.

    This class implements the Clohessy-Wiltshire-Hill equations as a
    control-affine and disturbance-affine system compatible with
    the hj_reachability library.

    Attributes:
        n: Mean motion of the chief orbit (rad/s).
        u_max: Maximum control acceleration magnitude (m/s^2).
        d_max: Maximum disturbance acceleration magnitude (m/s^2).
    """

    def __init__(
        self,
        n: float,
        u_max: float,
        d_max: float,
        control_mode: str = "min",
        disturbance_mode: str = "max",
    ) -> None:
        """
        Initialize CWH dynamics.

        Args:
            n: Mean motion of the chief orbit (rad/s).
            u_max: Maximum control acceleration magnitude (m/s^2).
            d_max: Maximum disturbance acceleration magnitude (m/s^2).
            control_mode: 'min' for evader (minimizing value), 'max' for pursuer.
            disturbance_mode: 'max' for adversarial disturbance.
        """
        self.n = n
        self.u_max = u_max
        self.d_max = d_max

        super().__init__(
            control_mode=control_mode,
            disturbance_mode=disturbance_mode,
            control_space=hj.sets.Box(
                lo=jnp.array([-u_max, -u_max]),
                hi=jnp.array([u_max, u_max]),
            ),
            disturbance_space=hj.sets.Box(
                lo=jnp.array([-d_max, -d_max]),
                hi=jnp.array([d_max, d_max]),
            ),
        )

    def open_loop_dynamics(self, state: Array, time: float) -> Array:
        """
        Compute the drift dynamics (no control or disturbance).

        Args:
            state: State vector [x, y, vx, vy].
            time: Current time (unused, system is time-invariant).

        Returns:
            State derivative from drift dynamics.
        """
        x, y, vx, vy = state
        n = self.n

        return jnp.array([
            vx,                          # dx/dt = vx
            vy,                          # dy/dt = vy
            3 * n**2 * x + 2 * n * vy,   # dvx/dt (drift)
            -2 * n * vx,                 # dvy/dt (drift)
        ])

    def control_jacobian(self, state: Array, time: float) -> Array:
        """
        Compute the control influence matrix B_u.

        The control enters as: f(x) + B_u @ u + B_d @ d

        Args:
            state: State vector [x, y, vx, vy].
            time: Current time (unused).

        Returns:
            Control Jacobian matrix (4x2).
        """
        return jnp.array([
            [0.0, 0.0],  # x: no direct control influence
            [0.0, 0.0],  # y: no direct control influence
            [1.0, 0.0],  # vx: ux influence
            [0.0, 1.0],  # vy: uy influence
        ])

    def disturbance_jacobian(self, state: Array, time: float) -> Array:
        """
        Compute the disturbance influence matrix B_d.

        Args:
            state: State vector [x, y, vx, vy].
            time: Current time (unused).

        Returns:
            Disturbance Jacobian matrix (4x2).
        """
        return jnp.array([
            [0.0, 0.0],  # x: no direct disturbance influence
            [0.0, 0.0],  # y: no direct disturbance influence
            [1.0, 0.0],  # vx: dx influence
            [0.0, 1.0],  # vy: dy influence
        ])

    @property
    def state_dim(self) -> int:
        """State dimension (4 for planar CWH)."""
        return 4

    @property
    def control_dim(self) -> int:
        """Control dimension (2 for planar thrust)."""
        return 2

    @property
    def disturbance_dim(self) -> int:
        """Disturbance dimension (2 for planar disturbance)."""
        return 2


def create_dynamics_from_config(
    n: float,
    u_max: float,
    d_max: float,
    control_mode: str = "min",
    disturbance_mode: str = "max",
) -> CWHDynamics:
    """
    Factory function to create CWH dynamics from configuration parameters.

    Args:
        n: Mean motion (rad/s).
        u_max: Maximum control acceleration (m/s^2).
        d_max: Maximum disturbance acceleration (m/s^2).
        control_mode: Control player objective ('min' or 'max').
        disturbance_mode: Disturbance player objective ('min' or 'max').

    Returns:
        Configured CWHDynamics instance.
    """
    return CWHDynamics(
        n=n,
        u_max=u_max,
        d_max=d_max,
        control_mode=control_mode,
        disturbance_mode=disturbance_mode,
    )
