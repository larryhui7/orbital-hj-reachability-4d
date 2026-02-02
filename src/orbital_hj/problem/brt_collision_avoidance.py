"""
BRT Collision Avoidance Problem Definition.

This module defines the complete backward reachable tube (BRT) problem for
spacecraft collision avoidance in the Hill frame. It computes the set of
initial states from which the system cannot avoid entering a keep-out zone,
despite best-effort control, when facing worst-case disturbances.

Safety Differential Game Formulation:
    - Controller (u): Minimizes the value function (tries to stay safe/positive)
    - Disturbance (d): Maximizes the value function (tries to cause collision/negative)
    
The Hamiltonian for the safety game is:
    H(z, ∇V) = min_u max_d { ∇V · f(z, u, d) }

For control-affine dynamics z_dot = f(z) + G_u·u + G_d·d:
    H = ∇V · f(z) + min_u{∇V · G_u·u} + max_d{∇V · G_d·d}

The optimal control/disturbance at each point:
    u* = -u_max · sign(G_u^T · ∇V)   (minimize along gradient)
    d* = +d_max · sign(G_d^T · ∇V)   (maximize along gradient)

The BRT is the sub-zero level set of the value function:
    BRT(T) = {z : V(z, -T) ≤ 0}

States inside the BRT cannot avoid collision within time horizon T.

Example:
    >>> from orbital_hj.problem import BRTConfig, build_problem
    >>> 
    >>> config = BRTConfig(
    ...     orbit=OrbitParams(n=0.00113),
    ...     keepout_radius=50.0,
    ...     control=ControlParams(u_max=0.01, d_max=0.001),
    ...     time=TimeParams(T_final=3600.0, dt=5.0),
    ...     grid=GridParams(
    ...         x_bounds=(-500, 500), y_bounds=(-500, 500),
    ...         vx_bounds=(-2, 2), vy_bounds=(-2, 2),
    ...         N=(45, 45, 25, 25),
    ...     ),
    ... )
    >>> problem = build_problem(config)
    >>> solution = problem.solve()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


# =============================================================================
# Parameter dataclasses
# =============================================================================


@dataclass(frozen=True)
class OrbitParams:
    """
    Orbital parameters for the chief spacecraft.

    The mean motion n can be specified directly or computed from mu and a.

    Attributes:
        n: Mean motion (rad/s). If None, computed from mu and a.
        mu: Gravitational parameter (m³/s²). Default: Earth.
        a: Semi-major axis (m). Only used if n is None.
    """

    n: float | None = None
    mu: float = 3.986004418e14  # Earth's gravitational parameter (m³/s²)
    a: float | None = None

    def __post_init__(self) -> None:
        """Validate and compute n if needed."""
        if self.n is None and self.a is None:
            raise ValueError("Either n or a must be specified")

    @property
    def mean_motion(self) -> float:
        """Get mean motion n (rad/s)."""
        if self.n is not None:
            return self.n
        if self.a is not None:
            return np.sqrt(self.mu / self.a**3)
        raise ValueError("Cannot compute mean motion")

    @property
    def orbital_period(self) -> float:
        """Orbital period T = 2π/n (seconds)."""
        return 2 * np.pi / self.mean_motion

    @classmethod
    def from_altitude_km(cls, altitude_km: float) -> "OrbitParams":
        """
        Create OrbitParams from orbital altitude.

        Args:
            altitude_km: Altitude above Earth surface (km).

        Returns:
            OrbitParams with computed semi-major axis.
        """
        R_earth = 6371.0e3  # Earth radius (m)
        a = R_earth + altitude_km * 1000
        return cls(a=a)

    @classmethod
    def iss(cls) -> "OrbitParams":
        """Create OrbitParams for ISS-like orbit (~400 km altitude)."""
        return cls(n=0.00113)

    @classmethod
    def geo(cls) -> "OrbitParams":
        """Create OrbitParams for GEO orbit (~35,786 km altitude)."""
        return cls(n=7.2921e-5)


@dataclass(frozen=True)
class ControlParams:
    """
    Control and disturbance bounds.

    Attributes:
        u_max: Maximum control acceleration magnitude (m/s²).
        d_max: Maximum disturbance acceleration magnitude (m/s²).
    """

    u_max: float
    d_max: float = 0.0

    def __post_init__(self) -> None:
        """Validate bounds."""
        if self.u_max < 0:
            raise ValueError(f"u_max must be non-negative, got {self.u_max}")
        if self.d_max < 0:
            raise ValueError(f"d_max must be non-negative, got {self.d_max}")


@dataclass(frozen=True)
class GridParams:
    """
    Computational grid parameters.

    Attributes:
        x_bounds: (min, max) bounds for radial position x (m).
        y_bounds: (min, max) bounds for along-track position y (m).
        vx_bounds: (min, max) bounds for radial velocity vx (m/s).
        vy_bounds: (min, max) bounds for along-track velocity vy (m/s).
        N: Number of grid points per dimension (Nx, Ny, Nvx, Nvy).
    """

    x_bounds: tuple[float, float]
    y_bounds: tuple[float, float]
    vx_bounds: tuple[float, float]
    vy_bounds: tuple[float, float]
    N: tuple[int, int, int, int]

    def __post_init__(self) -> None:
        """Validate grid parameters."""
        for name, bounds in [
            ("x_bounds", self.x_bounds),
            ("y_bounds", self.y_bounds),
            ("vx_bounds", self.vx_bounds),
            ("vy_bounds", self.vy_bounds),
        ]:
            if bounds[0] >= bounds[1]:
                raise ValueError(f"{name} lower bound must be < upper bound")

        if len(self.N) != 4:
            raise ValueError(f"N must have 4 elements, got {len(self.N)}")
        if any(n <= 0 for n in self.N):
            raise ValueError("All N values must be positive")

    @property
    def bounds(self) -> list[tuple[float, float]]:
        """Return bounds as list of tuples."""
        return [self.x_bounds, self.y_bounds, self.vx_bounds, self.vy_bounds]

    @property
    def shape(self) -> tuple[int, int, int, int]:
        """Grid shape."""
        return self.N

    @property
    def total_points(self) -> int:
        """Total number of grid points."""
        return int(np.prod(self.N))

    def get_axes(self) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        """Generate 1D coordinate arrays for each dimension."""
        x = np.linspace(self.x_bounds[0], self.x_bounds[1], self.N[0])
        y = np.linspace(self.y_bounds[0], self.y_bounds[1], self.N[1])
        vx = np.linspace(self.vx_bounds[0], self.vx_bounds[1], self.N[2])
        vy = np.linspace(self.vy_bounds[0], self.vy_bounds[1], self.N[3])
        return x, y, vx, vy

    @classmethod
    def default(cls) -> "GridParams":
        """Create default grid parameters suitable for proximity ops."""
        return cls(
            x_bounds=(-500.0, 500.0),
            y_bounds=(-500.0, 500.0),
            vx_bounds=(-2.0, 2.0),
            vy_bounds=(-2.0, 2.0),
            N=(45, 45, 25, 25),
        )


@dataclass(frozen=True)
class TimeParams:
    """
    Time parameters for BRT computation.

    The BRT is computed by integrating backward in time from the target set.
    Time goes from 0 (at target) to -T_final.

    Attributes:
        T_final: Total time horizon (seconds). Positive value.
        dt: Time step for integration (seconds).
        checkpoint_times: Times at which to save value function snapshots.
            These are specified as negative values (time before target).
            E.g., [0, -300, -600] saves at t=0, t=-300s, t=-600s.
            If None, saves at regular intervals.
    """

    T_final: float
    dt: float
    checkpoint_times: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        """Validate time parameters."""
        if self.T_final <= 0:
            raise ValueError(f"T_final must be positive, got {self.T_final}")
        if self.dt <= 0:
            raise ValueError(f"dt must be positive, got {self.dt}")
        if self.dt > self.T_final:
            raise ValueError("dt must be <= T_final")

    @property
    def n_steps(self) -> int:
        """Number of time steps."""
        return int(self.T_final / self.dt)

    def get_time_array(self) -> NDArray:
        """Generate time array from 0 to -T_final."""
        return np.linspace(0, -self.T_final, self.n_steps + 1)

    def get_checkpoint_times(self) -> list[float]:
        """Get checkpoint times as positive values (time before target)."""
        if self.checkpoint_times is not None:
            # Convert to positive if given as negative
            return [abs(t) for t in self.checkpoint_times]
        else:
            # Default: save at 0, T/4, T/2, 3T/4, T
            return [0.0, self.T_final / 4, self.T_final / 2,
                    3 * self.T_final / 4, self.T_final]

    @classmethod
    def from_minutes(
        cls,
        T_minutes: float,
        dt_seconds: float = 5.0,
        checkpoint_minutes: list[float] | None = None,
    ) -> "TimeParams":
        """
        Create TimeParams from minutes.

        Args:
            T_minutes: Time horizon in minutes.
            dt_seconds: Time step in seconds.
            checkpoint_minutes: Checkpoint times in minutes (negative).

        Returns:
            TimeParams with values in seconds.
        """
        T_seconds = T_minutes * 60.0
        checkpoints = None
        if checkpoint_minutes is not None:
            checkpoints = tuple(t * 60.0 for t in checkpoint_minutes)
        return cls(T_final=T_seconds, dt=dt_seconds, checkpoint_times=checkpoints)


# =============================================================================
# Main configuration dataclass
# =============================================================================


@dataclass
class BRTConfig:
    """
    Complete configuration for BRT collision avoidance problem.

    This dataclass encapsulates all parameters needed to define and solve
    the backward reachable tube problem for spacecraft collision avoidance.

    Attributes:
        orbit: Orbital parameters (mean motion).
        keepout_radius: Keep-out zone radius R_KO (m).
        keepout_center: Keep-out zone center (x, y) in meters. Default: origin.
        control: Control and disturbance bounds.
        time: Time horizon and integration parameters.
        grid: Computational grid parameters.
        backend: Backend solver to use. Currently only "jax_hj" supported.
        solver_accuracy: Accuracy level for HJ solver.
        seed: Random seed for reproducibility.
        problem_name: Optional name for the problem.

    Example:
        >>> config = BRTConfig(
        ...     orbit=OrbitParams.iss(),
        ...     keepout_radius=50.0,
        ...     control=ControlParams(u_max=0.01, d_max=0.001),
        ...     time=TimeParams(T_final=3600.0, dt=5.0),
        ...     grid=GridParams.default(),
        ... )
    """

    # Physical parameters
    orbit: OrbitParams
    keepout_radius: float
    keepout_center: tuple[float, float] = (0.0, 0.0)
    control: ControlParams = field(default_factory=lambda: ControlParams(u_max=0.01))

    # Computational parameters
    time: TimeParams = field(default_factory=lambda: TimeParams(T_final=3600.0, dt=5.0))
    grid: GridParams = field(default_factory=GridParams.default)

    # Solver parameters
    backend: Literal["jax_hj"] = "jax_hj"
    solver_accuracy: Literal["low", "medium", "high", "very_high"] = "medium"
    seed: int = 42

    # Metadata
    problem_name: str = "brt_collision_avoidance"

    def __post_init__(self) -> None:
        """Validate configuration."""
        if self.keepout_radius <= 0:
            raise ValueError(f"keepout_radius must be positive, got {self.keepout_radius}")

        # Check that grid is large enough for keep-out zone
        x_min, x_max = self.grid.x_bounds
        y_min, y_max = self.grid.y_bounds
        cx, cy = self.keepout_center

        if not (x_min < cx - self.keepout_radius and x_max > cx + self.keepout_radius):
            import warnings
            warnings.warn(
                f"Grid x-bounds [{x_min}, {x_max}] may not fully contain "
                f"keep-out zone at x={cx} with R={self.keepout_radius}"
            )
        if not (y_min < cy - self.keepout_radius and y_max > cy + self.keepout_radius):
            import warnings
            warnings.warn(
                f"Grid y-bounds [{y_min}, {y_max}] may not fully contain "
                f"keep-out zone at y={cy} with R={self.keepout_radius}"
            )

    @property
    def n(self) -> float:
        """Mean motion (rad/s)."""
        return self.orbit.mean_motion

    @property
    def u_max(self) -> float:
        """Maximum control acceleration (m/s²)."""
        return self.control.u_max

    @property
    def d_max(self) -> float:
        """Maximum disturbance acceleration (m/s²)."""
        return self.control.d_max

    @property
    def T_final(self) -> float:
        """Time horizon (seconds)."""
        return self.time.T_final

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "problem_name": self.problem_name,
            "orbit": {
                "n": self.n,
                "orbital_period": self.orbit.orbital_period,
            },
            "keepout": {
                "radius": self.keepout_radius,
                "center": self.keepout_center,
            },
            "control": {
                "u_max": self.u_max,
                "d_max": self.d_max,
            },
            "time": {
                "T_final": self.T_final,
                "dt": self.time.dt,
                "n_steps": self.time.n_steps,
                "checkpoint_times": self.time.get_checkpoint_times(),
            },
            "grid": {
                "bounds": self.grid.bounds,
                "shape": self.grid.shape,
                "total_points": self.grid.total_points,
            },
            "solver": {
                "backend": self.backend,
                "accuracy": self.solver_accuracy,
                "seed": self.seed,
            },
        }

    def summary(self) -> str:
        """Generate a human-readable summary."""
        lines = [
            "=" * 60,
            "BRT Collision Avoidance Problem",
            "=" * 60,
            "",
            "Orbital Parameters:",
            f"  Mean motion:      n = {self.n:.6f} rad/s",
            f"  Orbital period:   T = {self.orbit.orbital_period:.1f} s "
            f"({self.orbit.orbital_period / 60:.1f} min)",
            "",
            "Keep-Out Zone:",
            f"  Radius:           R_KO = {self.keepout_radius} m",
            f"  Center:           {self.keepout_center}",
            "",
            "Control/Disturbance:",
            f"  Control bound:    u_max = {self.u_max} m/s²",
            f"  Disturbance bound: d_max = {self.d_max} m/s²",
            "",
            "Time Horizon:",
            f"  Final time:       T = {self.T_final} s ({self.T_final / 60:.1f} min)",
            f"  Time step:        dt = {self.time.dt} s",
            f"  Number of steps:  {self.time.n_steps}",
            "",
            "Grid:",
            f"  x bounds:         [{self.grid.x_bounds[0]}, {self.grid.x_bounds[1]}] m",
            f"  y bounds:         [{self.grid.y_bounds[0]}, {self.grid.y_bounds[1]}] m",
            f"  vx bounds:        [{self.grid.vx_bounds[0]}, {self.grid.vx_bounds[1]}] m/s",
            f"  vy bounds:        [{self.grid.vy_bounds[0]}, {self.grid.vy_bounds[1]}] m/s",
            f"  Resolution:       {self.grid.N}",
            f"  Total points:     {self.grid.total_points:,}",
            "",
            "Solver:",
            f"  Backend:          {self.backend}",
            f"  Accuracy:         {self.solver_accuracy}",
            f"  Seed:             {self.seed}",
            "=" * 60,
        ]
        return "\n".join(lines)


# =============================================================================
# Problem bundle dataclass
# =============================================================================


@dataclass
class BRTProblem:
    """
    Complete problem specification ready for solver.

    This class bundles all components needed by the backend solver:
    dynamics, target set, grid, time settings, and Hamiltonian rules.

    Attributes:
        config: The original BRTConfig.
        dynamics: Dynamics object (backend-specific).
        target_function: Callable that generates initial value function.
        grid: Grid object (backend-specific).
        times: Time array for integration.
        checkpoint_times: Times to save snapshots.
        hamiltonian_rules: Dict specifying optimization directions.
    """

    config: BRTConfig
    dynamics: Any
    target_function: Callable
    grid: Any
    times: NDArray
    checkpoint_times: list[float]
    hamiltonian_rules: dict[str, str]

    def solve(self) -> Any:
        """
        Solve the BRT problem using the configured backend.

        Returns:
            BRTSolution from the backend.
        """
        if self.config.backend == "jax_hj":
            return self._solve_jax_hj()
        else:
            raise ValueError(f"Unknown backend: {self.config.backend}")

    def _solve_jax_hj(self) -> Any:
        """Solve using the JAX hj_reachability backend."""
        from orbital_hj.backend import (
            BRTConfig as BackendConfig,
            GridConfig,
            DynamicsConfig,
            SolverConfig,
            compute_brt_value_function,
        )
        from orbital_hj.dynamics_hj import CWHDynamics

        # Build backend config
        grid_config = GridConfig(
            bounds=self.config.grid.bounds,
            shape=self.config.grid.shape,
        )

        dynamics_config = DynamicsConfig(
            dynamics_class=CWHDynamics,
            params={
                "n": self.config.n,
                "u_max": self.config.u_max,
                "d_max": self.config.d_max,
            },
            control_mode=self.hamiltonian_rules["control"],
            disturbance_mode=self.hamiltonian_rules["disturbance"],
        )

        solver_config = SolverConfig(
            time_horizon=self.config.T_final,
            time_step=self.config.time.dt,
            accuracy=self.config.solver_accuracy,
            save_times=self.checkpoint_times,
            seed=self.config.seed,
        )

        backend_config = BackendConfig(
            grid=grid_config,
            dynamics=dynamics_config,
            solver=solver_config,
            target_function=self.target_function,
            problem_name=self.config.problem_name,
        )

        return compute_brt_value_function(backend_config)

    def get_initial_value_function(self) -> NDArray:
        """
        Compute the initial value function V0 on the grid.

        Returns:
            4D array of signed distances.
        """
        axes = self.config.grid.get_axes()
        from orbital_hj.sets import generate_V0_on_grid
        return generate_V0_on_grid(
            axes,
            R_KO=self.config.keepout_radius,
            center=self.config.keepout_center,
        )


# =============================================================================
# Build function
# =============================================================================


def build_problem(config: BRTConfig) -> BRTProblem:
    """
    Build a complete BRT problem from configuration.

    This function takes a BRTConfig and constructs all components needed
    by the solver backend: dynamics, target set, grid, and Hamiltonian rules.

    Safety Differential Game Setup:
        - Controller minimizes value (tries to keep V > 0, stay safe)
        - Disturbance maximizes value (tries to make V < 0, cause collision)

    This corresponds to:
        H(z, ∇V) = min_u max_d { ∇V · (f(z) + G_u·u + G_d·d) }

    Args:
        config: Complete problem configuration.

    Returns:
        BRTProblem ready for solving.

    Example:
        >>> config = BRTConfig(
        ...     orbit=OrbitParams.iss(),
        ...     keepout_radius=50.0,
        ...     control=ControlParams(u_max=0.01, d_max=0.001),
        ...     time=TimeParams(T_final=3600.0, dt=5.0),
        ...     grid=GridParams.default(),
        ... )
        >>> problem = build_problem(config)
        >>> solution = problem.solve()
    """
    # Import here to avoid circular imports and allow lazy JAX loading
    from orbital_hj.sets import KeepOutSet

    # Create target set
    keepout = KeepOutSet(
        R_KO=config.keepout_radius,
        center=config.keepout_center,
    )

    # Target function for the backend (returns JAX array on grid)
    def target_function(grid: Any) -> Any:
        return keepout.on_grid_jax(grid)

    # Build dynamics (backend-specific, created during solve)
    dynamics = None  # Created by backend

    # Build grid (backend-specific, created during solve)
    grid = None  # Created by backend

    # Time array
    times = config.time.get_time_array()

    # Checkpoint times (positive values = time before target)
    checkpoint_times = config.time.get_checkpoint_times()

    # Hamiltonian optimization rules for safety game
    # Controller: minimize value function (stay safe, V > 0)
    # Disturbance: maximize value function (cause collision, V < 0)
    hamiltonian_rules = {
        "control": "min",      # Controller minimizes
        "disturbance": "max",  # Disturbance maximizes
    }

    return BRTProblem(
        config=config,
        dynamics=dynamics,
        target_function=target_function,
        grid=grid,
        times=times,
        checkpoint_times=checkpoint_times,
        hamiltonian_rules=hamiltonian_rules,
    )


def build_problem_from_yaml(yaml_path: str | Path) -> BRTProblem:
    """
    Build BRT problem from a YAML configuration file.

    Args:
        yaml_path: Path to YAML configuration file.

    Returns:
        BRTProblem ready for solving.

    Example YAML format:
        ```yaml
        orbit:
          n: 0.00113  # rad/s
        
        keepout:
          radius: 50.0  # m
          center: [0.0, 0.0]
        
        control:
          u_max: 0.01  # m/s²
          d_max: 0.001  # m/s²
        
        time:
          T_final: 3600.0  # s
          dt: 5.0  # s
          checkpoints: [0, -300, -600, -900]  # s
        
        grid:
          x_bounds: [-500, 500]
          y_bounds: [-500, 500]
          vx_bounds: [-2, 2]
          vy_bounds: [-2, 2]
          N: [45, 45, 25, 25]
        
        solver:
          backend: jax_hj
          accuracy: medium
          seed: 42
        ```
    """
    import yaml

    yaml_path = Path(yaml_path)
    with open(yaml_path) as f:
        data = yaml.safe_load(f)

    # Parse orbit parameters
    orbit_data = data.get("orbit", {})
    if "n" in orbit_data:
        orbit = OrbitParams(n=orbit_data["n"])
    elif "altitude_km" in orbit_data:
        orbit = OrbitParams.from_altitude_km(orbit_data["altitude_km"])
    elif "a" in orbit_data:
        orbit = OrbitParams(a=orbit_data["a"])
    else:
        orbit = OrbitParams.iss()

    # Parse keep-out
    keepout_data = data.get("keepout", {})
    keepout_radius = keepout_data.get("radius", 50.0)
    keepout_center = tuple(keepout_data.get("center", [0.0, 0.0]))

    # Parse control
    control_data = data.get("control", {})
    control = ControlParams(
        u_max=control_data.get("u_max", 0.01),
        d_max=control_data.get("d_max", 0.0),
    )

    # Parse time
    time_data = data.get("time", {})
    checkpoints = time_data.get("checkpoints", None)
    if checkpoints is not None:
        checkpoints = tuple(checkpoints)
    time = TimeParams(
        T_final=time_data.get("T_final", 3600.0),
        dt=time_data.get("dt", 5.0),
        checkpoint_times=checkpoints,
    )

    # Parse grid
    grid_data = data.get("grid", {})
    grid = GridParams(
        x_bounds=tuple(grid_data.get("x_bounds", [-500, 500])),
        y_bounds=tuple(grid_data.get("y_bounds", [-500, 500])),
        vx_bounds=tuple(grid_data.get("vx_bounds", [-2, 2])),
        vy_bounds=tuple(grid_data.get("vy_bounds", [-2, 2])),
        N=tuple(grid_data.get("N", [45, 45, 25, 25])),
    )

    # Parse solver
    solver_data = data.get("solver", {})
    backend = solver_data.get("backend", "jax_hj")
    accuracy = solver_data.get("accuracy", "medium")
    seed = solver_data.get("seed", 42)

    # Problem name from filename or explicit
    problem_name = data.get("name", yaml_path.stem)

    config = BRTConfig(
        orbit=orbit,
        keepout_radius=keepout_radius,
        keepout_center=keepout_center,
        control=control,
        time=time,
        grid=grid,
        backend=backend,
        solver_accuracy=accuracy,
        seed=seed,
        problem_name=problem_name,
    )

    return build_problem(config)


# =============================================================================
# Convenience factory functions
# =============================================================================


def create_iss_collision_avoidance(
    keepout_radius: float = 50.0,
    u_max: float = 0.01,
    d_max: float = 0.001,
    T_minutes: float = 60.0,
    grid_resolution: tuple[int, int, int, int] = (45, 45, 25, 25),
) -> BRTProblem:
    """
    Create a standard ISS collision avoidance problem.

    Args:
        keepout_radius: Keep-out zone radius (m).
        u_max: Maximum control acceleration (m/s²).
        d_max: Maximum disturbance acceleration (m/s²).
        T_minutes: Time horizon (minutes).
        grid_resolution: Grid points per dimension.

    Returns:
        BRTProblem ready for solving.
    """
    config = BRTConfig(
        orbit=OrbitParams.iss(),
        keepout_radius=keepout_radius,
        control=ControlParams(u_max=u_max, d_max=d_max),
        time=TimeParams.from_minutes(T_minutes),
        grid=GridParams(
            x_bounds=(-10 * keepout_radius, 10 * keepout_radius),
            y_bounds=(-10 * keepout_radius, 10 * keepout_radius),
            vx_bounds=(-2.0, 2.0),
            vy_bounds=(-2.0, 2.0),
            N=grid_resolution,
        ),
    )
    return build_problem(config)
