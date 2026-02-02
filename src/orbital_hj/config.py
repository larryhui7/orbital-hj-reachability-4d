"""Configuration loading and validation for orbital HJ reachability."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class GridConfig:
    """Grid configuration for the HJ computation."""

    bounds: dict[str, tuple[float, float]]
    N: list[int]

    @property
    def state_bounds(self) -> list[tuple[float, float]]:
        """Return bounds as list of tuples in order [x, y, vx, vy]."""
        return [
            tuple(self.bounds["x"]),
            tuple(self.bounds["y"]),
            tuple(self.bounds["vx"]),
            tuple(self.bounds["vy"]),
        ]


@dataclass
class DynamicsConfig:
    """Dynamics parameters for CWH model."""

    n: float  # Mean motion (rad/s)
    u_max: float  # Maximum control acceleration (m/s^2)
    d_max: float  # Maximum disturbance acceleration (m/s^2)


@dataclass
class TargetConfig:
    """Target/constraint set configuration."""

    R_KO: float  # Keep-out radius (m)
    type: str  # 'keep_out' or 'goal'


@dataclass
class TimeConfig:
    """Time parameters for BRT computation."""

    T: float  # Time horizon (s)
    dt: float  # Time step (s)
    save_times: list[float]  # Times to save snapshots


@dataclass
class SolverConfig:
    """Solver settings."""

    accuracy: str
    use_gpu: bool


@dataclass
class OutputConfig:
    """Output settings."""

    results_dir: str
    save_snapshots: bool
    figure_format: str
    figure_dpi: int


@dataclass
class PlottingConfig:
    """Plotting configuration."""

    velocity_slices: dict[str, list[float]]
    contour_levels: int
    colormap: str
    show_zero_level: bool


@dataclass
class Config:
    """Complete configuration for orbital HJ reachability analysis."""

    seed: int
    grid: GridConfig
    dynamics: DynamicsConfig
    target: TargetConfig
    time: TimeConfig
    solver: SolverConfig
    output: OutputConfig
    plotting: PlottingConfig

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        """Create Config from dictionary (e.g., loaded from YAML)."""
        return cls(
            seed=data.get("seed", 42),
            grid=GridConfig(
                bounds={k: tuple(v) for k, v in data["grid"]["bounds"].items()},
                N=data["grid"]["N"],
            ),
            dynamics=DynamicsConfig(
                n=data["dynamics"]["n"],
                u_max=data["dynamics"]["u_max"],
                d_max=data["dynamics"]["d_max"],
            ),
            target=TargetConfig(
                R_KO=data["target"]["R_KO"],
                type=data["target"]["type"],
            ),
            time=TimeConfig(
                T=data["time"]["T"],
                dt=data["time"]["dt"],
                save_times=data["time"]["save_times"],
            ),
            solver=SolverConfig(
                accuracy=data["solver"]["accuracy"],
                use_gpu=data["solver"]["use_gpu"],
            ),
            output=OutputConfig(
                results_dir=data["output"]["results_dir"],
                save_snapshots=data["output"]["save_snapshots"],
                figure_format=data["output"]["figure_format"],
                figure_dpi=data["output"]["figure_dpi"],
            ),
            plotting=PlottingConfig(
                velocity_slices=data["plotting"]["velocity_slices"],
                contour_levels=data["plotting"]["contour_levels"],
                colormap=data["plotting"]["colormap"],
                show_zero_level=data["plotting"]["show_zero_level"],
            ),
        )


def load_config(config_path: str | Path) -> Config:
    """
    Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Config object with all parameters.

    Raises:
        FileNotFoundError: If config file doesn't exist.
        yaml.YAMLError: If config file is invalid YAML.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path) as f:
        data = yaml.safe_load(f)

    return Config.from_dict(data)


def get_default_config_path() -> Path:
    """Get path to the default configuration file."""
    return Path(__file__).parent.parent.parent / "configs" / "default.yaml"
