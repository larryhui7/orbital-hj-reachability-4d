"""Utility functions for orbital HJ reachability."""

from __future__ import annotations

import logging
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np


def set_seed(seed: int) -> None:
    """
    Set random seeds for reproducibility.

    Sets seeds for numpy, random, and JAX (if available).

    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)

    # Set JAX seed if JAX is imported
    try:
        import jax
        # JAX doesn't have a global seed, but we can create a key
        # This is mainly for documentation; actual JAX randomness
        # should use explicit PRNG keys
        _ = jax.random.PRNGKey(seed)
    except ImportError:
        pass


def setup_logging(
    level: int = logging.INFO,
    log_file: str | Path | None = None,
    name: str = "orbital_hj",
) -> logging.Logger:
    """
    Configure logging for the package.

    Args:
        level: Logging level (e.g., logging.INFO, logging.DEBUG).
        log_file: Optional file path for logging output.
        name: Logger name.

    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Clear existing handlers
    logger.handlers.clear()

    # Create formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler (optional)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def ensure_dir(path: str | Path) -> Path:
    """
    Ensure a directory exists, creating it if necessary.

    Args:
        path: Directory path.

    Returns:
        Path object for the directory.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def validate_config(config: Any) -> list[str]:
    """
    Validate configuration parameters.

    Args:
        config: Configuration object to validate.

    Returns:
        List of validation error messages (empty if valid).
    """
    errors = []

    # Check grid parameters
    if len(config.grid.N) != 4:
        errors.append(f"Grid N must have 4 elements, got {len(config.grid.N)}")

    if any(n <= 0 for n in config.grid.N):
        errors.append("Grid N values must be positive")

    # Check dynamics parameters
    if config.dynamics.n <= 0:
        errors.append("Mean motion n must be positive")

    if config.dynamics.u_max < 0:
        errors.append("u_max must be non-negative")

    if config.dynamics.d_max < 0:
        errors.append("d_max must be non-negative")

    # Check target parameters
    if config.target.R_KO <= 0:
        errors.append("R_KO must be positive")

    # Check time parameters
    if config.time.T <= 0:
        errors.append("Time horizon T must be positive")

    if config.time.dt <= 0:
        errors.append("Time step dt must be positive")

    if config.time.dt > config.time.T:
        errors.append("Time step dt must be smaller than horizon T")

    return errors


def format_time(seconds: float) -> str:
    """
    Format seconds into human-readable time string.

    Args:
        seconds: Time in seconds.

    Returns:
        Formatted time string.
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


def compute_grid_memory(shape: tuple[int, ...], dtype: str = "float64") -> str:
    """
    Estimate memory usage for a grid of given shape.

    Args:
        shape: Grid shape tuple.
        dtype: Data type string.

    Returns:
        Human-readable memory size string.
    """
    dtype_sizes = {
        "float32": 4,
        "float64": 8,
        "int32": 4,
        "int64": 8,
    }

    bytes_per_element = dtype_sizes.get(dtype, 8)
    total_bytes = np.prod(shape) * bytes_per_element

    if total_bytes < 1024:
        return f"{total_bytes} B"
    elif total_bytes < 1024**2:
        return f"{total_bytes / 1024:.1f} KB"
    elif total_bytes < 1024**3:
        return f"{total_bytes / 1024**2:.1f} MB"
    else:
        return f"{total_bytes / 1024**3:.1f} GB"
