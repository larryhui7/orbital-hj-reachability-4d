#!/usr/bin/env python3
"""
Validate computed BRT value function with sanity checks.

This script performs several validation checks on a computed BRT:

1. **Initial Condition (t=0)**: V should equal V0 (signed distance to target)
2. **Monotonicity**: For backward reachable tubes, V(t,z) should be non-increasing
   as time decreases (i.e., the unsafe set can only grow backward in time)
3. **Target Invariance**: Points inside the keep-out zone should remain unsafe
   (V <= 0) for all times
4. **Visual Quick-Check**: Generate a diagnostic plot

Exit Codes:
    0 - All checks passed
    1 - One or more checks failed
    2 - Error loading data

Usage:
    python scripts/validate_value_function.py --exp_dir results/value/brt_orbital_4d_...
    python scripts/validate_value_function.py --exp_dir results/value/... --n_samples 1000 --tol 1e-4

Monotonicity Property for Safety Games
--------------------------------------
For a backward reachable tube (BRT) in a safety differential game where:
- The controller MINIMIZES the Hamiltonian (tries to stay safe)
- The disturbance MAXIMIZES the Hamiltonian (tries to cause collision)

The value function satisfies: V(t, z) <= V(s, z) for t < s <= 0

This means:
- As we go backward in time (t decreasing from 0 to -T), V can only decrease
- The unsafe region {z : V(t,z) <= 0} can only GROW backward in time
- This is because we're computing the set of states from which collision
  is UNAVOIDABLE - this set grows as we allow more time for things to go wrong

In terms of checkpoints saved with positive time labels (0, 600, 1200, ...):
- V_t0000 (t=0) is the initial condition (target set)
- V_t0600 (t=-10min) should have V <= V at t=0
- V_t3600 (t=-60min) should have V <= V at t=-10min

So: V_t3600 <= V_t0600 <= V_t0000 pointwise.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
import yaml

import matplotlib.pyplot as plt

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


# =============================================================================
# Logging
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# =============================================================================
# Check results
# =============================================================================


@dataclass
class CheckResult:
    """Result of a validation check."""
    
    name: str
    passed: bool
    message: str
    details: dict[str, Any] | None = None
    
    def __str__(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return f"[{status}] {self.name}: {self.message}"


# =============================================================================
# Data loading
# =============================================================================


def load_experiment(exp_dir: Path) -> dict[str, Any]:
    """Load experiment data."""
    logger.info(f"Loading experiment from: {exp_dir}")
    
    # Load config
    config_path = exp_dir / "config_effective.yaml"
    if not config_path.exists():
        config_path = exp_dir / "config.yaml"
    
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Build grid axes
    grid_cfg = config["grid"]
    x_axis = np.linspace(grid_cfg["x_bounds"][0], grid_cfg["x_bounds"][1], grid_cfg["N"][0])
    y_axis = np.linspace(grid_cfg["y_bounds"][0], grid_cfg["y_bounds"][1], grid_cfg["N"][1])
    vx_axis = np.linspace(grid_cfg["vx_bounds"][0], grid_cfg["vx_bounds"][1], grid_cfg["N"][2])
    vy_axis = np.linspace(grid_cfg["vy_bounds"][0], grid_cfg["vy_bounds"][1], grid_cfg["N"][3])
    
    grid_axes = (x_axis, y_axis, vx_axis, vy_axis)
    
    # Load all checkpoints
    checkpoint_dir = exp_dir / "checkpoints"
    checkpoints = {}
    
    for f in sorted(checkpoint_dir.glob("V_t*.npz")):
        t_str = f.stem.replace("V_t", "")
        try:
            t = int(t_str)
            data = np.load(f)
            checkpoints[t] = data["values"]
            logger.info(f"  Loaded checkpoint t={t}s, shape={checkpoints[t].shape}")
        except (ValueError, KeyError) as e:
            logger.warning(f"  Could not load {f}: {e}")
    
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
    
    return {
        "config": config,
        "grid_axes": grid_axes,
        "checkpoints": checkpoints,
        "exp_dir": exp_dir,
    }


def compute_V0(grid_axes: tuple, R_KO: float, center: tuple[float, float] = (0.0, 0.0)) -> NDArray:
    """
    Compute initial value function V0 (signed distance to keep-out zone).
    
    V0(z) = sqrt((x - cx)^2 + (y - cy)^2) - R_KO
    
    - V0 < 0 inside the keep-out zone (unsafe)
    - V0 = 0 on the boundary
    - V0 > 0 outside (safe)
    """
    x_axis, y_axis, vx_axis, vy_axis = grid_axes
    
    # Create 4D meshgrid
    X, Y, VX, VY = np.meshgrid(x_axis, y_axis, vx_axis, vy_axis, indexing="ij")
    
    # Signed distance (position-dependent only)
    cx, cy = center
    V0 = np.sqrt((X - cx)**2 + (Y - cy)**2) - R_KO
    
    return V0


# =============================================================================
# Check 1: Initial condition
# =============================================================================


def check_initial_condition(
    exp: dict[str, Any],
    tol: float = 1e-4,
) -> CheckResult:
    """
    Check that V at t=0 equals the initial condition V0.
    
    For a BRT computation, the initial condition is the signed distance
    to the target/unsafe set.
    """
    logger.info("Check 1: Initial condition (V at t=0 = V0)")
    
    checkpoints = exp["checkpoints"]
    grid_axes = exp["grid_axes"]
    config = exp["config"]
    
    R_KO = config["keepout"]["radius"]
    center = tuple(config["keepout"].get("center", [0.0, 0.0]))
    
    # Get t=0 checkpoint
    if 0 not in checkpoints:
        return CheckResult(
            name="Initial Condition",
            passed=False,
            message="No t=0 checkpoint found",
        )
    
    V_t0 = checkpoints[0]
    V0 = compute_V0(grid_axes, R_KO, center)
    
    # Compare
    diff = np.abs(V_t0 - V0)
    max_diff = float(np.max(diff))
    mean_diff = float(np.mean(diff))
    
    passed = max_diff < tol
    
    if passed:
        message = f"V(t=0) matches V0 (max diff = {max_diff:.2e})"
    else:
        message = f"V(t=0) differs from V0: max diff = {max_diff:.2e}, mean = {mean_diff:.2e}"
    
    logger.info(f"  Max difference: {max_diff:.2e}")
    logger.info(f"  Mean difference: {mean_diff:.2e}")
    logger.info(f"  Tolerance: {tol:.2e}")
    
    return CheckResult(
        name="Initial Condition",
        passed=passed,
        message=message,
        details={
            "max_diff": max_diff,
            "mean_diff": mean_diff,
            "tolerance": tol,
        },
    )


# =============================================================================
# Check 2: Monotonicity
# =============================================================================


def check_monotonicity(
    exp: dict[str, Any],
    n_samples: int = 1000,
    tol: float = 1e-6,
    seed: int = 42,
) -> CheckResult:
    """
    Check the monotonicity property of the value function.
    
    For a BRT (backward reachable tube) in a safety differential game:
    - V(t, z) <= V(s, z) for t < s (backward time)
    
    In terms of our checkpoint labels (positive seconds from t=0):
    - V_t3600 <= V_t1800 <= V_t0000
    
    This means the unsafe region grows as we go backward in time.
    """
    logger.info("Check 2: Monotonicity (V non-increasing backward in time)")
    
    checkpoints = exp["checkpoints"]
    times = sorted(checkpoints.keys())
    
    if len(times) < 2:
        return CheckResult(
            name="Monotonicity",
            passed=True,
            message="Only one checkpoint, skipping monotonicity check",
        )
    
    # Sample random grid points
    np.random.seed(seed)
    shape = checkpoints[times[0]].shape
    total_points = np.prod(shape)
    
    # Generate random flat indices
    n_samples = min(n_samples, total_points)
    sample_indices = np.random.choice(total_points, size=n_samples, replace=False)
    
    # Convert to multi-dimensional indices
    multi_indices = np.unravel_index(sample_indices, shape)
    
    # Check monotonicity: V at later checkpoint (larger t) should be >= V at earlier
    # Since our checkpoints are labeled as 0, 600, 1200, ... (seconds from t=0)
    # And backward time means t goes from 0 to -T
    # Checkpoint 0 is t=0, checkpoint 3600 is t=-3600
    # So V[3600] <= V[0] (later labeled checkpoint has smaller actual time)
    
    violations = 0
    max_violation = 0.0
    violation_pairs = []
    
    for i in range(len(times) - 1):
        t_earlier = times[i]      # e.g., 0 (corresponds to t=0)
        t_later = times[i + 1]    # e.g., 600 (corresponds to t=-600)
        
        V_earlier = checkpoints[t_earlier]
        V_later = checkpoints[t_later]
        
        # Sample values at random points
        V_earlier_samples = V_earlier[multi_indices]
        V_later_samples = V_later[multi_indices]
        
        # Monotonicity: V_later <= V_earlier (since t_later is further back in time)
        diff = V_later_samples - V_earlier_samples
        violations_here = np.sum(diff > tol)
        
        if violations_here > 0:
            max_violation = max(max_violation, float(np.max(diff)))
            violations += violations_here
            violation_pairs.append((t_earlier, t_later, violations_here))
    
    violation_rate = violations / (n_samples * (len(times) - 1))
    
    # Allow small violation rate due to numerical errors
    passed = violation_rate < 0.01  # Less than 1% violations
    
    if passed:
        if violations == 0:
            message = f"Monotonicity satisfied ({n_samples} samples, {len(times)} times)"
        else:
            message = (f"Minor violations: {violations} ({violation_rate*100:.2f}%), "
                      f"max={max_violation:.2e}")
    else:
        message = (f"Significant violations: {violations} ({violation_rate*100:.1f}%), "
                  f"max violation={max_violation:.2e}")
        for t1, t2, n in violation_pairs:
            logger.warning(f"  t={t1}s -> t={t2}s: {n} violations")
    
    logger.info(f"  Samples tested: {n_samples}")
    logger.info(f"  Time pairs: {len(times) - 1}")
    logger.info(f"  Violations: {violations} ({violation_rate*100:.2f}%)")
    if max_violation > 0:
        logger.info(f"  Max violation magnitude: {max_violation:.2e}")
    
    return CheckResult(
        name="Monotonicity",
        passed=passed,
        message=message,
        details={
            "n_samples": n_samples,
            "n_times": len(times),
            "violations": violations,
            "violation_rate": violation_rate,
            "max_violation": max_violation,
            "tolerance": tol,
        },
    )


# =============================================================================
# Check 3: Target invariance
# =============================================================================


def check_target_invariance(
    exp: dict[str, Any],
    n_samples: int = 500,
    margin: float = 0.8,
    seed: int = 42,
) -> CheckResult:
    """
    Check that points inside the keep-out zone remain unsafe for all times.
    
    For a BRT, if a state is inside the target set at t=0, it should remain
    inside (or have V <= 0) for all earlier times. This is because:
    - Being inside the target means you've already collided
    - Once collided, you can't "un-collide" by going backward in time
    
    We sample points well inside the keep-out zone (using margin factor)
    and check V <= 0 for all checkpoints.
    """
    logger.info("Check 3: Target invariance (inside keep-out stays unsafe)")
    
    checkpoints = exp["checkpoints"]
    grid_axes = exp["grid_axes"]
    config = exp["config"]
    
    R_KO = config["keepout"]["radius"]
    center = config["keepout"].get("center", [0.0, 0.0])
    cx, cy = center
    
    # Find grid points inside keep-out zone (with margin for robustness)
    x_axis, y_axis, vx_axis, vy_axis = grid_axes
    X, Y, VX, VY = np.meshgrid(x_axis, y_axis, vx_axis, vy_axis, indexing="ij")
    
    # Distance from center
    dist = np.sqrt((X - cx)**2 + (Y - cy)**2)
    
    # Points well inside keep-out (within margin * R_KO)
    inside_mask = dist < margin * R_KO
    n_inside = int(np.sum(inside_mask))
    
    if n_inside == 0:
        return CheckResult(
            name="Target Invariance",
            passed=True,
            message=f"No grid points inside {margin*100:.0f}% of keep-out zone",
        )
    
    # Sample random points inside
    np.random.seed(seed)
    inside_indices = np.where(inside_mask.ravel())[0]
    n_samples = min(n_samples, len(inside_indices))
    sample_indices = np.random.choice(inside_indices, size=n_samples, replace=False)
    multi_indices = np.unravel_index(sample_indices, X.shape)
    
    # Check all checkpoints
    violations = 0
    violation_times = []
    
    for t, V in checkpoints.items():
        V_samples = V[multi_indices]
        violations_here = int(np.sum(V_samples > 0))
        
        if violations_here > 0:
            violations += violations_here
            violation_times.append(t)
    
    passed = violations == 0
    
    if passed:
        message = (f"All {n_samples} inside points remain unsafe "
                  f"across {len(checkpoints)} checkpoints")
    else:
        message = (f"{violations} violations at times: {violation_times} "
                  f"(points inside keep-out have V > 0)")
    
    logger.info(f"  Grid points inside {margin*100:.0f}% of R_KO: {n_inside}")
    logger.info(f"  Samples tested: {n_samples}")
    logger.info(f"  Checkpoints: {len(checkpoints)}")
    logger.info(f"  Violations: {violations}")
    
    return CheckResult(
        name="Target Invariance",
        passed=passed,
        message=message,
        details={
            "n_inside_grid": n_inside,
            "n_samples": n_samples,
            "margin": margin,
            "violations": violations,
            "violation_times": violation_times,
        },
    )


# =============================================================================
# Check 4: Visual quick-check
# =============================================================================


def generate_qc_plot(
    exp: dict[str, Any],
    output_dir: Path,
) -> CheckResult:
    """
    Generate a quick-check diagnostic plot.
    
    Shows value function at different times and the initial condition
    for visual verification.
    """
    logger.info("Check 4: Generating visual quick-check plot")
    
    checkpoints = exp["checkpoints"]
    grid_axes = exp["grid_axes"]
    config = exp["config"]
    
    R_KO = config["keepout"]["radius"]
    times = sorted(checkpoints.keys())
    
    # Select up to 4 representative times
    if len(times) <= 4:
        plot_times = times
    else:
        # First, middle, 3/4, last
        indices = [0, len(times)//3, 2*len(times)//3, len(times)-1]
        plot_times = [times[i] for i in indices]
    
    # Find slice indices for vx=0, vy=0
    vx_axis, vy_axis = grid_axes[2], grid_axes[3]
    vx_idx = len(vx_axis) // 2
    vy_idx = len(vy_axis) // 2
    
    # Create figure
    n_plots = len(plot_times)
    fig, axes = plt.subplots(1, n_plots, figsize=(4 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]
    
    x_axis, y_axis = grid_axes[0], grid_axes[1]
    X, Y = np.meshgrid(x_axis, y_axis, indexing="ij")
    
    for ax, t in zip(axes, plot_times):
        V = checkpoints[t]
        V2d = V[:, :, vx_idx, vy_idx]
        
        # Filled contours
        vmax = max(abs(V2d.min()), abs(V2d.max()))
        cf = ax.contourf(X, Y, V2d, levels=20, cmap="RdBu", vmin=-vmax, vmax=vmax)
        
        # Zero contour (BRT boundary)
        ax.contour(X, Y, V2d, levels=[0], colors="black", linewidths=2)
        
        # Keep-out zone
        circle = plt.Circle((0, 0), R_KO, fill=False, color="red", linewidth=2, linestyle="--")
        ax.add_patch(circle)
        
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(f"t = -{t}s")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
    
    # Add colorbar
    fig.colorbar(cf, ax=axes, label="Value function", shrink=0.8)
    
    fig.suptitle("BRT Value Function Quick-Check (vx=0, vy=0 slice)", fontsize=12)
    fig.tight_layout()
    
    # Save
    output_dir.mkdir(parents=True, exist_ok=True)
    qc_path = output_dir / "qc_value_function.png"
    fig.savefig(qc_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    
    logger.info(f"  Saved: {qc_path}")
    
    # Also generate V0 comparison plot
    fig2, axes2 = plt.subplots(1, 3, figsize=(12, 4))
    
    V_t0 = checkpoints[0]
    V0 = compute_V0(grid_axes, R_KO)
    
    V_t0_2d = V_t0[:, :, vx_idx, vy_idx]
    V0_2d = V0[:, :, vx_idx, vy_idx]
    diff_2d = V_t0_2d - V0_2d
    
    # V(t=0)
    cf1 = axes2[0].contourf(X, Y, V_t0_2d, levels=20, cmap="RdBu")
    axes2[0].contour(X, Y, V_t0_2d, levels=[0], colors="black", linewidths=1.5)
    axes2[0].set_title("V(t=0)")
    axes2[0].set_aspect("equal")
    fig2.colorbar(cf1, ax=axes2[0])
    
    # V0 (expected)
    cf2 = axes2[1].contourf(X, Y, V0_2d, levels=20, cmap="RdBu")
    axes2[1].contour(X, Y, V0_2d, levels=[0], colors="black", linewidths=1.5)
    axes2[1].set_title("V0 (expected)")
    axes2[1].set_aspect("equal")
    fig2.colorbar(cf2, ax=axes2[1])
    
    # Difference
    cf3 = axes2[2].contourf(X, Y, diff_2d, levels=20, cmap="coolwarm")
    axes2[2].set_title(f"V(t=0) - V0\nmax={np.max(np.abs(diff_2d)):.2e}")
    axes2[2].set_aspect("equal")
    fig2.colorbar(cf3, ax=axes2[2])
    
    for ax in axes2:
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    
    fig2.suptitle("Initial Condition Comparison (vx=0, vy=0 slice)", fontsize=12)
    fig2.tight_layout()
    
    qc_path2 = output_dir / "qc_initial_condition.png"
    fig2.savefig(qc_path2, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    
    logger.info(f"  Saved: {qc_path2}")
    
    return CheckResult(
        name="Visual Quick-Check",
        passed=True,
        message=f"Saved plots to {output_dir}",
        details={
            "plots": [str(qc_path), str(qc_path2)],
        },
    )


# =============================================================================
# Check 5: Value range sanity
# =============================================================================


def check_value_range(
    exp: dict[str, Any],
) -> CheckResult:
    """
    Check that value function ranges are reasonable.
    
    - Values should be finite (no NaN or Inf)
    - Range should be roughly symmetric around zero
    - Maximum absolute value should be on order of grid extent
    """
    logger.info("Check 5: Value range sanity")
    
    checkpoints = exp["checkpoints"]
    grid_axes = exp["grid_axes"]
    config = exp["config"]
    
    issues = []
    
    # Expected range based on grid extent
    x_extent = grid_axes[0][-1] - grid_axes[0][0]
    y_extent = grid_axes[1][-1] - grid_axes[1][0]
    max_expected = np.sqrt(x_extent**2 + y_extent**2)  # Diagonal
    
    for t, V in checkpoints.items():
        # Check for NaN/Inf
        if np.any(np.isnan(V)):
            issues.append(f"t={t}s: NaN values detected")
        if np.any(np.isinf(V)):
            issues.append(f"t={t}s: Inf values detected")
        
        # Check range
        v_min, v_max = float(np.min(V)), float(np.max(V))
        logger.info(f"  t={t}s: V in [{v_min:.2f}, {v_max:.2f}]")
        
        if abs(v_max) > 2 * max_expected:
            issues.append(f"t={t}s: max value {v_max:.2f} exceeds 2x grid diagonal {max_expected:.2f}")
    
    passed = len(issues) == 0
    
    if passed:
        message = f"Value ranges reasonable across {len(checkpoints)} checkpoints"
    else:
        message = f"{len(issues)} issues found: {'; '.join(issues[:3])}"
        for issue in issues:
            logger.warning(f"  {issue}")
    
    return CheckResult(
        name="Value Range",
        passed=passed,
        message=message,
        details={
            "issues": issues,
            "max_expected": max_expected,
        },
    )


# =============================================================================
# Main
# =============================================================================


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate BRT value function with sanity checks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    
    parser.add_argument(
        "--exp_dir",
        type=str,
        required=True,
        help="Path to experiment directory",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-4,
        help="Tolerance for initial condition check (default: 1e-4)",
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=1000,
        help="Number of random samples for statistical checks (default: 1000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating diagnostic plots",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for plots (default: results/figures/{exp_name}/validation)",
    )
    
    args = parser.parse_args()
    
    # Validate experiment directory
    exp_dir = Path(args.exp_dir)
    if not exp_dir.exists():
        logger.error(f"Experiment directory not found: {exp_dir}")
        return 2
    
    # Determine output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        exp_name = exp_dir.name
        output_dir = Path("results/figures") / exp_name / "validation"
    
    # Load experiment
    try:
        exp = load_experiment(exp_dir)
    except Exception as e:
        logger.error(f"Failed to load experiment: {e}")
        return 2
    
    logger.info("")
    logger.info("=" * 60)
    logger.info("BRT VALUE FUNCTION VALIDATION")
    logger.info("=" * 60)
    
    # Run all checks
    results: list[CheckResult] = []
    
    # Check 1: Initial condition
    results.append(check_initial_condition(exp, tol=args.tol))
    logger.info(f"  {results[-1]}")
    logger.info("")
    
    # Check 2: Monotonicity
    results.append(check_monotonicity(exp, n_samples=args.n_samples, seed=args.seed))
    logger.info(f"  {results[-1]}")
    logger.info("")
    
    # Check 3: Target invariance
    results.append(check_target_invariance(exp, n_samples=args.n_samples, seed=args.seed))
    logger.info(f"  {results[-1]}")
    logger.info("")
    
    # Check 4: Value range
    results.append(check_value_range(exp))
    logger.info(f"  {results[-1]}")
    logger.info("")
    
    # Check 5: Visual quick-check
    if not args.no_plots:
        results.append(generate_qc_plot(exp, output_dir))
        logger.info(f"  {results[-1]}")
        logger.info("")
    
    # Summary
    n_passed = sum(1 for r in results if r.passed)
    n_total = len(results)
    all_passed = n_passed == n_total
    
    logger.info("=" * 60)
    logger.info("VALIDATION SUMMARY")
    logger.info("=" * 60)
    
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        logger.info(f"  [{status}] {r.name}")
    
    logger.info("")
    logger.info(f"Result: {n_passed}/{n_total} checks passed")
    
    if all_passed:
        logger.info("")
        logger.info("All validation checks PASSED.")
        return 0
    else:
        logger.info("")
        logger.error("Some validation checks FAILED.")
        logger.info("")
        logger.info("ACTIONABLE STEPS:")
        
        for r in results:
            if not r.passed:
                if r.name == "Initial Condition":
                    logger.info(f"  - {r.name}: Check target function implementation. "
                               "Ensure V0 = signed distance to keep-out zone.")
                elif r.name == "Monotonicity":
                    logger.info(f"  - {r.name}: Check Hamiltonian sign conventions. "
                               "For safety games, controller minimizes, disturbance maximizes.")
                elif r.name == "Target Invariance":
                    logger.info(f"  - {r.name}: Points inside target should always be unsafe. "
                               "Check boundary conditions in solver.")
                elif r.name == "Value Range":
                    logger.info(f"  - {r.name}: Check for numerical instability. "
                               "Consider reducing time step or grid spacing.")
        
        return 1


if __name__ == "__main__":
    sys.exit(main())
