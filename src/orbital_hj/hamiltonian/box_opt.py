"""
Analytic Hamiltonian optimization for box-bounded inputs.

This module provides closed-form solutions for optimizing the Hamiltonian
over box-constrained control and disturbance inputs in differential games.

Problem Setup:
    Control-affine dynamics: z_dot = f(z) + G_u @ u + G_d @ d
    
    The Hamiltonian for the differential game is:
        H(z, p) = p^T @ f(z) + p^T @ G_u @ u + p^T @ G_d @ d
    
    where p = ∇V is the co-state (gradient of the value function).

Game Order and Sign Conventions:
    We implement a SAFETY GAME where:
    
    1. Controller (Player 1): MINIMIZES the Hamiltonian
       - Objective: Keep V(z) > 0 (stay outside unsafe set)
       - Strategy: Choose u to decrease V as slowly as possible
       
    2. Disturbance (Player 2): MAXIMIZES the Hamiltonian
       - Objective: Drive V(z) < 0 (push into unsafe set)
       - Strategy: Choose d to increase V as quickly as possible
    
    The game order is: min_u max_d H(z, p, u, d)
    
    This corresponds to the HJI equation:
        ∂V/∂t + min_u max_d { ∇V · (f + G_u u + G_d d) } = 0

Optimal Strategy Derivation:
    For the control term: p^T @ G_u @ u
    
    Define: q_u = G_u^T @ p  (the "switching function" for control)
    Then: p^T @ G_u @ u = q_u^T @ u = Σ_i (q_u[i] * u[i])
    
    For box constraints |u[i]| ≤ u_max:
    
    MINIMIZING (controller):
        u*[i] = -u_max * sign(q_u[i])
        
        Intuition: If q_u[i] > 0, choosing u[i] = -u_max minimizes q_u[i]*u[i]
        
    MAXIMIZING (disturbance):
        d*[i] = +d_max * sign(q_d[i])
        
        Intuition: If q_d[i] > 0, choosing d[i] = +d_max maximizes q_d[i]*d[i]

Robust Sign Handling:
    When q[i] ≈ 0, the optimal input is not well-defined (singular surface).
    We use a tolerance-based approach:
        - If |q[i]| < tol: return 0 (neutral, on singular surface)
        - Otherwise: return ±bound * sign(q[i])
    
    This avoids numerical issues and provides a smooth approximation.

Example:
    >>> import numpy as np
    >>> from orbital_hj.hamiltonian import optimal_control, optimal_disturbance
    >>> 
    >>> # Co-state (gradient of value function)
    >>> p = np.array([0.1, -0.2, 1.0, 0.5])
    >>> 
    >>> # Control Jacobian (4x2 for HCW dynamics)
    >>> G_u = np.array([[0, 0], [0, 0], [1, 0], [0, 1]])
    >>> 
    >>> # Optimal control (minimizing)
    >>> u_star = optimal_control(p, G_u, u_max=0.01, mode='min')
    >>> print(u_star)  # [-0.01, -0.01] (opposite direction of G_u^T @ p)

References:
    [1] Mitchell, I. M., Bayen, A. M., & Tomlin, C. J. (2005).
        A time-dependent Hamilton-Jacobi formulation of reachable sets.
        IEEE Transactions on Automatic Control.
    
    [2] Bansal, S., Chen, M., Herbert, S., & Tomlin, C. J. (2017).
        Hamilton-Jacobi reachability: A brief overview and recent advances.
        CDC Tutorial.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


# =============================================================================
# Robust sign function
# =============================================================================


def robust_sign(
    x: NDArray[np.floating] | float,
    tol: float = 1e-12,
) -> NDArray[np.floating] | float:
    """
    Compute sign with robust handling of near-zero values.

    For values with |x| < tol, returns 0 instead of ±1.
    This handles singular surfaces where the optimal control is undefined.

    Args:
        x: Input value(s).
        tol: Tolerance for considering x as zero.

    Returns:
        Sign of x: -1, 0, or +1.

    Example:
        >>> robust_sign(1e-15)
        0.0
        >>> robust_sign(0.1)
        1.0
        >>> robust_sign(-0.1)
        -1.0
    """
    x = np.asarray(x)
    result = np.sign(x)

    # Set near-zero values to exactly 0
    near_zero = np.abs(x) < tol
    if np.isscalar(result):
        if near_zero:
            return 0.0
        return float(result)
    else:
        result = result.astype(np.float64)
        result[near_zero] = 0.0
        return result


# =============================================================================
# Optimal control computation
# =============================================================================


def optimal_control(
    p: NDArray[np.floating],
    G_u: NDArray[np.floating],
    u_max: float | NDArray[np.floating],
    mode: Literal["min", "max"] = "min",
    tol: float = 1e-12,
) -> NDArray[np.floating]:
    """
    Compute optimal control for box-bounded control-affine system.

    For the Hamiltonian term p^T @ G_u @ u with box constraints |u| ≤ u_max,
    finds the optimal u that minimizes or maximizes this term.

    Args:
        p: Co-state vector (gradient of value function), shape (n,).
        G_u: Control Jacobian matrix, shape (n, m) where m is control dim.
        u_max: Control bound. Scalar for symmetric bounds, or array of shape (m,).
        mode: 'min' for minimizing player (safety controller),
              'max' for maximizing player.
        tol: Tolerance for robust sign computation.

    Returns:
        Optimal control u* of shape (m,).

    Mathematical Derivation:
        The objective is: opt_u { p^T @ G_u @ u } = opt_u { (G_u^T @ p)^T @ u }
        
        Define: q = G_u^T @ p  (shape (m,))
        
        The objective becomes: opt_u { sum_i q[i] * u[i] }
        
        For box constraints -u_max ≤ u[i] ≤ u_max:
        
        MINIMIZE: u[i]* = -u_max * sign(q[i])
            (if q[i] > 0, want u[i] < 0 to minimize; if q[i] < 0, want u[i] > 0)
            
        MAXIMIZE: u[i]* = +u_max * sign(q[i])
            (if q[i] > 0, want u[i] > 0 to maximize; if q[i] < 0, want u[i] < 0)

    Example:
        >>> p = np.array([0.1, -0.2, 1.0, 0.5])  # 4D state
        >>> G_u = np.array([[0, 0], [0, 0], [1, 0], [0, 1]])  # 4x2
        >>> u_star = optimal_control(p, G_u, u_max=0.01, mode='min')
        >>> # q = G_u.T @ p = [1.0, 0.5]
        >>> # u_star = -0.01 * sign([1.0, 0.5]) = [-0.01, -0.01]
    """
    p = np.asarray(p)
    G_u = np.asarray(G_u)

    # Validate dimensions
    if p.ndim != 1:
        raise ValueError(f"p must be 1D, got shape {p.shape}")
    if G_u.ndim != 2:
        raise ValueError(f"G_u must be 2D, got shape {G_u.shape}")
    if G_u.shape[0] != len(p):
        raise ValueError(
            f"G_u rows ({G_u.shape[0]}) must match p length ({len(p)})"
        )

    # Compute switching function: q = G_u^T @ p
    q = G_u.T @ p  # shape (m,)

    # Handle scalar or vector u_max
    u_max = np.atleast_1d(np.asarray(u_max))
    if len(u_max) == 1:
        u_max = np.full(len(q), u_max[0])

    if len(u_max) != len(q):
        raise ValueError(
            f"u_max length ({len(u_max)}) must match control dim ({len(q)})"
        )

    # Compute optimal control
    sign_q = robust_sign(q, tol)

    if mode == "min":
        # Minimizing player: go opposite to gradient
        u_star = -u_max * sign_q
    elif mode == "max":
        # Maximizing player: go along gradient
        u_star = u_max * sign_q
    else:
        raise ValueError(f"mode must be 'min' or 'max', got '{mode}'")

    return u_star


def optimal_disturbance(
    p: NDArray[np.floating],
    G_d: NDArray[np.floating],
    d_max: float | NDArray[np.floating],
    mode: Literal["min", "max"] = "max",
    tol: float = 1e-12,
) -> NDArray[np.floating]:
    """
    Compute optimal disturbance for box-bounded control-affine system.

    For the Hamiltonian term p^T @ G_d @ d with box constraints |d| ≤ d_max,
    finds the optimal d that minimizes or maximizes this term.

    Args:
        p: Co-state vector (gradient of value function), shape (n,).
        G_d: Disturbance Jacobian matrix, shape (n, k) where k is disturbance dim.
        d_max: Disturbance bound. Scalar or array of shape (k,).
        mode: 'max' for adversarial disturbance (tries to cause collision),
              'min' for cooperative disturbance (helps controller).
        tol: Tolerance for robust sign computation.

    Returns:
        Optimal disturbance d* of shape (k,).

    Game Convention:
        In a SAFETY GAME:
        - Controller minimizes H (mode='min' for control)
        - Disturbance maximizes H (mode='max' for disturbance)
        
        This is the standard convention for reach-avoid problems where
        the disturbance is adversarial (worst-case analysis).

    Example:
        >>> p = np.array([0.1, -0.2, 1.0, 0.5])
        >>> G_d = np.array([[0, 0], [0, 0], [1, 0], [0, 1]])
        >>> d_star = optimal_disturbance(p, G_d, d_max=0.001, mode='max')
        >>> # d_star = +0.001 * sign([1.0, 0.5]) = [0.001, 0.001]
    """
    # This is the same computation as optimal_control, just with different defaults
    return optimal_control(p, G_d, d_max, mode=mode, tol=tol)


# =============================================================================
# Combined Hamiltonian computation
# =============================================================================


def hamiltonian_value(
    p: NDArray[np.floating],
    f: NDArray[np.floating],
    G_u: NDArray[np.floating],
    G_d: NDArray[np.floating],
    u_max: float,
    d_max: float,
    control_mode: Literal["min", "max"] = "min",
    disturbance_mode: Literal["min", "max"] = "max",
    tol: float = 1e-12,
) -> tuple[float, NDArray[np.floating], NDArray[np.floating]]:
    """
    Compute the optimal Hamiltonian value and corresponding inputs.

    Evaluates:
        H* = p^T @ f + opt_u{p^T @ G_u @ u} + opt_d{p^T @ G_d @ d}

    Args:
        p: Co-state vector, shape (n,).
        f: Drift dynamics f(z), shape (n,).
        G_u: Control Jacobian, shape (n, m).
        G_d: Disturbance Jacobian, shape (n, k).
        u_max: Control bound.
        d_max: Disturbance bound.
        control_mode: 'min' or 'max' for control player.
        disturbance_mode: 'max' or 'min' for disturbance player.
        tol: Tolerance for robust sign.

    Returns:
        Tuple of (H_value, u_star, d_star):
            - H_value: Optimal Hamiltonian value (scalar).
            - u_star: Optimal control, shape (m,).
            - d_star: Optimal disturbance, shape (k,).

    Example:
        >>> # For safety game (min_u max_d H)
        >>> H, u_star, d_star = hamiltonian_value(
        ...     p, f, G_u, G_d,
        ...     u_max=0.01, d_max=0.001,
        ...     control_mode='min', disturbance_mode='max'
        ... )
    """
    p = np.asarray(p)
    f = np.asarray(f)

    # Compute optimal inputs
    u_star = optimal_control(p, G_u, u_max, mode=control_mode, tol=tol)
    d_star = optimal_disturbance(p, G_d, d_max, mode=disturbance_mode, tol=tol)

    # Compute Hamiltonian value
    # H = p^T @ (f + G_u @ u_star + G_d @ d_star)
    z_dot = f + G_u @ u_star + G_d @ d_star
    H_value = float(p @ z_dot)

    return H_value, u_star, d_star


# =============================================================================
# Vectorized versions for grid computation
# =============================================================================


def optimal_control_vectorized(
    p_batch: NDArray[np.floating],
    G_u: NDArray[np.floating],
    u_max: float | NDArray[np.floating],
    mode: Literal["min", "max"] = "min",
    tol: float = 1e-12,
) -> NDArray[np.floating]:
    """
    Compute optimal control for a batch of co-state vectors.

    This is the vectorized version of optimal_control for efficiency
    when computing over a grid of states.

    Args:
        p_batch: Batch of co-state vectors, shape (..., n).
        G_u: Control Jacobian matrix, shape (n, m).
        u_max: Control bound.
        mode: 'min' or 'max'.
        tol: Tolerance for robust sign.

    Returns:
        Optimal controls, shape (..., m).

    Example:
        >>> # For 4D grid of 45x45x25x25 with 4D state
        >>> p_grid = np.random.randn(45, 45, 25, 25, 4)
        >>> u_grid = optimal_control_vectorized(p_grid, G_u, u_max=0.01)
        >>> print(u_grid.shape)  # (45, 45, 25, 25, 2)
    """
    p_batch = np.asarray(p_batch)
    G_u = np.asarray(G_u)

    # Compute switching function: q = p_batch @ G_u (batched matrix-vector product)
    # p_batch: (..., n), G_u: (n, m) -> q: (..., m)
    q = np.einsum("...i,ij->...j", p_batch, G_u)

    # Handle u_max
    u_max = np.atleast_1d(np.asarray(u_max))
    if len(u_max) == 1:
        u_max = np.full(G_u.shape[1], u_max[0])

    # Compute optimal control
    sign_q = robust_sign(q, tol)

    if mode == "min":
        u_star = -u_max * sign_q
    else:
        u_star = u_max * sign_q

    return u_star


def optimal_disturbance_vectorized(
    p_batch: NDArray[np.floating],
    G_d: NDArray[np.floating],
    d_max: float | NDArray[np.floating],
    mode: Literal["min", "max"] = "max",
    tol: float = 1e-12,
) -> NDArray[np.floating]:
    """
    Compute optimal disturbance for a batch of co-state vectors.

    Args:
        p_batch: Batch of co-state vectors, shape (..., n).
        G_d: Disturbance Jacobian matrix, shape (n, k).
        d_max: Disturbance bound.
        mode: 'min' or 'max'.
        tol: Tolerance for robust sign.

    Returns:
        Optimal disturbances, shape (..., k).
    """
    return optimal_control_vectorized(p_batch, G_d, d_max, mode=mode, tol=tol)


# =============================================================================
# Verification utilities
# =============================================================================


def verify_optimal_control_brute_force(
    p: NDArray[np.floating],
    G_u: NDArray[np.floating],
    u_max: float,
    mode: Literal["min", "max"],
    n_samples: int = 1000,
    tol: float = 1e-6,
) -> tuple[bool, NDArray[np.floating], NDArray[np.floating]]:
    """
    Verify optimal control by brute-force grid search.

    This function samples the control space and compares the analytic
    optimum with the best found by enumeration.

    Args:
        p: Co-state vector.
        G_u: Control Jacobian.
        u_max: Control bound.
        mode: 'min' or 'max'.
        n_samples: Number of samples per dimension.
        tol: Tolerance for comparison.

    Returns:
        Tuple of (is_optimal, u_analytic, u_brute_force).
    """
    m = G_u.shape[1]  # control dimension

    # Compute analytic solution
    u_analytic = optimal_control(p, G_u, u_max, mode=mode)

    # Generate grid over control space
    if m == 1:
        u_grid = np.linspace(-u_max, u_max, n_samples).reshape(-1, 1)
    elif m == 2:
        u1 = np.linspace(-u_max, u_max, n_samples)
        u2 = np.linspace(-u_max, u_max, n_samples)
        U1, U2 = np.meshgrid(u1, u2)
        u_grid = np.column_stack([U1.ravel(), U2.ravel()])
    else:
        # Random sampling for higher dimensions
        u_grid = np.random.uniform(-u_max, u_max, size=(n_samples**2, m))

    # Evaluate objective for each sample
    q = G_u.T @ p
    objectives = u_grid @ q  # (n_samples, )

    # Find best by brute force
    if mode == "min":
        best_idx = np.argmin(objectives)
    else:
        best_idx = np.argmax(objectives)
    u_brute = u_grid[best_idx]

    # Compare
    obj_analytic = q @ u_analytic
    obj_brute = objectives[best_idx]

    if mode == "min":
        is_optimal = obj_analytic <= obj_brute + tol
    else:
        is_optimal = obj_analytic >= obj_brute - tol

    return bool(is_optimal), u_analytic, u_brute
