"""Entropic optimal transport, solved with POT's log-domain Sinkhorn."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import ot
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SinkhornResult:
    """Plan ``P`` and dual potentials of the entropic problem.

    ``log_u`` and ``log_v`` are the dual potentials divided by ``epsilon``, so
    that ``P = exp(log_u[:, None] + log_v[None, :] - C / epsilon)``.
    """

    plan: FloatArray
    log_plan: FloatArray
    log_u: FloatArray
    log_v: FloatArray
    epsilon: float
    iterations: int
    converged: bool
    marginal_error: float
    objective_without_entropy: float
    objective_with_entropy: float


def _as_masses(masses: ArrayLike, n: int | None = None) -> FloatArray:
    m = np.asarray(masses, dtype=float)
    if m.ndim != 1 or (n is not None and m.shape != (n,)):
        raise ValueError("masses must be a vector with one entry per state.")
    if not np.all(np.isfinite(m)) or np.any(m <= 0.0):
        raise ValueError("masses must be finite and strictly positive.")
    if not np.isclose(m.sum(), 1.0, rtol=1e-10, atol=1e-12):
        raise ValueError("masses must sum to one.")
    return m


def solve_entropic_ot(
    cost: ArrayLike,
    masses: ArrayLike,
    epsilon: float,
    *,
    tolerance: float = 1e-9,
    max_iterations: int = 10_000,
    warn: bool = True,
) -> SinkhornResult:
    """Minimise ``<C, P> - epsilon H(P)`` over plans with both marginals ``masses``.

    Calls ``ot.sinkhorn(..., method="sinkhorn_log")``; ``tolerance`` is its
    ``stopThr`` (2-norm of the column-marginal error).
    """
    C = np.asarray(cost, dtype=float)
    if C.ndim != 2 or C.shape[0] != C.shape[1] or not np.all(np.isfinite(C)):
        raise ValueError("cost must be a finite square matrix.")
    m = _as_masses(masses, C.shape[0])
    epsilon = float(epsilon)
    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and strictly positive.")
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and strictly positive.")
    if not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer.")

    plan, info = ot.sinkhorn(
        m, m, C, epsilon,
        method="sinkhorn_log",
        numItermax=int(max_iterations),
        stopThr=tolerance,
        log=True,
        warn=False,
    )
    log_u, log_v = info["log_u"], info["log_v"]
    log_plan = log_u[:, None] + log_v[None, :] - C / epsilon
    converged = bool(info["err"][-1] < tolerance)
    error = float(max(np.abs(plan.sum(1) - m).max(), np.abs(plan.sum(0) - m).max()))
    if not converged and warn:
        warnings.warn(
            f"Sinkhorn did not reach tolerance {tolerance:g} in {max_iterations} "
            f"iterations; marginal error is {error:.3g}.",
            RuntimeWarning,
            stacklevel=2,
        )
    transport_cost = float(np.sum(plan * C))
    return SinkhornResult(
        plan=plan,
        log_plan=log_plan,
        log_u=log_u,
        log_v=log_v,
        epsilon=epsilon,
        iterations=int(info["niter"]) + 1,
        converged=converged,
        marginal_error=error,
        objective_without_entropy=transport_cost,
        objective_with_entropy=transport_cost + epsilon * float(np.sum(plan * (log_plan - 1.0))),
    )
