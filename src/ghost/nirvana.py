"""Open systems: a nirvana state that absorbs deaths and emits births."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .sinkhorn import SinkhornResult, _as_masses, solve_entropic_ot

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class OpenResult:
    """Plan with nirvana. Index 0 of ``masses``, ``cost`` and ``transport`` is nirvana.

    ``birth`` and ``death`` hold ``P[0, a] / m[a]`` and ``P[a, 0] / m[a]`` for the
    cells ``a = 1, ..., N`` (``P`` the augmented plan, ``m`` the augmented masses).
    ``kernel`` is the survival-conditioned kernel over the cells.
    """

    masses: FloatArray
    cost: FloatArray
    transport: SinkhornResult
    birth: FloatArray
    death: FloatArray
    kernel: FloatArray

    @property
    def conditional_plan(self) -> FloatArray:
        """Closed-system plan ``diag(m) K``, for ``reconstruct_operator``."""
        m = self.masses[1:] / self.masses[1:].sum()
        return m[:, None] * self.kernel


def solve_open_ot(
    cost: ArrayLike,
    masses: ArrayLike,
    epsilon: float,
    *,
    nirvana_mass: float,
    birth_death_cost: float,
    nirvana_stay_cost: float,
    tolerance: float = 1e-9,
    max_iterations: int = 10_000,
) -> OpenResult:
    """Solve entropic OT with nirvana adjoined to the cells.

    The augmented masses are ``(nirvana_mass, (1 - nirvana_mass) * masses)`` and
    the augmented cost has ``cost`` on the cells, ``birth_death_cost`` between
    nirvana and any cell, and ``nirvana_stay_cost`` for nirvana to itself.
    Only ``nirvana_mass`` and ``nirvana_stay_cost - 2 * birth_death_cost`` change
    the plan.
    """
    C = np.asarray(cost, dtype=float)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError("cost must be a square matrix.")
    n = C.shape[0]
    m = _as_masses(masses, n)
    if not 0.0 < nirvana_mass < 1.0:
        raise ValueError("nirvana_mass must lie strictly between 0 and 1.")

    m_bar = np.concatenate([[nirvana_mass], (1.0 - nirvana_mass) * m])
    C_bar = np.full((n + 1, n + 1), float(birth_death_cost))
    C_bar[1:, 1:] = C
    C_bar[0, 0] = nirvana_stay_cost
    transport = solve_entropic_ot(
        C_bar, m_bar, epsilon, tolerance=tolerance, max_iterations=max_iterations
    )
    P = transport.plan
    cells = P[1:, 1:]
    return OpenResult(
        masses=m_bar,
        cost=C_bar,
        transport=transport,
        birth=P[0, 1:] / m_bar[1:],
        death=P[1:, 0] / m_bar[1:],
        kernel=cells / cells.sum(axis=1, keepdims=True),
    )
