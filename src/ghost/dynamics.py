"""Dynamics read from a plan: kernel ``K``, operator ``A_hat``, sign check."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .cost import Gene, PCAResult, Regulation

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class DynamicsResult:
    """Kernel ``K`` and barycentric PC-space motion.

    ``self_transport`` is the fraction of plan mass on the diagonal.
    """

    kernel: FloatArray
    next_coordinates: FloatArray
    displacement: FloatArray
    self_transport: float


@dataclass(frozen=True)
class OperatorResult:
    """Operator reconstructed from a plan.

    ``cross_moment`` is ``M = sum_ab P_ab (z_b - z_a) z_a^T``, ``pc_operator``
    is ``M Lambda^-1`` and ``A_hat`` is its lift to gene space.
    """

    cross_moment: FloatArray
    pc_operator: FloatArray
    A_hat: FloatArray


@dataclass(frozen=True)
class AngularResult:
    """Circular-flow diagnostic (two retained PCs only).

    Angles are measured in the PC plane, so their sign follows the orientation
    of the PC basis.
    """

    angles: FloatArray
    next_angles: FloatArray
    angular_steps: FloatArray
    mean_step: float
    standard_deviation: float


@dataclass(frozen=True)
class SignCheck:
    """A-posteriori check ``r * A_hat[j, i] > 0`` for every regulation ``(i, j, r)``."""

    regulations: tuple[Regulation, ...]
    values: FloatArray
    satisfied: NDArray[np.bool_]

    @property
    def fraction(self) -> float:
        """Fraction of regulations whose sign is respected (NaN if none)."""
        return float(self.satisfied.mean()) if self.satisfied.size else float("nan")


def _nonnegative_square(plan: ArrayLike, name: str = "plan") -> FloatArray:
    P = np.asarray(plan, dtype=float)
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError(f"{name} must be square.")
    if not np.all(np.isfinite(P)) or np.any(P < 0.0):
        raise ValueError(f"{name} must be finite and nonnegative.")
    return P


def transition_dynamics(plan: ArrayLike, coordinates: ArrayLike) -> DynamicsResult:
    """Row-normalise a plan into the kernel and compute barycentric displacements."""
    P = _nonnegative_square(plan)
    z = np.asarray(coordinates, dtype=float)
    if z.ndim != 2 or z.shape[0] != P.shape[0] or not np.all(np.isfinite(z)):
        raise ValueError("coordinates must be finite with one row per plan row.")
    rows = P.sum(axis=1)
    if np.any(rows <= 0.0):
        raise ValueError("Every plan row must have positive mass.")
    kernel = P / rows[:, None]
    next_coordinates = kernel @ z
    return DynamicsResult(
        kernel=kernel,
        next_coordinates=next_coordinates,
        displacement=next_coordinates - z,
        self_transport=float(np.trace(P) / P.sum()),
    )


def reconstruct_operator(plan: ArrayLike, pca: PCAResult) -> OperatorResult:
    """Mass-weighted least-squares operator ``A_hat`` implied by ``plan``.

    Row sums of ``plan`` are the source masses; they must equal the PCA masses.
    """
    P = _nonnegative_square(plan)
    z = pca.coordinates
    if P.shape[0] != z.shape[0]:
        raise ValueError(f"plan must have shape ({z.shape[0]}, {z.shape[0]}).")
    cross_moment = np.einsum("ab,bi,aj->ij", P, z, z) - np.einsum(
        "a,ai,aj->ij", P.sum(axis=1), z, z
    )
    pc_operator = cross_moment / pca.eigenvalues[None, :]
    return OperatorResult(
        cross_moment=cross_moment,
        pc_operator=pc_operator,
        A_hat=pca.components @ pc_operator @ pca.components.T,
    )


def check_signs(
    A_hat: ArrayLike, genes: Sequence[Gene], regulations: Sequence[Regulation]
) -> SignCheck:
    """Check ``r * A_hat[j, i] > 0`` for each regulation ``(i, j, r)``."""
    A = np.asarray(A_hat, dtype=float)
    position = {gene: n for n, gene in enumerate(genes)}
    values = np.array(
        [r * A[position[j], position[i]] for i, j, r in regulations], dtype=float
    )
    return SignCheck(tuple(regulations), values, values > 0.0)


def angular_diagnostic(kernel: ArrayLike, coordinates: ArrayLike) -> AngularResult:
    """Signed angular step of the barycentric successor, for exactly two PCs."""
    K = np.asarray(kernel, dtype=float)
    z = np.asarray(coordinates, dtype=float)
    if z.ndim != 2 or z.shape[1] != 2:
        raise ValueError("angular_diagnostic requires coordinates with k=2.")
    if K.shape != (z.shape[0], z.shape[0]):
        raise ValueError("kernel must be square over the cells.")
    if not np.all(np.isfinite(K)) or np.any(K < 0.0):
        raise ValueError("kernel must be finite and nonnegative.")
    if not np.allclose(K.sum(axis=1), 1.0, rtol=1e-9, atol=1e-11):
        raise ValueError("Rows of kernel must sum to one.")
    angles = np.arctan2(z[:, 1], z[:, 0])
    next_angles = np.arctan2(K @ np.sin(angles), K @ np.cos(angles))
    steps = (next_angles - angles + np.pi) % (2.0 * np.pi) - np.pi
    return AngularResult(
        angles=angles,
        next_angles=next_angles,
        angular_steps=steps,
        mean_step=float(np.mean(steps)),
        standard_deviation=float(np.std(steps)),
    )
