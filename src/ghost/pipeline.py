"""The complete GHOST pipeline for a closed system."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .cost import (
    Gene,
    PCAResult,
    Regulation,
    ScalingResult,
    WeightInput,
    build_regulation_matrix,
    form_effective_cost,
    match_compatibility_scale,
    prepare_masses,
    regulatory_compatibility,
    resolve_regulatory_centre,
    squared_pc_distances,
    validate_inputs,
    weighted_pca,
)
from .dynamics import (
    AngularResult,
    DynamicsResult,
    OperatorResult,
    SignCheck,
    angular_diagnostic,
    check_signs,
    reconstruct_operator,
    transition_dynamics,
)
from .sinkhorn import SinkhornResult, solve_entropic_ot

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class GhostResult:
    """All intermediate and final quantities of :func:`ghost`.

    The plan is ``transport.plan``, the kernel ``dynamics.kernel`` and the
    lifted operator ``operator.A_hat``.
    """

    genes: tuple[Gene, ...]
    regulations: tuple[Regulation, ...]
    masses: FloatArray
    pca: PCAResult
    regulation_matrix: FloatArray
    squared_distances: FloatArray
    compatibility: FloatArray
    scaling: ScalingResult
    effective_cost: FloatArray
    transport: SinkhornResult
    dynamics: DynamicsResult
    operator: OperatorResult
    sign_check: SignCheck
    angular: AngularResult | None
    regulatory_centre: FloatArray


def ghost(
    X: ArrayLike,
    genes: Sequence[Gene],
    regulations: Sequence[Sequence[object]],
    k: int,
    alpha: float,
    epsilon: float,
    rho: float | None = None,
    *,
    m_a: ArrayLike | None = None,
    u_ij: WeightInput = None,
    d_ij: WeightInput = None,
    centering: str | ArrayLike = "mean",
    whiten: str = "centre",
    center: bool = True,
    delta: float = 1e-30,
    eigenvalue_tolerance: float | None = None,
    sinkhorn_tolerance: float = 1e-9,
    sinkhorn_max_iterations: int = 10_000,
    compute_angular: bool = True,
) -> GhostResult:
    """Run GHOST on a closed system.

    Parameters
    ----------
    X:
        Cell-by-gene expression matrix.
    genes:
        Unique gene names, one per column of ``X``.
    regulations:
        ``(regulator, target, sign)`` triples with sign in ``{-1, 0, 1}``.
    k:
        Number of principal components.
    alpha:
        Weight of the regulation in the cost.
    epsilon:
        Entropic regularisation.
    rho:
        Self-transport penalty, the diagonal of the cost. Optional.
    m_a:
        Strictly positive cell masses summing to one; uniform by default.
    u_ij:
        Nonnegative weights of activating edges: a scalar, a mapping keyed by
        ``(regulator, target)`` or a regulator-by-target matrix.
    d_ij:
        The same for repressing edges.
    centering:
        Where the regulatory field is expanded: ``"mean"``, ``"origin"`` or a vector.
    whiten:
        Second moment that whitens the regulatory field: ``"centre"``, ``"mean"`` or
        ``"identity"``.
    center:
        Mean-centre before PCA. ``False`` uses the raw second moment, which
        changes the retained subspace and hence the plan.
    delta, eigenvalue_tolerance, sinkhorn_tolerance, sinkhorn_max_iterations:
        Numerical tolerances.
    compute_angular:
        Compute the angular diagnostic when ``k == 2``.
    """
    expression, names, edges = validate_inputs(X, genes, regulations)
    masses = prepare_masses(expression.shape[0], m_a)
    pca = weighted_pca(
        expression, masses, k, center=center, eigenvalue_tolerance=eigenvalue_tolerance
    )
    G = build_regulation_matrix(names, edges, u_ij=u_ij, d_ij=d_ij)
    distances = squared_pc_distances(pca.coordinates)
    centre = resolve_regulatory_centre(pca.mean, centering)
    compatibility = regulatory_compatibility(pca, G, centering=centre, whiten=whiten)
    scaling = match_compatibility_scale(distances, compatibility, delta=delta)
    cost = form_effective_cost(distances, scaling.scaled_compatibility, alpha, rho=rho)
    transport = solve_entropic_ot(
        cost,
        masses,
        epsilon,
        tolerance=sinkhorn_tolerance,
        max_iterations=sinkhorn_max_iterations,
    )
    dynamics = transition_dynamics(transport.plan, pca.coordinates)
    operator = reconstruct_operator(transport.plan, pca)
    return GhostResult(
        genes=names,
        regulations=edges,
        masses=masses,
        pca=pca,
        regulation_matrix=G,
        squared_distances=distances,
        compatibility=compatibility,
        scaling=scaling,
        effective_cost=cost,
        transport=transport,
        dynamics=dynamics,
        operator=operator,
        sign_check=check_signs(operator.A_hat, names, edges),
        angular=(
            angular_diagnostic(dynamics.kernel, pca.coordinates)
            if compute_angular and k == 2
            else None
        ),
        regulatory_centre=centre,
    )


GHOST = ghost
