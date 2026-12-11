"""From expression data to the effective cost matrix.

Notation: ``X`` is the cell-by-gene matrix, ``G`` the signed regulation matrix
(gene by gene, response by predictor), ``B_G`` the compatibility of cell
transitions with ``G``, ``D`` the squared distances between PC coordinates, and
``C`` the effective cost. Regulations are ``(regulator, target, sign)``
triples; ``G[j, i]`` holds the signed weight of the edge from regulator ``i``
to target ``j``.
"""

from __future__ import annotations

import warnings
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
Gene = Hashable
Regulation = tuple[Gene, Gene, int]
WeightInput = ArrayLike | Mapping[tuple[Gene, Gene], float] | float | None


@dataclass(frozen=True)
class PCAResult:
    """Mass-weighted PCA; ``coordinates`` are the retained PC coordinates."""

    mean: FloatArray
    centered: FloatArray
    covariance: FloatArray
    components: FloatArray
    eigenvalues: FloatArray
    coordinates: FloatArray
    projector: FloatArray
    covariance_pinv: FloatArray
    numerical_rank: int


@dataclass(frozen=True)
class ScalingResult:
    """Compatibility after matching its scale to the PC distances."""

    scaled_compatibility: FloatArray
    distance_scale: float
    compatibility_scale: float
    compatibility_is_degenerate: bool


def _gene_tuple(genes: Sequence[Gene], n_genes: int | None = None) -> tuple[Gene, ...]:
    names = tuple(genes)
    if n_genes is not None and len(names) != n_genes:
        raise ValueError(f"genes has length {len(names)}, but X has {n_genes} columns.")
    try:
        unique = len(set(names))
    except TypeError as exc:
        raise TypeError("Every gene name must be hashable.") from exc
    if unique != len(names):
        raise ValueError("Gene names must be unique.")
    return names


def _regulation_edges(
    genes: tuple[Gene, ...], regulations: Sequence[Sequence[object]]
) -> tuple[Regulation, ...]:
    """Check regulations; zero signs are dropped, duplicate pairs rejected."""
    known = set(genes)
    edges: list[Regulation] = []
    seen: set[tuple[Gene, Gene]] = set()
    for number, edge in enumerate(regulations):
        if len(edge) != 3:
            raise ValueError(f"Regulation {number} must be (regulator, target, sign).")
        regulator, target, sign = edge
        if sign not in (-1, 0, 1):
            raise ValueError(f"Regulation {number} has sign {sign!r}; use -1, 0 or 1.")
        if sign == 0:
            continue
        try:
            unknown = [g for g in (regulator, target) if g not in known]
        except TypeError as exc:
            raise TypeError("Genes in regulations must be hashable.") from exc
        if unknown:
            raise ValueError(f"Regulation {number} has unknown gene(s): {unknown!r}.")
        if (regulator, target) in seen:
            raise ValueError(
                f"Duplicate regulation for {(regulator, target)!r}; "
                "aggregate duplicate edges first."
            )
        seen.add((regulator, target))
        edges.append((regulator, target, int(sign)))
    return tuple(edges)


def validate_inputs(
    X: ArrayLike, genes: Sequence[Gene], regulations: Sequence[Sequence[object]]
) -> tuple[FloatArray, tuple[Gene, ...], tuple[Regulation, ...]]:
    """Validate expression, gene names and signed regulations."""
    expression = np.asarray(X, dtype=float)
    if expression.ndim != 2:
        raise ValueError("X must be a two-dimensional cell-by-gene array.")
    if expression.shape[0] < 2 or expression.shape[1] < 1:
        raise ValueError("X must have at least two cells and one gene.")
    if not np.all(np.isfinite(expression)):
        raise ValueError("X must contain only finite values.")
    names = _gene_tuple(genes, expression.shape[1])
    return expression, names, _regulation_edges(names, regulations)


def prepare_masses(n_cells: int, m_a: ArrayLike | None = None) -> FloatArray:
    """Return a strictly positive probability vector over cells (uniform by default)."""
    if not isinstance(n_cells, (int, np.integer)) or n_cells < 1:
        raise ValueError("n_cells must be a positive integer.")
    if m_a is None:
        return np.full(n_cells, 1.0 / n_cells)
    masses = np.asarray(m_a, dtype=float)
    if masses.shape != (n_cells,):
        raise ValueError(f"m_a must have shape ({n_cells},).")
    if not np.all(np.isfinite(masses)) or np.any(masses <= 0.0):
        raise ValueError("m_a must contain finite, strictly positive masses.")
    total = float(masses.sum())
    if not np.isclose(total, 1.0, rtol=1e-10, atol=1e-12):
        raise ValueError(f"m_a must sum to one; received {total:.16g}.")
    return masses / total


def weighted_pca(
    X: ArrayLike,
    masses: ArrayLike,
    k: int,
    *,
    center: bool = True,
    eigenvalue_tolerance: float | None = None,
) -> PCAResult:
    """Mass-weighted rank-``k`` PCA.

    With ``center=False`` the mean is not removed: ``covariance`` is the raw
    second moment, and the retained subspace, distances and plan all change.
    """
    expression = np.asarray(X, dtype=float)
    if expression.ndim != 2 or not np.all(np.isfinite(expression)):
        raise ValueError("X must be a finite two-dimensional array.")
    n_cells, n_genes = expression.shape
    mass = np.asarray(masses, dtype=float)
    if mass.shape != (n_cells,) or np.any(mass <= 0.0):
        raise ValueError("masses must be a strictly positive vector over cells.")
    if not np.isclose(mass.sum(), 1.0, rtol=1e-10, atol=1e-12):
        raise ValueError("masses must sum to one.")
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool):
        raise TypeError("k must be an integer.")

    mean = mass @ expression if center else np.zeros(n_genes)
    centered = expression - mean
    covariance = (centered * mass[:, None]).T @ centered
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 0.0)
    vectors = vectors[:, order]

    if eigenvalue_tolerance is None:
        tolerance = np.finfo(float).eps * max(n_cells, n_genes) * max(values[0], 1.0)
    else:
        tolerance = float(eigenvalue_tolerance)
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("eigenvalue_tolerance must be finite and nonnegative.")
    rank = int(np.count_nonzero(values > tolerance))
    if not 1 <= k <= rank:
        raise ValueError(f"k must satisfy 1 <= k <= numerical rank {rank}; got {k}.")

    eigenvalues = values[:k]
    components = vectors[:, :k]
    return PCAResult(
        mean=mean,
        centered=centered,
        covariance=covariance,
        components=components,
        eigenvalues=eigenvalues,
        coordinates=centered @ components,
        projector=components @ components.T,
        covariance_pinv=(components / eigenvalues) @ components.T,
        numerical_rank=rank,
    )


def _edge_weight(weights: WeightInput, edge: tuple[Gene, Gene], index: tuple[int, int],
                 n_genes: int, name: str) -> float:
    if weights is None:
        value = 1.0
    elif np.isscalar(weights):
        value = float(weights)  # type: ignore[arg-type]
    elif isinstance(weights, Mapping):
        value = float(weights.get(edge, 1.0))
    else:
        matrix = np.asarray(weights, dtype=float)
        if matrix.shape != (n_genes, n_genes):
            raise ValueError(
                f"{name} must have shape ({n_genes}, {n_genes}), regulator by target."
            )
        value = float(matrix[index])
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{name}{list(edge)!r} must be finite and nonnegative.")
    return value


def build_regulation_matrix(
    genes: Sequence[Gene],
    regulations: Sequence[Sequence[object]],
    *,
    u_ij: WeightInput = None,
    d_ij: WeightInput = None,
) -> FloatArray:
    """Signed regulation matrix ``G`` (response by predictor).

    ``u_ij`` weights activating edges and ``d_ij`` repressing ones. Each is a
    scalar, a mapping keyed by ``(regulator, target)`` or a regulator-by-target
    matrix; missing mapping entries default to 1.
    """
    names = _gene_tuple(genes)
    position = {gene: i for i, gene in enumerate(names)}
    G = np.zeros((len(names), len(names)))
    for regulator, target, sign in _regulation_edges(names, regulations):
        i, j = position[regulator], position[target]
        weights, label = (u_ij, "u_ij") if sign == 1 else (d_ij, "d_ij")
        G[j, i] = sign * _edge_weight(
            weights, (regulator, target), (i, j), len(names), label
        )
    return G


def squared_pc_distances(coordinates: ArrayLike) -> FloatArray:
    """Squared Euclidean distances ``D`` between PC coordinates."""
    z = np.asarray(coordinates, dtype=float)
    if z.ndim != 2 or not np.all(np.isfinite(z)):
        raise ValueError("coordinates must be a finite two-dimensional array.")
    norms = np.einsum("ij,ij->i", z, z)
    D = np.maximum(norms[:, None] + norms[None, :] - 2.0 * z @ z.T, 0.0)
    np.fill_diagonal(D, 0.0)
    return D


def resolve_regulatory_centre(
    mean: ArrayLike, centering: str | ArrayLike = "mean"
) -> FloatArray:
    """Point the regulatory field is expanded about: ``"mean"``, ``"origin"`` or a vector."""
    mean_vector = np.asarray(mean, dtype=float)
    if isinstance(centering, str):
        if centering == "mean":
            return mean_vector.copy()
        if centering == "origin":
            return np.zeros_like(mean_vector)
        raise ValueError(
            f"centering must be 'mean', 'origin' or a vector; got {centering!r}."
        )
    centre = np.asarray(centering, dtype=float)
    if centre.shape != mean_vector.shape:
        raise ValueError(f"centering vector must have shape {mean_vector.shape}.")
    if not np.all(np.isfinite(centre)):
        raise ValueError("centering vector must be finite.")
    return centre


def regulatory_whitening(
    pca: PCAResult, centre: ArrayLike, *, whiten: str = "centre"
) -> FloatArray:
    """Whitening matrix ``W`` of the regulatory field, within the retained PCs.

    ``"centre"``: ``U (U^T M_c U)^+ U^T`` with ``M_c = Sigma + (mean - c)(mean - c)^T``
    the second moment about the centre; this is ``Sigma^+`` when ``c`` is the mean.
    ``"mean"``: ``Sigma^+`` whatever the centre (for comparison only).
    ``"identity"``: the projector ``U U^T``.
    """
    U = pca.components
    if whiten == "mean":
        return pca.covariance_pinv
    if whiten == "identity":
        return pca.projector
    if whiten != "centre":
        raise ValueError(
            f"whiten must be 'centre', 'mean' or 'identity'; got {whiten!r}."
        )
    q = U.T @ (pca.mean - np.asarray(centre, dtype=float))
    return U @ np.linalg.pinv(np.diag(pca.eigenvalues) + np.outer(q, q)) @ U.T


def regulatory_compatibility(
    pca: PCAResult,
    regulation_matrix: ArrayLike,
    *,
    centering: str | ArrayLike = "mean",
    whiten: str = "centre",
) -> FloatArray:
    """Compatibility ``B_G`` of every ordered transition ``a -> b`` with ``G``.

    The regulatory field is ``f_a = G W (x_a - c)``; entry ``(a, b)`` is
    ``<f_a, P(x_b - x_a)>``, with ``P`` the projector onto the retained PCs.
    Only the field depends on the centre ``c``. The diagonal is zero.
    """
    G = np.asarray(regulation_matrix, dtype=float)
    n_genes = pca.centered.shape[1]
    if G.shape != (n_genes, n_genes) or not np.all(np.isfinite(G)):
        raise ValueError(f"regulation_matrix must be a finite ({n_genes}, {n_genes}) array.")
    centre = resolve_regulatory_centre(pca.mean, centering)
    W = regulatory_whitening(pca, centre, whiten=whiten)
    states = pca.centered + (pca.mean - centre)  # x_a - c
    projected = pca.coordinates @ pca.components.T
    compatibility = (states @ W @ G.T) @ projected.T
    compatibility -= np.diag(compatibility)[:, None]
    np.fill_diagonal(compatibility, 0.0)
    return compatibility


def match_compatibility_scale(
    squared_distances: ArrayLike,
    compatibility: ArrayLike,
    *,
    delta: float = 1e-30,
    warn: bool = True,
) -> ScalingResult:
    """Scale compatibility to the standard deviation of the positive distances."""
    D = np.asarray(squared_distances, dtype=float)
    S = np.asarray(compatibility, dtype=float)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError("squared_distances must be a square matrix.")
    if S.shape != D.shape:
        raise ValueError("compatibility and squared_distances must have equal shape.")
    if not np.all(np.isfinite(D)) or np.any(D < 0.0):
        raise ValueError("squared_distances must be finite and nonnegative.")
    if not np.all(np.isfinite(S)):
        raise ValueError("compatibility must be finite.")
    if not np.isfinite(delta) or delta <= 0.0:
        raise ValueError("delta must be finite and strictly positive.")
    positive = D[D > 0.0]
    if positive.size == 0:
        raise ValueError("At least one positive pairwise distance is required.")
    distance_scale = float(np.std(positive))
    compatibility_scale = float(np.std(S[~np.eye(D.shape[0], dtype=bool)]))
    degenerate = compatibility_scale <= delta
    if degenerate and warn:
        warnings.warn(
            "Compatibility has numerically zero off-diagonal standard deviation "
            "in the selected PC subspace.",
            RuntimeWarning,
            stacklevel=2,
        )
    return ScalingResult(
        scaled_compatibility=distance_scale / max(compatibility_scale, delta) * S,
        distance_scale=distance_scale,
        compatibility_scale=compatibility_scale,
        compatibility_is_degenerate=degenerate,
    )


def form_effective_cost(
    squared_distances: ArrayLike,
    scaled_compatibility: ArrayLike,
    alpha: float,
    *,
    rho: float | None = None,
) -> FloatArray:
    """``C = D - alpha * scaled compatibility``, with diagonal ``rho`` if given."""
    D = np.asarray(squared_distances, dtype=float)
    S = np.asarray(scaled_compatibility, dtype=float)
    if D.ndim != 2 or D.shape[0] != D.shape[1] or S.shape != D.shape:
        raise ValueError("squared_distances and scaled_compatibility must be equal squares.")
    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha < 0.0:
        raise ValueError("alpha must be finite and nonnegative.")
    C = D - alpha * S
    if rho is not None:
        if not np.isfinite(rho) or rho < 0.0:
            raise ValueError("rho must be finite and nonnegative when supplied.")
        np.fill_diagonal(C, float(rho))
    return C
