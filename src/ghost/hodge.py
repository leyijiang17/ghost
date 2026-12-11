"""Hodge decomposition of the log-odds flow of a plan, and its reachability graph."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .sinkhorn import SinkhornResult

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class HodgeResult:
    """Log-odds ``L = grad(phi) + Z`` on the complete graph, with ``div Z = 0``.

    ``dual_potential`` is ``phi`` recomputed from the dual potentials; it
    equals ``potential`` up to solver tolerance.
    """

    potential: FloatArray
    log_odds: FloatArray
    gradient: FloatArray
    divergence_free: FloatArray
    dual_potential: FloatArray


@dataclass(frozen=True)
class ReachabilityResult:
    """Strongly connected components of the oriented graph and their terminal classes.

    ``terminals`` lists the sink components. ``classes[c]`` is the set of
    terminals reachable from class ``c``; ``point_class`` gives each point's class.
    """

    adjacency: csr_matrix
    tolerance: float
    point_scc: NDArray[np.int_]
    terminals: NDArray[np.int_]
    classes: tuple[tuple[int, ...], ...]
    point_class: NDArray[np.int_]
    quotient_edges: tuple[tuple[int, int], ...]


def complete_graph_hodge(
    transport: SinkhornResult, masses: ArrayLike, cost: ArrayLike
) -> HodgeResult:
    """Hodge split of the log-odds on the unweighted complete graph.

    With kernel ``K = P / m`` the log-odds are ``L_ij = log K_ij - log K_ji``,
    the mean-zero potential is ``phi_i = mean_j L_ij`` and
    ``(grad phi)_ij = phi_i - phi_j``. For an open system pass the augmented
    ``transport``, ``masses`` and ``cost``; nirvana is then a vertex.
    """
    m = np.asarray(masses, dtype=float)
    C = np.asarray(cost, dtype=float)
    M = m.size
    if transport.log_plan.shape != (M, M) or C.shape != (M, M):
        raise ValueError("transport, masses and cost must refer to the same states.")
    log_kernel = transport.log_plan - np.log(m)[:, None]
    log_odds = log_kernel - log_kernel.T
    phi = log_odds.sum(axis=1) / M
    phi -= phi.mean()
    gradient = phi[:, None] - phi[None, :]
    dual = (
        transport.log_u - transport.log_v - np.log(m)
        - (C - C.T).sum(axis=1) / (transport.epsilon * M)
    )
    return HodgeResult(
        potential=phi,
        log_odds=log_odds,
        gradient=gradient,
        divergence_free=log_odds - gradient,
        dual_potential=dual - dual.mean(),
    )


def reachability_graph(
    log_plan: ArrayLike,
    potential: ArrayLike,
    *,
    top_k: int,
    tolerance_fraction: float = 0.01,
) -> ReachabilityResult:
    """Terminal reachability of the cells under descending potential.

    Each cell keeps its ``top_k`` largest symmetrised-traffic partners; the
    union gives an undirected support. A pair ``i, j`` is oriented ``i -> j``
    when ``potential[j] <= potential[i] + tol``, with ``tol`` the fraction
    ``tolerance_fraction`` of the potential range (both ways within ``tol``).
    Points are grouped by strongly connected component, then by the set of
    sink components they can reach. Pass cells only, not nirvana.
    Both ``top_k`` and ``tolerance_fraction`` change the result: check the
    sensitivity.
    """
    log_plan = np.asarray(log_plan, dtype=float)
    potential = np.asarray(potential, dtype=float)
    n = potential.size
    if log_plan.shape != (n, n):
        raise ValueError("log_plan must be square over the points of potential.")
    if not 1 <= top_k < n:
        raise ValueError("top_k must lie between 1 and n - 1.")
    if tolerance_fraction < 0:
        raise ValueError("tolerance_fraction must be nonnegative.")

    log_traffic = np.logaddexp(log_plan, log_plan.T) - np.log(2.0)
    np.fill_diagonal(log_traffic, -np.inf)
    partners = np.argsort(-log_traffic, axis=1, kind="stable")[:, :top_k]
    support = np.zeros((n, n), dtype=bool)
    support[np.arange(n)[:, None], partners] = True
    support |= support.T
    source, target = np.nonzero(support)
    tolerance = float(tolerance_fraction * np.ptp(potential))
    keep = potential[target] <= potential[source] + tolerance
    source, target = source[keep], target[keep]
    adjacency = csr_matrix(
        (np.ones(source.size, dtype=np.int8), (source, target)), shape=(n, n)
    )

    n_scc, point_scc = connected_components(adjacency, directed=True, connection="strong")
    from_scc, to_scc = point_scc[source], point_scc[target]
    between = from_scc != to_scc
    pairs = {(int(s), int(t)) for s, t in zip(from_scc[between], to_scc[between])}
    successors: list[list[int]] = [[] for _ in range(n_scc)]
    indegree = np.zeros(n_scc, dtype=int)
    for s, t in pairs:
        successors[s].append(t)
        indegree[t] += 1

    order: list[int] = []
    queue = deque(int(c) for c in np.flatnonzero(indegree == 0))
    while queue:
        c = queue.popleft()
        order.append(c)
        for t in successors[c]:
            indegree[t] -= 1
            if indegree[t] == 0:
                queue.append(t)

    terminals = np.array([c for c in range(n_scc) if not successors[c]], dtype=int)
    reach: list[set[int]] = [set() for _ in range(n_scc)]
    for number, c in enumerate(terminals):
        reach[c].add(number)
    for c in reversed(order):
        for t in successors[c]:
            reach[c] |= reach[t]
    signatures = [tuple(sorted(r)) for r in reach]
    classes = tuple(sorted(set(signatures), key=lambda s: (-len(s), s)))
    class_id = {s: i for i, s in enumerate(classes)}
    scc_class = np.array([class_id[s] for s in signatures])
    quotient = sorted(
        {(int(scc_class[s]), int(scc_class[t])) for s, t in pairs if scc_class[s] != scc_class[t]}
    )
    return ReachabilityResult(
        adjacency=adjacency,
        tolerance=tolerance,
        point_scc=point_scc,
        terminals=terminals,
        classes=classes,
        point_class=scc_class[point_scc],
        quotient_edges=tuple(quotient),
    )
