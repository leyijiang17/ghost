"""Essential checks: the identities that tie cost, plan, operator and flow together."""

import subprocess
import sys

import numpy as np
import pytest

import ghost

GENES = ["x", "y"]
REGULATIONS = [("x", "y", 1), ("y", "x", -1)]


@pytest.fixture(scope="module")
def circle():
    rng = np.random.default_rng(0)
    theta = rng.uniform(0, 2 * np.pi, 60)
    X = np.c_[np.cos(theta), np.sin(theta)] + 0.05 * rng.normal(size=(60, 2))
    return X, ghost.ghost(X, GENES, REGULATIONS, k=2, alpha=0.5, epsilon=0.1, rho=0.2)


def test_import_loads_no_plotting():
    code = "import sys, ghost; assert 'matplotlib' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_sinkhorn_plan_and_potentials():
    rng = np.random.default_rng(1)
    z = 0.4 * rng.normal(size=(30, 2))
    C = ((z[:, None] - z[None]) ** 2).sum(-1)
    m = rng.dirichlet(np.ones(30) * 5)
    t = ghost.solve_entropic_ot(C, m, 0.5)
    assert t.converged
    assert np.allclose(t.plan.sum(0), m, atol=1e-8)
    assert np.allclose(t.plan.sum(1), m, atol=1e-8)
    assert np.allclose(t.plan, np.exp(t.log_u[:, None] + t.log_v[None] - C / 0.5))


def test_circle_flows_counter_clockwise_and_respects_signs(circle):
    _, res = circle
    assert res.transport.converged
    assert np.allclose(res.dynamics.kernel.sum(1), 1.0)
    # angles live in the PC plane, so their sign follows the basis orientation
    assert res.angular.mean_step * np.linalg.det(res.pca.components) > 0
    assert res.sign_check.fraction == 1.0


def test_cost_compatibility_is_operator_inner_product(circle):
    """<B_G, P> = sum_ji G_ji A_hat_ji for any plan P."""
    _, res = circle
    rng = np.random.default_rng(2)
    P = rng.random(res.transport.plan.shape)
    P /= P.sum()
    compat = ghost.regulatory_compatibility(res.pca, res.regulation_matrix)
    A_hat = ghost.reconstruct_operator(P, res.pca).A_hat
    assert np.isclose(np.sum(compat * P), np.sum(res.regulation_matrix * A_hat))


def test_self_transport_is_mass_based():
    P = np.array([[0.3, 0.2], [0.2, 0.3]])  # every row's argmax is the diagonal
    out = ghost.transition_dynamics(P, np.eye(2))
    assert np.isclose(out.self_transport, 0.6)


@pytest.mark.parametrize(
    "regulations",
    [[("x", "y", 1), ("x", "y", -1)], [("x", "z", 1)], [("x", "y", 2)]],
)
def test_invalid_regulations_are_rejected(regulations):
    X = np.random.default_rng(0).normal(size=(10, 2))
    with pytest.raises(ValueError):
        ghost.ghost(X, GENES, regulations, k=2, alpha=0.1, epsilon=0.5)


def test_nirvana_balances_births_and_deaths_and_shifts_costs(circle):
    _, res = circle
    a = ghost.solve_open_ot(
        res.effective_cost, res.masses, 0.1,
        nirvana_mass=0.1, birth_death_cost=0.3, nirvana_stay_cost=1.0,
    )
    b = ghost.solve_open_ot(  # same stay_cost - 2 * birth_death_cost
        res.effective_cost, res.masses, 0.1,
        nirvana_mass=0.1, birth_death_cost=0.8, nirvana_stay_cost=2.0,
    )
    P, m = a.transport.plan, a.masses
    assert np.allclose(P.sum(0), m, atol=1e-8) and np.allclose(P.sum(1), m, atol=1e-8)
    assert np.isclose(m[1:] @ a.birth, m[1:] @ a.death, atol=1e-8)
    assert np.allclose(a.kernel.sum(1), 1.0)
    assert np.allclose(a.transport.plan, b.transport.plan, atol=1e-7)


def test_hodge_split_is_exact_and_matches_dual_formula(circle):
    _, res = circle
    open_ = ghost.solve_open_ot(
        res.effective_cost, res.masses, 0.1,
        nirvana_mass=0.1, birth_death_cost=0.3, nirvana_stay_cost=1.0,
    )
    h = ghost.complete_graph_hodge(open_.transport, open_.masses, open_.cost)
    assert np.allclose(h.gradient + h.divergence_free, h.log_odds)
    assert np.allclose(h.log_odds, -h.log_odds.T)
    assert np.allclose(h.divergence_free.sum(1), 0.0, atol=1e-8)
    assert np.allclose(h.potential, h.dual_potential, atol=1e-7)


def test_reachability_finds_the_two_terminals_of_a_fork():
    # trunk 0-1-2 splits into branches 3-4 and 5-6; potential falls downstream
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5), (5, 6)]
    log_plan = np.full((7, 7), -20.0)
    for i, j in edges:
        log_plan[i, j] = log_plan[j, i] = 0.0
    potential = np.array([6.0, 5.0, 4.0, 2.0, 0.0, 2.0, 0.0])
    g = ghost.reachability_graph(log_plan, potential, top_k=3, tolerance_fraction=0.0)
    assert len(g.terminals) == 2
    assert len(g.classes) == 3  # trunk, and one class per branch
    assert g.point_class[0] == g.point_class[1] == g.point_class[2]
    assert g.point_class[3] == g.point_class[4] != g.point_class[5] == g.point_class[6]
