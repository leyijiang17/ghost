# Notation

$N$ is the number of cells, $n$ the number of genes and $k$ the number of retained principal
components (PCs). A regulation is a triple `(regulator, target, sign)` with sign $+1$ for activation
and $-1$ for repression.

## Symbols

| Symbol             | Meaning                                                                                                                                           | In code                                 |
| :----------------- | :------------------------------------------------------------------------------------------------------------------------------------------------ | :-------------------------------------- |
| $X$              | expression matrix, $N \times n$                                                                                                                 | `X`                                   |
| $m_a$            | mass of cell $a$; the masses sum to one                                                                                                         | `masses`, argument `m_a`            |
| $z_a$            | PC coordinates of cell $a$                                                                                                                      | `pca.coordinates`                     |
| $U$, $\Lambda$ | retained PCs and their eigenvalues                                                                                                                | `pca.components`, `pca.eigenvalues` |
| $G$              | signed regulation matrix, $n \times n$, response by predictor: $G_{ji}$ is the signed weight of the edge from regulator $i$ to target $j$ | `regulation_matrix`                   |
| $B_G$            | compatibility of every transition $a \to b$ with $G$, $N \times N$                                                                          | `compatibility`                       |
| $D$              | squared distances between PC coordinates                                                                                                          | `squared_distances`                   |
| $C$              | effective cost, $C = D - \alpha \tilde B_G$ with diagonal $\rho$, where $\tilde B_G$ is $B_G$ rescaled to the spread of $D$             | `effective_cost`                      |
| $\alpha$         | weight of the regulation in the cost                                                                                                              | `alpha`                               |
| $\rho$           | self-transport penalty, the diagonal of the cost                                                                                                  | `rho`                                 |
| $\varepsilon$    | entropic regularisation                                                                                                                           | `epsilon`                             |
| $P$              | optimal plan                                                                                                                                      | `transport.plan`                      |
| $K$              | kernel, the plan with its rows normalised                                                                                                         | `dynamics.kernel`                     |
| $M$              | cross moment, $M = \sum_{a,b} P_{ab}\,(z_b - z_a)\,z_a^\top$                                                                                    | `operator.cross_moment`               |
| $\hat A$         | operator lifted to gene space, $\hat A = U M \Lambda^{-1} U^\top$, response by predictor                                                        | `operator.A_hat`                      |

The sign check asks whether $r\,\hat A_{ji} > 0$ for every regulation $(i, j, r)$.

## Nirvana

| Symbol                    | Meaning                                                             | In code               |
| :------------------------ | :------------------------------------------------------------------ | :-------------------- |
| $m_\dagger$             | mass of the nirvana state; the cells carry $(1 - m_\dagger)\,m_a$ | `nirvana_mass`      |
| $c_\dagger$             | cost between nirvana and any cell                                   | `birth_death_cost`  |
| $c_{\dagger\dagger}$    | cost of nirvana to itself                                           | `nirvana_stay_cost` |
| $\beta_a$, $\delta_a$ | birth and death probability of cell $a$                           | `birth`, `death`  |

## Hodge decomposition

| Symbol         | Meaning                                              | In code             |
| :------------- | :--------------------------------------------------- | :------------------ |
| $L$          | log-odds, $L_{ab} = \log K_{ab} - \log K_{ba}$     | `log_odds`        |
| $\phi$       | potential, $\phi_a = \operatorname{mean}_b L_{ab}$ | `potential`       |
| $\nabla\phi$ | gradient, $(\nabla\phi)_{ab} = \phi_a - \phi_b$    | `gradient`        |
| $Z$          | divergence-free part, $L = \nabla\phi + Z$         | `divergence_free` |

## Pipeline

[`ghost.ghost`](api.rst) runs steps 1 to 6 for a closed system. The notebook
[step by step](examples/step_by_step.ipynb) calls them one at a time.

```{figure} figures/pipeline.svg
:alt: Data flow of GHOST, with the functions coloured by role
:width: 100%
:align: center

Data flow of GHOST. 
```

| Step | Functions                                                                                  | Produces                              |
| :--- | :----------------------------------------------------------------------------------------- | :------------------------------------ |
| 1    | `validate_inputs`, `prepare_masses`                                                    | checked inputs, $m_a$               |
| 2    | `weighted_pca`                                                                           | $z_a$, $U$, $\Lambda$           |
| 3    | `build_regulation_matrix`, `resolve_regulatory_centre`, `regulatory_compatibility`   | $G$, $B_G$                        |
| 4    | `squared_pc_distances`, `match_compatibility_scale`, `form_effective_cost`           | $D$, $C$                          |
| 5    | `solve_entropic_ot`, or `solve_open_ot` with nirvana                                   | $P$                                 |
| 6    | `transition_dynamics`, `reconstruct_operator`, `check_signs`, `angular_diagnostic` | $K$, $\hat A$, sign check         |
| 7    | `complete_graph_hodge`, `reachability_graph`                                           | $\phi$, $Z$, reachability classes |
