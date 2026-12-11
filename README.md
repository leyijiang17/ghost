# GHOST

**G**ene-regulation and **H**omeostasis in **O**ptimal **S**ingle-cell **T**ransport.

GHOST infers cell dynamics from a single snapshot of gene expression. It solves an
entropic optimal transport problem between the cells and themselves (homeostasis),
with a cost that rewards transitions agreeing with a signed gene-regulatory network.
From the optimal plan it reads off the transition kernel, the gene-gene operator
`A_hat` and an a-posteriori sign check of every regulation. Optionally, a
*nirvana* state models birth and death, and a Hodge decomposition splits the
resulting flow into a potential and a divergence-free part.

The package takes arrays and returns arrays. It loads no data and draws no plots.

## Install

```bash
pip install ghost-ot
```

The import name is `ghost`. GHOST needs NumPy, SciPy and [POT](https://pythonot.github.io).

## Quickstart

```python
import numpy as np
import ghost

rng = np.random.default_rng(0)
theta = rng.uniform(0, 2 * np.pi, 100)
X = np.c_[np.cos(theta), np.sin(theta)] + 0.05 * rng.normal(size=(100, 2))

res = ghost.ghost(
    X, ["x", "y"], [("x", "y", +1), ("y", "x", -1)],  # x activates y; y represses x
    k=2, alpha=0.5, epsilon=0.05, rho=0.2,
)
print(res.operator.A_hat.round(2))  # y grows with x; x shrinks with y
print(res.sign_check.fraction)      # 1.0: both regulations respected
```

`res.transport.plan` is the plan `P`, `res.dynamics.kernel` the kernel `K` and
`res.operator.A_hat` the lifted operator `A_hat`.

## Examples

| notebook                                       | shows                                                                          |
| ---------------------------------------------- | ------------------------------------------------------------------------------ |
| [`quickstart`](examples/quickstart.ipynb)     | the closed system, on a noisy circle                                           |
| [`step_by_step`](examples/step_by_step.ipynb) | the same run, one function at a time                                           |
| [`nirvana`](examples/nirvana.ipynb)           | birth and death with a nirvana state                                           |
| [`hodge`](examples/hodge.ipynb)               | Hodge potential and terminal reachability, on a pair of pants                  |
| [`cell_cycle`](examples/cell_cycle.ipynb)     | proliferating fibroblasts, from spliced and unspliced counts (downloads 36 MB) |

The examples also need `matplotlib`, `scikit-image` (`hodge`) and `scanpy` (`cell_cycle`): `pip install "ghost-ot[dev]"`.

## Citing

See [`citation.md`](citation.md).

## AI declaration

Claude (Anthropic) assisted with the construction of this package, its tests and its
documentation. The authors reviewed the output and take responsibility for it.

## Licence

MIT. See [`LICENSE`](LICENSE).
