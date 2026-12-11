# GHOST

**G**ene-regulation and **H**omeostasis in **O**ptimal **S**ingle-cell **T**ransport.

GHOST infers cell dynamics of a population of cells in homeostasis from a single snapshot of gene expression. It solves an entropic optimal transport problem with equal marginals, with a cost that rewards transitions agreeing with a signed gene-regulatory network. From the optimal plan it reads off the transition kernel, the gene-gene operator $\hat A$ and an a-posteriori sign check of every regulation.
Optionally, a *nirvana* state models birth and death, and a Hodge decomposition splits the
resulting flow into a potential and a divergence-free part.

The package takes arrays and returns arrays. It loads no data and draws no plots.

## Install

```bash
pip install ghost-ot
```

The import name is `ghost`. GHOST needs NumPy, SciPy and [POT](https://pythonot.github.io).

```{toctree}
:hidden:

notation
examples/index
api
citation
```
