# Numerical and Optimisation Methods in Python

Core numerical methods written from scratch and compared with the theory behind them.
NumPy handles arrays and basic arithmetic; none of the methods call `numpy.linalg`. SciPy supplies sparse storage,
sparse LU for the shifted eigenvalue systems, and Bessel functions for the exact fibre modes.

## What's included

| Area | Methods |
|---|---|
| Linear systems | Gaussian elimination with and without partial pivoting |
| QR factorisation | Classical Gram-Schmidt, modified Gram-Schmidt, Householder |
| Poisson equation | Jacobi, Gauss-Seidel, SOR, conjugate gradients |
| Finite elements | P1, P2 and curved (isoparametric) P2 triangles: meshing, quadrature, assembly |
| Eigenvalues | FEAST contour-integral solver, block inverse iteration, Jacobi rotations |
| Optimisation | Gradient descent, Nesterov, BFGS, Newton |
| Probability | SGD noise floor, Monte Carlo integration, rounding-error model |

## Run it

```bash
pip install -r requirements.txt
python -m pytest         # check the methods
python experiments.py    # about a minute; writes results.json and figures/
python fibre.py          # a few minutes; finite elements and fibre modes
```

## Results

**Optical fibre modes.** Guided modes of a step-index fibre (V = 5), checked against the exact Bessel-function solution. Quadratic elements with straight edges only reach order 2, because the round core becomes a polygon. Curving the edges restores order 4 and cuts the error 98-fold on the finest mesh.

![Fibre modes](figures/fig_fibre.png)

**FEAST eigensolver.** The measured error reduction per iteration matches the theoretical filter:

| Quadrature points | Iterations | Predicted factor | Measured factor |
|---|---|---|---|
| 4 | 22 | 0.3075 | 0.3121 |
| 8 | 10 | 0.0733 | 0.0761 |
| 16 | 5 | 0.0037 | 0.0040 |

**QR stability.** Orthogonality loss grows with slope 2.08 (classical) and 0.97 (modified) in the condition number, close to the theoretical 2 and 1. Householder stays near machine precision.

![QR](figures/fig_qr.png)

**Poisson solvers.** On a 127 x 127 grid, to a relative residual of 1e-8:

| Jacobi | Gauss-Seidel | SOR | CG |
|---|---|---|---|
| 60,503 | 30,827 | 528 | 182 |

![Poisson](figures/fig_poisson.png)

**Optimisation.** Iterations on regularised logistic regression: gradient descent 1391, Nesterov 197, BFGS 112, Newton 6.

![Optimisation](figures/fig_opt.png)

**Rounding error.** A random model of rounding predicts the error of single-precision sums to within 16%, with no fitted constants.

![Rounding](figures/fig_round.png)

## Files

- `numerics.py`: linear algebra, iterative solvers and optimisers
- `fem.py`: finite elements
- `eigen.py`: eigensolvers
- `fibre.py`: Poisson convergence test and fibre modes
- `experiments.py`: runs every experiment (fixed random seeds)
- `test_numerics.py`, `test_fem.py`: tests against known answers
- `results.json`, `results_fem.json`: raw numbers from the last run
