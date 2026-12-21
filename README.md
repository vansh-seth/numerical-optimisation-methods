# Numerical and Optimisation Methods in Python

Core numerical methods written from scratch and compared with the theory behind them.
NumPy is used for arrays and basic arithmetic only: `numerics.py` never calls `numpy.linalg`.

## What's included

| Area | Methods |
|---|---|
| Linear systems | Gaussian elimination with and without partial pivoting |
| QR factorisation | Classical Gram-Schmidt, modified Gram-Schmidt, Householder |
| Poisson equation | Jacobi, Gauss-Seidel, SOR, conjugate gradients |
| Optimisation | Gradient descent, Nesterov, BFGS, Newton |
| Probability | SGD noise floor, Monte Carlo integration, rounding-error model |

## Run it

```bash
pip install -r requirements.txt
python -m pytest         # check the methods
python experiments.py    # about a minute; writes results.json and figures/
```

## Results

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

- `numerics.py`: the methods
- `experiments.py`: runs every experiment (fixed random seeds)
- `test_numerics.py`: tests against known answers
- `results.json`: raw numbers from the last run
