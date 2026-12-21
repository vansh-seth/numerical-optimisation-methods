"""Checks the from-scratch methods against known answers. Run: python -m pytest"""
import numpy as np
import pytest
import numerics as N

rng = np.random.default_rng(0)


def test_lu_matches_numpy():
    A = rng.standard_normal((40, 40)); b = rng.standard_normal(40)
    assert np.allclose(N.lu_solve(A, b), np.linalg.solve(A, b))


def test_pivoting_handles_zero_pivot():
    A = np.array([[0., 1.], [1., 0.]])
    assert np.allclose(N.lu_solve(A, np.array([2., 3.])), [3., 2.])


@pytest.mark.parametrize("qr", [N.cgs, N.mgs, N.householder])
def test_qr(qr):
    A = rng.standard_normal((30, 10)); Q, R = qr(A)
    assert np.allclose(Q @ R, A)
    assert np.allclose(Q.T @ Q, np.eye(10))
    assert np.allclose(R, np.triu(R))


def test_poisson_solvers_agree():
    n = 15; F = rng.standard_normal((n, n)); tol = 1e-11
    w = 2 / (1 + np.sin(np.pi / (n + 1)))
    ref = N.cg(N.lap, F, tol)[0]
    assert np.allclose(N.lap(ref), F)
    for U in (N.jacobi(F, tol)[0], N.sor(F, 1.0, tol)[0], N.sor(F, w, tol)[0]):
        assert np.allclose(U, ref)


def test_optimisers_on_quadratic():
    A = np.diag([1., 4., 10.]); b = np.array([1., 2., 3.]); x = np.zeros(3); sol = b / np.diag(A)
    f = lambda z: z @ A @ z / 2 - b @ z
    g = lambda z: A @ z - b
    for out in (N.gd(g, x, 0.1, 1e-7, 5000), N.nesterov(g, x, 10., 1., 1e-7, 5000),
                N.bfgs(f, g, x, 1e-7), N.newton(f, g, lambda z: A, x, 1e-7)):
        assert np.allclose(out[0], sol, atol=1e-6)
