"""Checks the finite element code and eigensolvers. Run: python -m pytest"""
import numpy as np
import pytest
import eigen, fem, fibre


@pytest.mark.parametrize("p2", [False, True])
def test_patch(p2):
    """Mass sums to the area; stiffness is exact for u = x (energy 1)."""
    X, T = fem.square_mesh(4)
    if p2: X, T = fem.to_p2(X, T)
    A, M = fem.assemble(X, T); one = np.ones(len(X)); x = X[:, 0]
    assert np.isclose(one @ (M @ one), 1) and np.isclose(x @ (A @ x), 1)
    assert np.allclose(A @ one, 0)


def test_curved_elements_improve_disk_area():
    P, T = fem.disk_mesh(4, 0.25); area = {}
    for r in ((), (1.,)):
        X, Q = fem.to_p2(P, T, r); M = fem.assemble(X, Q)[1]; area[r] = abs(M.sum() - np.pi)
    assert area[(1.,)] < area[()] / 50


def test_dense_eigensolver():
    B = np.random.default_rng(0).standard_normal((12, 12)); B = B + B.T
    lam, V = eigen.jacobi_eig(B)
    assert np.allclose(lam, np.linalg.eigvalsh(B)) and np.allclose(B @ V, V*lam)


def test_feast_matches_inverse_iteration_and_theory():
    A, M, *_ = fibre.fibre_system(4, "P2 curved")
    lam = eigen.feast(A, M, 12.3, 9.5, 10)[0]
    assert np.allclose(lam, eigen.inverse_iteration(A, M, 6, 10)[0])
    exact = sorted(sum(([a]*(1 if l == 0 else 2) for a, l, _ in fibre.exact_modes(fibre.V)), []))
    assert np.allclose(lam, exact, rtol=2e-3)
