"""Eigensolvers for A u = lambda M u, A and M symmetric, M positive definite.

The sparse LU factorisation of shifted matrices is SciPy's; everything else,
including the small dense eigenproblem, is implemented here.
"""
import numpy as np
from scipy.sparse.linalg import splu


def cholesky(A):
    n = len(A); L = np.zeros((n, n))
    for j in range(n):
        L[j, j] = np.sqrt(A[j, j] - L[j, :j] @ L[j, :j])
        L[j+1:, j] = (A[j+1:, j] - L[j+1:, :j] @ L[j, :j]) / L[j, j]
    return L


def fsub(L, B):
    X = np.zeros_like(B)
    for i in range(len(L)):
        X[i] = (B[i] - L[i, :i] @ X[:i]) / L[i, i]
    return X


def jacobi_eig(A, tol=1e-15, sweeps=50):
    """Cyclic Jacobi rotations for a small dense symmetric matrix."""
    A = A.copy(); n = len(A); V = np.eye(n)
    for _ in range(sweeps):
        if np.sqrt((np.tril(A, -1)**2).sum()) <= tol * np.sqrt((A**2).sum()):
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if A[p, q] == 0: continue
                th = (A[q, q] - A[p, p]) / (2*A[p, q])
                t = (1. if th >= 0 else -1.) / (abs(th) + np.sqrt(th*th + 1))
                c = 1/np.sqrt(t*t + 1); G = np.array([[c, t*c], [-t*c, c]])
                A[:, [p, q]] = A[:, [p, q]] @ G; A[[p, q]] = G.T @ A[[p, q]]
                V[:, [p, q]] = V[:, [p, q]] @ G
    o = np.argsort(np.diag(A)); return np.diag(A)[o], V[:, o]


def rayleigh_ritz(A, M, Q):
    """Ritz pairs of the pencil on span(Q), with M-orthonormal vectors."""
    Q = Q / np.sqrt((Q * (M @ Q)).sum(0))
    m, W = jacobi_eig(Q.T @ (M @ Q)); W = W[:, m > 1e-13*m[-1]]
    Q = Q @ W; Q = Q / np.sqrt((Q * (M @ Q)).sum(0))
    L = cholesky(Q.T @ (M @ Q)); H = Q.T @ (A @ Q)
    C = fsub(L, fsub(L, H).T); lam, Y = jacobi_eig((C + C.T)/2)
    Z = np.zeros_like(Y)                       # solve L^T Z = Y
    for i in range(len(L) - 1, -1, -1):
        Z[i] = (Y[i] - L[i+1:, i] @ Z[i+1:]) / L[i, i]
    return lam, Q @ Z


def residual(A, M, lam, X):
    R = A @ X - (M @ X)*lam
    return (np.sqrt((R**2).sum(0)) / np.sqrt(((A @ X)**2).sum(0))).max()


def inverse_iteration(A, M, want, block, tol=1e-10, maxit=500, seed=0):
    """Block inverse iteration with shift zero for the `want` smallest eigenvalues."""
    lu = splu(A.tocsc()); X = np.random.default_rng(seed).standard_normal((A.shape[0], block)); hist = []
    while len(hist) < maxit:
        lam, X = rayleigh_ritz(A, M, lu.solve(M @ X))
        hist.append(residual(A, M, lam[:want], X[:, :want]))
        if hist[-1] <= tol: break
    return lam[:want], X[:, :want], hist


def feast(A, M, centre, radius, block, nq=8, tol=1e-10, maxit=50, seed=0):
    """Eigenvalues inside a circle, by filtered subspace iteration (FEAST).

    The trapezoidal rule with nq (even) points on the circle turns the contour
    integral of the resolvent into the rational filter 1/(1 + z^nq). For real
    symmetric pencils the lower half of the points follows by conjugation.
    """
    th = np.pi*(2*np.arange(nq//2) + 1)/nq; z = radius*np.exp(1j*th)
    lus = [splu((((centre + s)*M) - A).tocsc().astype(complex)) for s in z]
    X = np.random.default_rng(seed).standard_normal((A.shape[0], block)); hist = []
    while len(hist) < maxit:
        B = (M @ X).astype(complex)
        Y = sum((s*lu.solve(B)).real for s, lu in zip(z, lus)) * 2/nq
        lam, X = rayleigh_ritz(A, M, Y)
        k = abs(lam - centre) < radius
        hist.append(residual(A, M, lam[k], X[:, k]) if k.any() else np.inf)
        if hist[-1] <= tol: break
    return lam[k], X[:, k], hist
