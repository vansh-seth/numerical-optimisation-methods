"""Finite elements on triangles, written from scratch.

Supports P1, P2 and isoparametric (curved) P2 elements. SciPy supplies sparse
matrix storage only; meshes, shape functions, quadrature and assembly are here.
"""
import numpy as np
import scipy.sparse as sp

# 7-point rule on the reference triangle, exact for degree 5
_a, _b = (6 - np.sqrt(15)) / 21, (6 + np.sqrt(15)) / 21
QP = np.array([[1/3, 1/3], [_a, _a], [1-2*_a, _a], [_a, 1-2*_a], [_b, _b], [1-2*_b, _b], [_b, 1-2*_b]])
QW = np.array([9/80] + [(155 - np.sqrt(15)) / 2400] * 3 + [(155 + np.sqrt(15)) / 2400] * 3)


def square_mesh(n):
    """Unit square, n x n cells, each split into two triangles."""
    t = np.linspace(0, 1, n + 1); X, Y = np.meshgrid(t, t, indexing="ij")
    k = np.arange((n + 1)**2).reshape(n + 1, n + 1)
    a, b, c, d = (z.ravel() for z in (k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]))
    return np.c_[X.ravel(), Y.ravel()], np.r_[np.c_[a, b, c], np.c_[a, c, d]]


def disk_mesh(rings, h):
    """Disk of radius rings*h: ring j carries 6j vertices, so circles are mesh lines."""
    pts = [[0., 0.]]; start = [0]
    for j in range(1, rings + 1):
        start.append(len(pts)); th = 2*np.pi*np.arange(6*j)/(6*j)
        pts += [[j*h*np.cos(s), j*h*np.sin(s)] for s in th]
    T = []
    for j in range(1, rings + 1):
        no, ni = 6*j, max(6*(j-1), 1)
        o = lambda i: start[j] + i % no
        q = lambda i: start[j-1] + i % ni
        for s in range(6):
            for i in range(j):
                T.append([q(s*(j-1)+i), o(s*j+i), o(s*j+i+1)])
                if i < j - 1:
                    T.append([q(s*(j-1)+i), o(s*j+i+1), q(s*(j-1)+i+1)])
    return np.array(pts), np.array(T)


def to_p2(P, T, curve_radii=()):
    """Add edge midpoints. Edges whose two ends lie on a circle in curve_radii
    get their midpoint moved onto that circle (isoparametric elements)."""
    E = np.sort(np.r_[T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], axis=1)
    E, inv = np.unique(E, axis=0, return_inverse=True); inv = inv.ravel()
    M = (P[E[:, 0]] + P[E[:, 1]]) / 2; r = np.hypot(*P.T); rm = np.hypot(*M.T)
    for R in curve_radii:
        on = (abs(r[E[:, 0]] - R) < 1e-9) & (abs(r[E[:, 1]] - R) < 1e-9)
        M[on] *= (R / rm[on])[:, None]
    return np.r_[P, M], np.c_[T, len(P) + inv.reshape(3, -1).T]


def shape(k, q):
    """Shape functions and reference gradients at point q (k = nodes per element)."""
    x, y = q; l = np.array([1-x-y, x, y]); dl = np.array([[-1., -1.], [1., 0.], [0., 1.]])
    if k == 3:
        return l, dl
    p = [(0, 1), (1, 2), (2, 0)]
    N = np.r_[l*(2*l-1), [4*l[i]*l[j] for i, j in p]]
    dN = np.r_[(4*l-1)[:, None]*dl, [4*(l[i]*dl[j] + l[j]*dl[i]) for i, j in p]]
    return N, dN


def quad_loop(X, T):
    """Yield N, physical gradients, points and weights at each quadrature point."""
    for q, w in zip(QP, QW):
        N, dN = shape(T.shape[1], q)
        J = np.einsum("eid,ir->edr", X[T], dN)
        det = J[:, 0, 0]*J[:, 1, 1] - J[:, 0, 1]*J[:, 1, 0]
        Ji = np.stack([np.stack([J[:, 1, 1], -J[:, 0, 1]], 1), np.stack([-J[:, 1, 0], J[:, 0, 0]], 1)], 1) / det[:, None, None]
        yield N, np.einsum("ir,erd->eid", dN, Ji), np.einsum("eid,i->ed", X[T], N), w*np.abs(det)


def assemble(X, T, c=0.0):
    """Stiffness plus c-weighted mass matrix, and the mass matrix. c is per element."""
    c = np.broadcast_to(c, len(T)); k = T.shape[1]
    A = np.zeros((len(T), k, k)); M = np.zeros_like(A)
    for N, G, _, w in quad_loop(X, T):
        m = w[:, None, None] * np.outer(N, N)
        M += m; A += w[:, None, None] * np.einsum("eid,ejd->eij", G, G) + c[:, None, None]*m
    I = np.repeat(T, k, 1).ravel(); J = np.tile(T, (1, k)).ravel(); n = len(X)
    return (sp.csr_matrix((A.ravel(), (I, J)), (n, n)), sp.csr_matrix((M.ravel(), (I, J)), (n, n)))


def load(X, T, f):
    b = np.zeros(len(X))
    for N, _, x, w in quad_loop(X, T):
        np.add.at(b, T, (w * f(x[:, 0], x[:, 1]))[:, None] * N)
    return b


def errors(X, T, u, ex, grad_ex):
    """L2 error and H1-seminorm error."""
    e0 = e1 = 0.
    for N, G, x, w in quad_loop(X, T):
        e0 += (w * (u[T] @ N - ex(x[:, 0], x[:, 1]))**2).sum()
        g = np.einsum("eid,ei->ed", G, u[T]) - np.stack(grad_ex(x[:, 0], x[:, 1]), 1)
        e1 += (w * (g**2).sum(1)).sum()
    return np.sqrt(e0), np.sqrt(e1)
