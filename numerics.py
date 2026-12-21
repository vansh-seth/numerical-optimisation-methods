"""From-scratch numerical methods. NumPy is used only for array storage and
elementwise/matrix arithmetic; numpy.linalg is never called here."""
import numpy as np


# ---------- linear algebra ----------
def lu_solve(A, b, pivot=True):
    """Gaussian elimination, optionally with partial pivoting."""
    A = A.astype(float).copy(); b = b.astype(float).copy(); n = len(b)
    for k in range(n - 1):
        if pivot:
            p = k + int(np.argmax(np.abs(A[k:, k])))
            if p != k:
                A[[k, p]] = A[[p, k]]; b[[k, p]] = b[[p, k]]
        m = A[k+1:, k] / A[k, k]
        A[k+1:, k:] -= np.outer(m, A[k, k:])
        b[k+1:] -= m * b[k]
    return back_sub(A, b)


def back_sub(R, b):
    n = len(b); x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - R[i, i+1:] @ x[i+1:]) / R[i, i]
    return x


def cgs(A):
    """Classical Gram-Schmidt QR."""
    m, n = A.shape; Q = np.zeros((m, n)); R = np.zeros((n, n))
    for j in range(n):
        R[:j, j] = Q[:, :j].T @ A[:, j]
        v = A[:, j] - Q[:, :j] @ R[:j, j]
        R[j, j] = np.sqrt(v @ v); Q[:, j] = v / R[j, j]
    return Q, R


def mgs(A):
    """Modified Gram-Schmidt QR."""
    V = A.astype(float).copy(); m, n = A.shape
    Q = np.zeros((m, n)); R = np.zeros((n, n))
    for i in range(n):
        R[i, i] = np.sqrt(V[:, i] @ V[:, i]); Q[:, i] = V[:, i] / R[i, i]
        R[i, i+1:] = Q[:, i] @ V[:, i+1:]
        V[:, i+1:] -= np.outer(Q[:, i], R[i, i+1:])
    return Q, R


def householder(A):
    """Householder QR (thin Q)."""
    R = A.astype(float).copy(); m, n = A.shape; vs = []
    for k in range(n):
        x = R[k:, k].copy()
        s = 1.0 if x[0] >= 0 else -1.0
        x[0] += s * np.sqrt(x @ x)
        x /= np.sqrt(x @ x); vs.append(x)
        R[k:, k:] -= 2 * np.outer(x, x @ R[k:, k:])
    Q = np.eye(m, n)
    for k in range(n - 1, -1, -1):
        Q[k:, :] -= 2 * np.outer(vs[k], vs[k] @ Q[k:, :])
    return Q, np.triu(R[:n])


# ---------- iterative solvers for the 5-point Poisson problem ----------
def lap(U):
    """Apply the h^2-scaled 5-point operator with zero Dirichlet boundary."""
    V = 4 * U
    V[1:] -= U[:-1]; V[:-1] -= U[1:]; V[:, 1:] -= U[:, :-1]; V[:, :-1] -= U[:, 1:]
    return V


def jacobi(F, tol, maxit=100000):
    U = np.zeros_like(F); r0 = np.sqrt((F*F).sum()); hist = [1.0]
    while hist[-1] > tol and len(hist) <= maxit:
        U = U + (F - lap(U)) / 4
        r = F - lap(U); hist.append(np.sqrt((r*r).sum()) / r0)
    return U, hist


def sor(F, omega, tol, maxit=100000):
    """Red-black SOR; omega=1 is Gauss-Seidel."""
    n = F.shape[0]; U = np.zeros_like(F)
    red = np.add.outer(np.arange(n), np.arange(n)) % 2 == 0
    r0 = np.sqrt((F*F).sum()); hist = [1.0]
    while hist[-1] > tol and len(hist) <= maxit:
        for mask in (red, ~red):
            U += omega * mask * (F - lap(U)) / 4
        r = F - lap(U); hist.append(np.sqrt((r*r).sum()) / r0)
    return U, hist


def cg(op, b, tol, maxit=100000):
    x = np.zeros_like(b); r = b.copy(); p = r.copy(); rs = (r*r).sum()
    r0 = np.sqrt(rs); hist = [1.0]
    while hist[-1] > tol and len(hist) <= maxit:
        Ap = op(p); a = rs / (p*Ap).sum()
        x += a*p; r -= a*Ap; new = (r*r).sum()
        p = r + (new/rs)*p; rs = new; hist.append(np.sqrt(rs)/r0)
    return x, hist


# ---------- optimisation ----------
def armijo(f, x, fx, g, d, t=1.0, c=1e-4):
    gd = g @ d
    while f(x + t*d) > fx + c*t*gd and t > 1e-16:
        t *= 0.5
    return t


def gd(grad, x, lr, tol, maxit):
    g = grad(x); hist = [np.sqrt(g@g)]
    while hist[-1] > tol and len(hist) <= maxit:
        x = x - lr*g; g = grad(x); hist.append(np.sqrt(g@g))
    return x, hist


def nesterov(grad, x, L, mu, tol, maxit):
    b = (np.sqrt(L)-np.sqrt(mu))/(np.sqrt(L)+np.sqrt(mu)); y = x.copy()
    g = grad(x); hist = [np.sqrt(g@g)]
    while hist[-1] > tol and len(hist) <= maxit:
        xn = y - grad(y)/L; y = xn + b*(xn-x); x = xn
        g = grad(x); hist.append(np.sqrt(g@g))
    return x, hist


def newton(f, grad, hess, x, tol, maxit=200):
    g = grad(x); hist = [np.sqrt(g@g)]
    while hist[-1] > tol and len(hist) <= maxit:
        d = -lu_solve(hess(x), g)
        if g @ d >= 0: d = -g
        x = x + armijo(f, x, f(x), g, d)*d
        g = grad(x); hist.append(np.sqrt(g@g))
    return x, hist


def bfgs(f, grad, x, tol, maxit=2000, scale=True):
    n = len(x); H = np.eye(n); g = grad(x); hist = [np.sqrt(g@g)]
    while hist[-1] > tol and len(hist) <= maxit:
        d = -H @ g; s = armijo(f, x, f(x), g, d)*d
        gn = grad(x+s); y = gn-g; ys = y@s
        if ys > 1e-14:
            if scale and len(hist) == 1: H = (ys/(y@y))*np.eye(n)
            r = 1/ys; V = np.eye(n) - r*np.outer(s, y)
            H = V @ H @ V.T + r*np.outer(s, s)
        x = x+s; g = gn; hist.append(np.sqrt(g@g))
    return x, hist
