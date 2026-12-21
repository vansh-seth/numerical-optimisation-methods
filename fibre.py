"""Finite element Poisson test and guided modes of a step-index optical fibre.

Weakly guiding fibre, core radius 1, normalised frequency V:
    -Laplace(u) + V^2 [r > 1] u = lambda u,   guided modes have lambda = U^2 < V^2.
Exact values come from the Bessel-function dispersion relation.
"""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import jv, kv
import fem, eigen
from numerics import cg

V, RAD = 5.0, 5


def exact_modes(V):
    """Roots U of the LP dispersion relation as (U^2, l, m), by bisection."""
    out = []
    for l in range(12):
        g = lambda U: U*jv(l+1, U)*kv(l, np.sqrt(V*V-U*U)) - np.sqrt(V*V-U*U)*kv(l+1, np.sqrt(V*V-U*U))*jv(l, U)
        t = np.linspace(1e-6, V - 1e-9, 4001); s = g(t); m = 0
        for a, b, fa, fb in zip(t[:-1], t[1:], s[:-1], s[1:]):
            if fa*fb < 0:
                for _ in range(60):
                    c = (a+b)/2; fc = g(c)
                    if fa*fc <= 0: b = c
                    else: a, fa = c, fc
                m += 1; out.append((c*c, l, m))
    return sorted(out)


def fibre_system(m, kind):
    P, T = fem.disk_mesh(RAD*m, 1/m)
    c = V*V*(np.hypot(P[T][..., 0], P[T][..., 1]).max(1) > 1 + 1e-9)   # r = 1 is a mesh line
    X = P
    if kind != "P1": X, T = fem.to_p2(P, T, (1., float(RAD)) if kind == "P2 curved" else ())
    A, M = fem.assemble(X, T, c)
    edge = np.zeros(len(X), bool); E = np.sort(np.r_[T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], axis=1)
    _, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True)
    b = cnt[inv.ravel()] == 1; edge[E[b].ravel()] = True
    if kind != "P1": edge[T[:, 3:].T.ravel()[b]] = True
    f = np.flatnonzero(~edge)
    return A[f][:, f], M[f][:, f], X, T, f


def main():
    R = {}
    ex = lambda x, y: x*(1-x)*np.exp(x)*np.sin(np.pi*y)
    gr = lambda x, y: ((1-x-x*x)*np.exp(x)*np.sin(np.pi*y), np.pi*x*(1-x)*np.exp(x)*np.cos(np.pi*y))
    rhs = lambda x, y: (x*x+3*x)*np.exp(x)*np.sin(np.pi*y) + np.pi**2*ex(x, y)
    for deg in ("P1", "P2"):
        R[deg] = []
        for n in (8, 16, 32, 64):
            X, T = fem.square_mesh(n)
            if deg == "P2": X, T = fem.to_p2(X, T)
            A, _ = fem.assemble(X, T); b = fem.load(X, T, rhs)
            f = np.flatnonzero((X > 1e-12).all(1) & (X < 1-1e-12).all(1)); K = A[f][:, f]; u = np.zeros(len(X))
            u[f], h = cg(lambda v: K @ v, b[f], 1e-11)
            R[deg].append([n, len(f), *map(float, fem.errors(X, T, u, ex, gr)), len(h)-1])
    modes = exact_modes(V); R["exact"] = [[float(a), l, m] for a, l, m in modes]
    ref = np.array(sorted(sum(([a]*(1 if l == 0 else 2) for a, l, m in modes), []))); nev = len(ref)
    centre, radius = 12.3, 9.5; R["fibre"] = {}
    for kind in ("P1", "P2 straight", "P2 curved"):
        rows = []
        for m in (4, 6, 8, 12, 16):
            A, M, X, T, f = fibre_system(m, kind)
            lam, Y, h = eigen.feast(A, M, centre, radius, nev + 4)
            assert len(lam) == nev, (kind, m, lam)
            rows.append([m, len(f), float((abs(lam-ref)/ref).max()), len(h)])
            if kind == "P2 curved" and m == 8:
                R["lam"] = lam.tolist(); keep = (A, M, X, T, f, lam, Y, h)
        R["fibre"][kind] = rows; print(kind, rows)
    A, M, X, T, f, lam, Y, h8 = keep
    R["feast"] = {str(q): [float(v) for v in eigen.feast(A, M, centre, radius, nev+4, nq=q)[2]] for q in (4, 8, 16)}
    li, _, hi = eigen.inverse_iteration(A, M, nev, nev+4); R["inverse"] = [float(v) for v in hi]
    R["agree"] = float((abs(li-lam)/lam).max())
    nxt = eigen.inverse_iteration(A, M, nev+5, nev+14, tol=1e-6)[0]; R["next"] = nxt.tolist()
    json.dump(R, open("results_fem.json", "w"), indent=1)

    # figure: modes above, eigenvalue convergence below
    import os; os.makedirs("figures", exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8,
        "legend.fontsize": 7, "legend.frameon": False, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(3.45, 2.95)); gs = fig.add_gridspec(2, 4, height_ratios=[1, 2.3], hspace=.12, wspace=.06, left=.15, right=.98, top=.95, bottom=.13)
    tri = np.concatenate([T[:, [0, 3, 5]], T[:, [3, 1, 4]], T[:, [5, 4, 2]], T[:, [3, 4, 5]]])
    s = np.linspace(0, 2*np.pi, 200); idx = 0; pics = []
    for a, l, m in modes: pics.append((idx, l, m)); idx += 1 if l == 0 else 2
    for j, (i, l, m) in enumerate(pics[:4]):
        ax = fig.add_subplot(gs[0, j]); u = np.zeros(len(X)); u[f] = Y[:, i]; u /= u[np.argmax(abs(u))]
        ax.tripcolor(X[:, 0], X[:, 1], tri, u, cmap="RdBu_r", vmin=-1, vmax=1, shading="gouraud", rasterized=True)
        ax.plot(np.cos(s), np.sin(s), color="#333", lw=.6); ax.set(xlim=(-2, 2), ylim=(-2, 2), aspect="equal"); ax.axis("off")
        ax.set_title(f"LP$_{{{l}{m}}}$", fontsize=8, pad=2)
    ax = fig.add_subplot(gs[1, :]); ax.grid(color="#e4e4e0", lw=.5)
    for (k, v), c, mk, ls in zip(R["fibre"].items(), ("#257de0", "#f47230", "#00b894"), "os^", ("-", "--", "-.")):
        ax.loglog([1/r[0] for r in v], [r[2] for r in v], ls, marker=mk, color=c, ms=4, lw=1.4, label=k)
    ax.set_xlabel("Mesh size $h$ (core radius = 1)"); ax.set_ylabel("Max. relative eigenvalue error"); ax.legend(loc="lower right")
    ax.set_xticks([1/16, 1/12, 1/8, 1/6, 1/4], ["1/16", "1/12", "1/8", "1/6", "1/4"]); ax.minorticks_off()
    fig.savefig("figures/fig_fibre.png", dpi=200)
    return R


if __name__ == "__main__":
    R = main()
    for k, v in R.items(): print(k, v)
