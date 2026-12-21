"""Runs every experiment in the paper; writes results.json and figures/*.png."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numerics as N

plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e4e4e0", "grid.linewidth": .5, "lines.linewidth": 1.4, "legend.frameon": False,
    "legend.fontsize": 7, "pdf.fonttype": 42})
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]; LS = ["-", "--", "-.", ":"]
MK = ["o", "s", "^", "D"]
import os; os.makedirs("figures", exist_ok=True)
R = {}; norm = np.linalg.norm   # norm/cond/eigvalsh: measurement only
def save(fig, name): fig.tight_layout(pad=.4); fig.savefig("figures/" + name.replace(".pdf", ".png"), dpi=200); plt.close(fig)

# --- 1. Gaussian elimination: pivoting, backward error over random systems
rng = np.random.default_rng(1)
rows = []
for n in (20, 50, 100, 200):
    e = {True: [], False: []}
    for _ in range(100):
        A = rng.standard_normal((n, n)); b = A @ np.ones(n)
        for p in e:
            x = N.lu_solve(A, b, p)
            e[p].append(norm(b-A@x)/(norm(A, 2)*norm(x)+norm(b)))
    rows.append([n, *(float(q(e[p])) for p in (False, True) for q in (np.median, np.max))])
R["lu"] = rows

# --- 2. QR loss of orthogonality vs condition number
def randsvd(m, n, kappa, rng):
    U, _ = N.householder(rng.standard_normal((m, n))); V, _ = N.householder(rng.standard_normal((n, n)))
    return (U * np.logspace(0, -np.log10(kappa), n)) @ V.T
ks = np.logspace(1, 15, 15); loss = {}
for name, f in (("Classical GS", N.cgs), ("Modified GS", N.mgs), ("Householder", N.householder)):
    rng = np.random.default_rng(2); L = []
    for k in ks:
        v = []
        for _ in range(20):
            Q, _ = f(randsvd(100, 20, k, rng)); v.append(norm(np.eye(20)-Q.T@Q, 2))
        L.append(np.median(v))
    loss[name] = L
fig, ax = plt.subplots(figsize=(3.45, 2.25))
for i, (k, v) in enumerate(loss.items()): ax.loglog(ks, v, LS[i], color=C[i], marker=MK[i], ms=3.5, label=k)
ax.set_xlabel(r"Condition number $\kappa_2(A)$"); ax.set_ylabel(r"$\|I-Q^TQ\|_2$"); ax.legend(loc="upper left")
save(fig, "fig_qr.pdf")
lk = np.log10(ks)
R["qr"] = {k: [float(x) for x in v] for k, v in loss.items()}
R["qr_slope"] = {"cgs": float(np.polyfit(lk[1:7], np.log10(loss["Classical GS"][1:7]), 1)[0]),
                 "mgs": float(np.polyfit(lk[1:13], np.log10(loss["Modified GS"][1:13]), 1)[0])}

# --- 3. Poisson solvers
R["poisson"] = []
for n in (15, 31, 63, 127):
    h = 1/(n+1); t = np.arange(1, n+1)*h; X, Y = np.meshgrid(t, t, indexing="ij")
    ex = X*(1-X)*np.exp(X)*np.sin(np.pi*Y)
    # f = -(u_xx+u_yy); (x-x^2)e^x has second derivative -(x^2+3x)e^x
    f = (X**2+3*X)*np.exp(X)*np.sin(np.pi*Y) + np.pi**2*ex
    F = h*h*f; tol = 1e-8; w = 2/(1+np.sin(np.pi*h))
    out = {"Jacobi": N.jacobi(F, tol), "Gauss-Seidel": N.sor(F, 1., tol), "SOR": N.sor(F, w, tol), "CG": N.cg(N.lap, F, tol)}
    R["poisson"].append([n, *(len(o[1])-1 for o in out.values()), float(np.abs(out["CG"][0]-ex).max())])
    if n == 63: hist = {k: o[1] for k, o in out.items()}
fig, ax = plt.subplots(figsize=(3.45, 2.25))
for i, (k, v) in enumerate(hist.items()): ax.loglog(np.arange(1, len(v)), v[1:], LS[i], color=C[i], label=k)
ax.set_xlabel("Iteration"); ax.set_ylabel("Relative residual"); ax.legend(loc="lower left"); save(fig, "fig_poisson.pdf")

# --- 4. Optimisation: ridge-regularised logistic regression + Rosenbrock
rng = np.random.default_rng(4); m, d = 500, 20
Z = rng.standard_normal((m, d)) * np.logspace(0, -1, d); wt = rng.standard_normal(d)*3
y = np.where(rng.random(m) < 1/(1+np.exp(-Z@wt)), 1., -1.); mu = 1e-3
f = lambda w: np.logaddexp(0, -y*(Z@w)).mean() + mu/2*w@w
def grad(w): return -Z.T@(y/(1+np.exp(y*(Z@w))))/m + mu*w
def hess(w):
    p = 1/(1+np.exp(-(Z@w))); return (Z.T*(p*(1-p)))@Z/m + mu*np.eye(d)
Lc = np.linalg.eigvalsh(Z.T@Z/m).max()/4 + mu; R["logreg_kappa_bound"] = float(Lc/mu)
x0 = np.zeros(d); tol = 1e-8
o = {"Gradient descent": N.gd(grad, x0, 1/Lc, tol, 100000), "Nesterov": N.nesterov(grad, x0, Lc, mu, tol, 100000),
     "BFGS": N.bfgs(f, grad, x0, tol), "Newton": N.newton(f, grad, hess, x0, tol)}
R["bfgs_first_below_2e-8"] = int(np.argmax(np.array(o["BFGS"][1])<2e-8)); R["bfgs_tail"]=o["BFGS"][1][-45::6]
R["logreg"] = {k: [len(v[1])-1, float(v[1][-1])] for k, v in o.items()}
R['bfgs_unscaled'] = len(N.bfgs(f, grad, x0, tol, scale=False)[1])-1
R["newton_hist"] = [float(z) for z in o["Newton"][1]]
fig, ax = plt.subplots(figsize=(3.45, 2.25))
for i, (k, v) in enumerate(o.items()): ax.loglog(np.arange(1, len(v[1])), v[1][1:], LS[i], color=C[i], label=k)
ax.set_xlabel("Iteration"); ax.set_ylabel(r"$\|\nabla f\|_2$"); ax.legend(loc=(.27,.0), labelspacing=.25); save(fig, "fig_opt.pdf")
rf = lambda x: 100*(x[1]-x[0]**2)**2+(1-x[0])**2
rg = lambda x: np.array([-400*x[0]*(x[1]-x[0]**2)-2*(1-x[0]), 200*(x[1]-x[0]**2)])
rh = lambda x: np.array([[1200*x[0]**2-400*x[1]+2, -400*x[0]], [-400*x[0], 200.]])
s = np.array([-1.2, 1.]); r = {"GD": N.gd(rg, s, 1e-3, tol, 200000), "BFGS": N.bfgs(rf, rg, s, tol), "Newton": N.newton(rf, rg, rh, s, tol)}
R["rosen"] = {k: [len(v[1])-1, float(norm(v[0]-1))] for k, v in r.items()}

# --- 5a. SGD stationary variance on a scalar quadratic, lam=1, noise sd=1
rng = np.random.default_rng(5); R["sgd"] = []
for eta in (.01, .05, .1, .5, 1., 1.5):
    x = np.zeros(20000); burn = int(np.ceil(12/abs(np.log(abs(1-eta))))) if eta != 1 else 5
    for _ in range(burn): x = x - eta*(x+rng.standard_normal(x.size))
    R["sgd"].append([eta, float(x.var()), eta/(2-eta)])

# --- 5b. Monte Carlo vs product midpoint in dimension d
g = lambda U: np.exp(-(U**2).sum(-1))
from math import erf, pi, sqrt
I1 = sqrt(pi)/2*erf(1); rng = np.random.default_rng(6); R["mc"] = []; M = 4096
for dim in (1, 2, 3, 4, 6, 12):
    k = round(M**(1/dim)); p = (np.arange(k)+.5)/k
    mid = np.exp(-p**2).mean()**dim               # product rule factorises for this integrand
    est, cov = [], 0; T = 2000
    for _ in range(T):
        v = g(rng.random((M, dim))); a = v.mean(); se = v.std(ddof=1)/sqrt(M); est.append(a); cov += abs(a-I1**dim) < 1.96*se
    I = I1**dim
    R["mc"].append([dim, k, abs(mid-I)/I, float(np.sqrt(np.mean((np.array(est)-I)**2))/I), cov/T])

# --- 5c. rounding error of recursive summation in float32 (float64 as reference)
rng = np.random.default_rng(7); ns = 2**np.arange(6, 19); T = 400; u = 2.**-24
sd = np.sqrt(1/3*3/(8*np.log(2)))          # rounding error s.d. in units of u, log-uniform mantissa
pred = {"[0,1]": sd*np.sqrt(ns/3), "[-1,1]": np.full(len(ns), sd*np.sqrt(2/3))}
fig, ax = plt.subplots(figsize=(3.45, 2.25)); R["round"] = {"n": ns.tolist(), "sd": float(sd)}
ax.loglog(ns, ns, ":", color="#666666", label="Worst-case bound $n$")
for i, (name, lo) in enumerate((("[0,1]", 0.), ("[-1,1]", -1.))):
    acc = np.zeros(len(ns)); mx = np.zeros(len(ns))
    for _ in range(T):
        x = (rng.random(ns[-1])*(1-lo)+lo).astype(np.float32); xd = x.astype(float)
        e = np.abs(np.cumsum(x, dtype=np.float32)[ns-1]-np.cumsum(xd)[ns-1])/np.cumsum(np.abs(xd))[ns-1]/u
        acc += e**2; mx = np.maximum(mx, e)
    rms = np.sqrt(acc/T); R["round"][name] = {"rms": rms.tolist(), "max": mx.tolist(), "pred": pred[name].tolist()}
    ax.loglog(ns, pred[name], LS[i], color=C[i], label=f"Predicted, ${name}$"); ax.loglog(ns, rms, MK[i], color=C[i], ms=3.5, label=f"Measured, ${name}$")
ax.set_xlabel("Number of terms $n$"); ax.set_ylabel("RMS backward error / $u$"); ax.set_ylim(.1, 1e6); ax.legend(loc="upper left", ncol=2, columnspacing=1); save(fig, "fig_round.pdf")
json.dump(R, open("results.json", "w"), indent=1)
