#!/usr/bin/env python3
"""Checks of the article: octants that turn from point to point.

A rounded octant is R in O(3) with the null plane N_R = {(t, -R t)}; an octant field is R(t, x) on R^(3,3).
Derivatives are finite differences of the field itself, found by solving y = t + G(y)^T x numerically.

of-1 : the braid lemma for m = 3 and 6: a tensor symmetric in (a,b) and antisymmetric in (b,d) vanishes; commutator of the V_a.
of-2 : the implicit field: V_a R = 0; the generic field R(t, x) is not integrable.
of-3 : u = F(y)/det M solves the six-dimensional wave equation, u psi_R the Dirac equation, and the three conservation laws hold.
of-4 : Cayley field: common axis of G(y1), G(y2); one solution y for every point; det M in closed form, positive.
of-5 : conservation: the integral of u over space is the integral of F at different times t.
of-6 : one clock: two rays with different directions meet; rotation about the clock = action of exp(phi T n / 2) on the spinor.
of-7 : null electromagnetic fields <-> amplitude and rotation; duality = rotation about the clock.
of-8 : the slice of the Cayley field: straight rays, shear-free, twisting; at t = 0 y = x; det M on the slice = |1 + 2 tau (y_n + i)/Y|^2.
of-9 : E + iB = (R e1 + i R e2) / (Y^2 + 2 tau Y (y_n + i)) solves Maxwell's equations; its energy density is of the form of-3; half turn along a ray.
of-10: local rotation of the times takes any even octant field to the vacuum octant; its connection is flat; curvature on the plane.
of-11: every rung: wave equation for m = 4, 6; for even m two generic planes cross; product fields.
of-12: curved arena: leaves of g = 2 h_ab(y,z) dy^a dz^b + B_ab(y,z) dy^a dy^b are totally null and totally geodesic (random polynomials).

PASS/FAIL lines; exit status 0 only if all pass.
    python3 varying_checks.py
"""
import sys, itertools as it
from functools import reduce
import numpy as np, sympy as sp

FAILED = []
def report(cid, ok, text):
    ok = bool(ok); print(f"{'PASS' if ok else 'FAIL'} {cid}: {text}", flush=True)
    if not ok: FAILED.append(cid)
rng = np.random.default_rng(3); I3 = np.eye(3)
cr = lambda v: np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
def rot(v):
    a = np.linalg.norm(v)
    if a < 1e-14: return I3 + cr(v)
    k = cr(v / a); return I3 + np.sin(a) * k + (1 - np.cos(a)) * k @ k

# spinors: Cl(3,3) on R^8 as in Part I, eq. (1)
kron = lambda *ms: reduce(np.kron, ms)
sx, sz, ep, I2 = np.array([[0, 1.], [1, 0]]), np.diag([1., -1]), np.array([[0, -1.], [1, 0]]), np.eye(2)
E = [None, kron(sx, I2, I2), kron(sz, sx, I2), kron(sz, sz, sx), kron(ep, I2, I2), kron(sz, ep, I2), kron(sz, sz, ep)]
ap = [None] + [(E[i] + E[i + 3]) / 2 for i in (1, 2, 3)]; vac = np.eye(8)[0]; T = E[1] @ E[2] @ E[3]
b = np.array([vac, -ap[2] @ ap[3] @ vac, -ap[3] @ ap[1] @ vac, -ap[1] @ ap[2] @ vac])
spin = lambda y: np.concatenate([[1], y]) @ b / np.sqrt(1 + y @ y)          # unit spinor annihilated by N_G(y)

def G(y): Y = 1 + y @ y; return ((1 - y @ y) * I3 + 2 * np.outer(y, y) - 2 * cr(y)) / Y      # the Cayley field
def G2(y): return rot(np.array([.3 * np.sin(y[0]), .4 * y[1] * np.exp(-y @ y), .2 * np.cos(y[2] + y[0])]))   # a local, arbitrary one
def jac(g, y, x, h=1e-5): return np.array([((y + d) - g(y + d).T @ x - (y - d) + g(y - d).T @ x) / (2 * h) for d in h * np.eye(len(y))]).T
def solve(g, t, x, y0=None):
    y = t + x if y0 is None else np.array(y0, float); r = y - t - g(y).T @ x
    for _ in range(300):
        if np.abs(r).max() < 3e-15: break
        s = np.linalg.solve(jac(g, y, x), r); a = 1.
        while a > 1e-9:
            y1 = y - a * s; r1 = y1 - t - g(y1).T @ x
            if np.linalg.norm(r1) < np.linalg.norm(r): break
            a /= 2
        else: break
        y, r = y1, r1
    return y
def d1(F, X, k, h=2e-3): e = np.zeros(len(X)); e[k] = h; return (8 * (F(X + e) - F(X - e)) - F(X + 2 * e) + F(X - 2 * e)) / (12 * h)
def d2(F, X, k, h=1e-2): e = np.zeros(len(X)); e[k] = h; return (-F(X + 2 * e) + 16 * F(X + e) - 30 * F(X) + 16 * F(X - e) - F(X - 2 * e)) / (12 * h * h)
field = lambda g: (lambda X: (lambda y: g(y))(solve(g, X[:3], X[3:])))
pts = [np.concatenate([.5 * rng.normal(size=3), .35 * rng.normal(size=3)]) for _ in range(4)]

# of-1
ok = True
for m in (3, 6):
    idx = {k: i for i, k in enumerate(it.product(range(m), repeat=3))}; rows = []
    for (a, b_, d), i in idx.items():
        r = np.zeros(m**3); r[i] += 1; r[idx[b_, a, d]] -= 1; rows.append(r)
        r = np.zeros(m**3); r[i] += 1; r[idx[a, d, b_]] += 1; rows.append(r)
    Q = np.array(rows); ok &= np.linalg.matrix_rank(Q.T @ Q) == m**3
xs = sp.symbols('t1:4 x1:4'); Rs = sp.Matrix(3, 3, lambda i, j: sp.Function(f'R{i}{j}')(*xs)); fn = sp.Function('f')(*xs)
Vs = lambda a, u: sp.diff(u, xs[a]) - sum(Rs[c, a] * sp.diff(u, xs[3 + c]) for c in range(3))
com = sp.expand(Vs(0, Vs(1, fn)) - Vs(1, Vs(0, fn)) + sum((Vs(0, Rs[c, 1]) - Vs(1, Rs[c, 0])) * sp.diff(fn, xs[3 + c]) for c in range(3)))
report('of-1', ok and sp.simplify(com.doit()) == 0, "symmetric in (a,b), antisymmetric in (b,d) => zero (m = 3, 6); [V_a,V_b] = -(V_a R_cb - V_b R_ca) d_xc")

# of-2
err = 0; gen = lambda X: rot(np.array([X[0] * X[4], np.sin(X[3]), X[5] - X[1]]))
def Vfield(F, X, a): R = F(X); return d1(F, X, a) - sum(R[c, a] * d1(F, X, 3 + c) for c in range(3))
for g in (G, G2):
    for X in pts: err = max(err, max(np.abs(Vfield(field(g), X, a)).max() for a in range(3)))
bad = min(max(np.abs(Vfield(gen, X, a)).max() for a in range(3)) for X in pts)
report('of-2', err < 1e-7 and bad > 1e-2, f"R = G(y), y = t + R^T x: V_a R = 0 (max {err:.1e}) for the Cayley field and an arbitrary local one; a generic field fails ({bad:.2f})")

# of-3
Fd = lambda y: (1 + .5 * y[0] - y[1] * y[2]) * np.exp(-y @ y / 2)
def u_of(g): return lambda X: (lambda y: Fd(y) / np.linalg.det(jac(g, y, X[3:])))(solve(g, X[:3], X[3:]))
def u_c(X): y = solve(G, X[:3], X[3:]); return Fd(y) / dMc(y, X[3:])
def dMc(y, x): Y = 1 + y @ y; z = G(y).T @ x; return (1 - 2 * (y @ z) / Y)**2 + 4 * (z @ z) / Y**2
ew = ed = ec = 0; scale = 9
for X in pts:
    dd = [d2(u_c, X, k) for k in range(6)]; ew = max(ew, abs(sum(dd[:3]) - sum(dd[3:]))); scale = min(scale, max(map(abs, dd)))
    chi = lambda Z: u_c(Z) * spin(solve(G, Z[:3], Z[3:]))
    ed = max(ed, np.abs(sum(E[i + 1] @ d1(chi, X, i) - E[i + 4] @ d1(chi, X, 3 + i) for i in range(3))).max())
    for a in range(3): ec = max(ec, abs(d1(u_c, X, a) - sum(d1(lambda Z: u_c(Z) * field(G)(Z)[c, a], X, 3 + c) for c in range(3))))
    u2 = u_of(G2); ec = max(ec, abs(d1(u2, X, 0) - sum(d1(lambda Z: u2(Z) * field(G2)(Z)[c, 0], X, 3 + c) for c in range(3))))
ann = max(np.abs((E[i + 1] - sum(G(y)[c, i] * E[4 + c] for c in range(3))) @ spin(y)).max() for y in rng.normal(size=(20, 3)) for i in range(3))
report('of-3', ew < 1e-6 and ed < 1e-7 and ec < 1e-6 and ann < 1e-12 and scale > 1e-2, f"wave equation {ew:.0e} (terms {scale:.2f}), Dirac equation {ed:.0e}, conservation laws {ec:.0e}")

# of-4
ok = True
for _ in range(300):
    y1, y2 = 2 * rng.normal(size=(2, 3)); c = min((y1 - y2 + s * np.cross(y1, y2) for s in (1, -1)), key=lambda a: np.linalg.norm((G(y1) - G(y2)) @ a))
    ok &= np.linalg.norm((G(y1) - G(y2)) @ c) < 1e-10 and abs(c @ (y1 - y2) - (y1 - y2) @ (y1 - y2)) < 1e-9
    x = 3 * rng.normal(size=3); ok &= abs(np.linalg.det(jac(G, y1, x)) / dMc(y1, x) - 1) < 1e-5
for _ in range(25):
    t, x = 2 * rng.normal(size=3), 2 * rng.normal(size=3); sols = [s for s in (solve(G, t, x, 4 * rng.normal(size=3)) for _ in range(12)) if np.abs(s - t - G(s).T @ x).max() < 1e-9]
    ok &= len(sols) >= 1 and max(np.linalg.norm(s - sols[0]) for s in sols) < 1e-6
report('of-4', ok, "axis y1 - y2 +- y1 x y2, never orthogonal to y1 - y2; one y for each point; det M = (1 - 2 y.z/Y)^2 + 4|z|^2/Y^2")

# of-5   (Monte Carlo with importance sampling would do; use a product grid in space)
Fs = lambda y: np.exp(-y @ y); gr, w = np.polynomial.hermite.hermgauss(13); sc = 1.35; vals = []
for t in (np.zeros(3), np.array([.4, -.2, .3])):
    s = 0
    for i, j, k in it.product(range(13), repeat=3):
        x = sc * np.array([gr[i], gr[j], gr[k]]); y = solve(G, t, x); s += w[i] * w[j] * w[k] * np.exp(x @ x / sc**2) * sc**3 * Fs(y) / dMc(y, x)
    vals.append(s)
report('of-5', all(abs(v / np.pi**1.5 - 1) < 2e-2 for v in vals), f"integral of u over space {vals[0]:.4f}, {vals[1]:.4f} at two times; integral of F {np.pi**1.5:.4f}")

# of-6
ok = True; n = I3[2]
for _ in range(50):
    m1, m2 = (v / np.linalg.norm(v) for v in rng.normal(size=(2, 3))); s1, s2 = rng.normal(size=2)
    x = (m1 - m2) * (s1 - s2) / ((m1 - m2) @ (m1 - m2)); ok &= abs((s1 - m1 @ x) - (s2 - m2 @ x)) < 1e-9
    phi = rng.uniform(-3, 3); J = T @ E[3]; S = np.cos(phi / 2) * np.eye(8) + np.sin(phi / 2) * J; y = rng.normal(size=3); chi = S @ spin(y)
    c = [np.abs(np.array([(E[i + 1] - sum((G(y) @ rot(sg * phi * n))[k, i] * E[4 + k] for k in range(3))) @ chi for i in range(3)])).max() for sg in (1, -1)]
    ok &= min(c) < 1e-10 and np.allclose(J @ J, -np.eye(8))
report('of-6', ok, "rays with two directions always meet; exp(phi T e3 / 2) on the spinor = rotation of the times about e3 on R")

# of-7
ok = True
for _ in range(100):
    R = rot(3 * rng.normal(size=3)); eps = rng.uniform(.1, 2); Ef, Bf = eps * R[:, 0], eps * R[:, 1]
    ok &= abs(Ef @ Bf) < 1e-12 and np.allclose(np.cross(Ef, Bf), eps**2 * R[:, 2])
    back = np.array([Ef, Bf, np.cross(Ef, Bf) / eps]).T / eps; ok &= np.allclose(back, R)
    a = rng.uniform(-3, 3); fa = np.exp(1j * a) * (Ef + 1j * Bf); R2 = R @ rot(-a * I3[2]); ok &= np.allclose(fa, eps * (R2[:, 0] + 1j * R2[:, 1]))
report('of-7', ok, "null field = eps (R e1, R e2), Poynting vector eps^2 R e3; duality by a = rotation by -a about the clock axis e3")

# of-8 and of-9: slice t = (0,0,tau), odd octants -G(y): x = G(y)(y + tau n), y = -tau n + G^T x
yS = lambda X: solve(G, -X[0] * n, X[1:])
def f(X): y = yS(X); Y = 1 + y @ y; R = G(y); return (R[:, 0] + 1j * R[:, 1]) / (Y**2 + 2 * X[0] * Y * (y[2] + 1j))
k_ = lambda X: G(yS(X))[:, 2]
sh = tw = ge = tz = dz = 0
for _ in range(5):
    X = np.concatenate([[rng.uniform(-1, 1)], .8 * rng.normal(size=3)]); D = [d1(k_, X, i) for i in range(4)]; J = np.array(D[1:]).T; k0 = k_(X)
    ge = max(ge, np.abs(D[0] + J @ k0).max()); R = G(yS(X)); A = (R.T @ J @ R)[:2, :2]; sh = max(sh, abs(A[0, 0] - A[1, 1]), abs(A[0, 1] + A[1, 0])); tw = max(tw, abs(A[0, 1] - A[1, 0]))
    x = X[1:]; tz = max(tz, np.abs(yS(np.concatenate([[0], x])) - x).max())
    y = yS(X); Y = 1 + y @ y; dz = max(dz, abs(dMc(y, x) - abs(1 + 2 * X[0] * (y[2] + 1j) / Y)**2))
report('of-8', max(sh, ge) < 1e-7 and tw > .05 and tz < 1e-9 and dz < 1e-9, f"slice: rays straight {ge:.0e}, shear {sh:.0e}, twist {tw:.2f}; y = x at tau = 0; det M = |1 + 2 tau (y3 + i)/Y|^2")
x_ = sp.symbols('x1:4', real=True); r2 = sum(a**2 for a in x_); v = sp.Matrix(x_); cx = sp.Matrix([[0, -x_[2], x_[1]], [x_[2], 0, -x_[0]], [-x_[1], x_[0], 0]])
C = ((1 - r2) * sp.eye(3) + 2 * v * v.T - 2 * cx) / (1 + r2)**3; divs = [sp.simplify(sum(sp.diff(C[i, j], x_[i]) for i in range(3))) for j in range(3)]
em = 0; en = 0; size = 9
for _ in range(5):
    X = np.concatenate([[rng.uniform(-1, 1)], .8 * rng.normal(size=3)]); D = [d1(f, X, i) for i in range(4)]
    curl = np.array([D[2][2] - D[3][1], D[3][0] - D[1][2], D[1][1] - D[2][0]]); em = max(em, abs(sum(D[i + 1][i] for i in range(3))), np.abs(D[0] + 1j * curl).max()); size = min(size, np.abs(D[0]).max())
    y = yS(X); ff = f(X); en = max(en, abs((ff @ ff.conj()).real / 2 - (1 + y @ y)**-4 / dMc(y, X[1:])), abs(ff @ ff))
turn = [np.unwrap(np.angle(1 + 2 * np.tan(np.linspace(-np.pi / 2 + 1e-6, np.pi / 2 - 1e-6, 20001)) * (y3 + 1j) / Y)) for y3, Y in ((.3, 1.4), (-.8, 3.))]
ok = em < 1e-8 and en < 1e-10 and divs == [0, 0, 0] and all(abs(abs(a[-1] - a[0]) - np.pi) < 1e-3 for a in turn)
report('of-9', ok, f"Maxwell's equations {em:.0e} (terms {size:.2f}); null, energy density = (1+y^2)^-4 / det M; the three columns of G/(1+x^2)^2 are divergence-free; half turn along each ray")

# of-10
ok = True
def Acon(X, mu): R = field(G2)(X); return R.T @ d1(field(G2), X, mu)
for X in pts[:2]:
    for m_, l in ((0, 1), (0, 4), (3, 5)):
        Fmn = d1(lambda Z: Acon(Z, l), X, m_) - d1(lambda Z: Acon(Z, m_), X, l) + Acon(X, m_) @ Acon(X, l) - Acon(X, l) @ Acon(X, m_); ok &= np.abs(Fmn).max() < 1e-5
    R = field(G2)(X); ok &= np.allclose(R @ R.T, I3)
full = np.linalg.matrix_rank(np.array([[(np.outer(p, q) - np.outer(q, p))[np.triu_indices(6, 1)]] for R in (rot(3 * rng.normal(size=3)) for _ in range(12)) for a, c in ((0, 1), (0, 2), (1, 2)) for p, q in [(np.concatenate([I3[a], -R[:, a]]), np.concatenate([I3[c], -R[:, c]]))]]).reshape(-1, 15))
report('of-10', ok and full == 15, "R A^T = 1 for A = R; connection R^T dR flat; the planes of all even octants span all 15 bivectors")

# of-11
ok = True; errs = []
for m in (4, 6):
    gens = [np.triu(rng.normal(size=(m, m)), 1) for _ in range(2)]; gens = [a - a.T for a in gens]
    from scipy.linalg import expm
    g = lambda y, m=m, gens=gens: expm(.25 * np.sin(y[0] + .5 * y[1]) * gens[0] + .2 * np.cos(y[-1]) * gens[1])
    def um(X, m=m, g=g): y = solve(g, X[:m], X[m:]); return np.exp(-y @ y / 2) / np.linalg.det(jac(g, y, X[m:]))
    X = .2 * rng.normal(size=2 * m); dd = [d2(um, X, k, 2e-2) for k in range(2 * m)]; errs.append(abs(sum(dd[:m]) - sum(dd[m:]))); ok &= errs[-1] < 1e-4 and max(map(abs, dd)) > 1e-2
def rso(m): q, r = np.linalg.qr(rng.normal(size=(m, m))); q *= np.sign(np.diag(r)); q[:, 0] *= np.sign(np.linalg.det(q)); return q
for m in (3, 6, 9): ok &= all((abs(np.linalg.det(rso(m) - rso(m))) > 1e-9) == (m % 2 == 0) for _ in range(20))
report('of-11', ok, f"wave equation at m = 4, 6 ({errs[0]:.0e}, {errs[1]:.0e}); same-parity planes in general position cross exactly for even m")

# of-12
Yv = sp.symbols('y1:4'); Zv = sp.symbols('z1:4'); co = list(Yv) + list(Zv); rr = np.random.default_rng(5)
pol = lambda: sum(int(rr.integers(-2, 3)) * a * c for a, c in it.combinations(co, 2)) + sum(int(rr.integers(-2, 3)) * a for a in co)
h = sp.eye(3) + sp.Matrix(3, 3, lambda i, j: pol()) / 7; B = sp.zeros(3)
for i in range(3):
    for j in range(i, 3): B[i, j] = B[j, i] = pol()
g6 = sp.zeros(6); g6[:3, :3] = B; g6[:3, 3:] = h; g6[3:, :3] = h.T; pt = {c: sp.Rational(int(rr.integers(-3, 4)), 11) for c in co}
low = lambda a, b_, c: (sp.diff(g6[c, a], co[b_]) + sp.diff(g6[c, b_], co[a]) - sp.diff(g6[a, b_], co[c])) / 2      # Gamma_{c,ab}
ok = all(sp.simplify(low(a, b_, c)) == 0 for a in range(3, 6) for b_ in range(3, 6) for c in range(3, 6)); ev = np.linalg.eigvalsh(np.array(g6.subs(pt), float))
report('of-12', ok and (ev > 0).sum() == 3, "leaves y = const: null, second fundamental form zero, signature (3,3)")

print(f"{'all checks pass' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}"); sys.exit(1 if FAILED else 0)
