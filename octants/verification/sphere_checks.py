#!/usr/bin/env python3
"""Checks of the article: rounded octants, waves, clocks and averages.

Realisation of Cl(3,3) on R^8 as in Part I, eq. (1).  The proofs are in the article.
A maximal null plane of R^(3,3) is a graph N_R = {(t, -R t)}, R in O(3); the eight octants are the diagonal R.

os-1 : every half-spinor q is annihilated by N_R with R = R(q) (even) or -R(q) (odd), quaternion formula, exact.
os-2 : the corners are the diagonal matrices; the products of the octant lifts act on M as the quaternion units; V+ rotations: R -> R A^T.
os-3 : e_i d_ti - e_(i+3) d_xi = e_i (d_ti - w_i d_xi); eight waves F(t + sigma x); F(t + R^T x) psi_R solves the six-dimensional Dirac equation.
os-4 : the average over SO(3) of plane functions is the average over the sphere of wave vectors (quadrature); box of eight corners on the sphere.
os-5 : octant metric sym(XR); trace = <psi, B_x psi>; isotropic clock: eigenvalues 1, h, h with h the Minkowski square of the spinor.
os-6 : signatures: never (0,3) on the even sphere; (2,1) exactly for unequal clocks; share 1/2 - 1/pi of definite metrics.
os-7 : critical points of tr(XR): XR symmetric; indices 0,1,2,3; isotropic clock: involutions; value = eigenvalue of B_x; clock flow = gradient flow.
os-8 : general conversion matrix C: the top octant is the polar rotation of C, value = sum of the singular values.
os-9 : duality sends R to -R^T, metric sign reversed; equals the antipode iff R^2 = 1; transversality.
os-10: directions: corners and sphere agree up to degree three, differ at four; Maxwell's D and the stress as averages.
os-11: every rung: indices of the 2^m corners give the Poincare polynomial of O(m); weight N against the Betti numbers of Gr(N,m); dimensions.
os-12: spherical coordinates: the radial equation, and the SO(3) average of a spherical profile as two waves in s + rho, s - rho.
os-13: the symbol of the Dirac operator on (E, B) placed on the field octants: no transverse solution, no Maxwell wave.
os-14: directions reached by stationary octants of a matrix C with singular values of five types.
os-15: clock flow on matrices, R' = X - R X R; equal weights with mixed signs.

PASS/FAIL lines; exit status 0 only if all pass.
    python3 sphere_checks.py
"""
import sys, itertools as it
from functools import reduce
from math import comb, pi
import numpy as np, sympy as sp

FAILED = []
def report(cid, ok, text):
    ok = bool(ok); print(f"{'PASS' if ok else 'FAIL'} {cid}: {text}", flush=True)
    if not ok: FAILED.append(cid)

kron = lambda *ms: reduce(sp.kronecker_product, ms)
sx = sp.Matrix([[0, 1], [1, 0]]); sz = sp.diag(1, -1); ep = sp.Matrix([[0, -1], [1, 0]]); I2 = sp.eye(2)
e = [None, kron(sx, I2, I2), kron(sz, sx, I2), kron(sz, sz, sx), kron(ep, I2, I2), kron(sz, ep, I2), kron(sz, sz, ep)]
ap = [None] + [(e[i] + e[i + 3]) / 2 for i in (1, 2, 3)]
T = e[1] * e[2] * e[3]; om = reduce(lambda a, b: a * b, e[1:]); pole = [None] + [e[i] * e[i + 3] for i in (1, 2, 3)]
vac = sp.zeros(8, 1); vac[0] = 1; full = T * vac
f = [None] + [ap[k] * vac for k in (1, 2, 3)]
g = [None, ap[2] * ap[3] * vac, ap[3] * ap[1] * vac, ap[1] * ap[2] * vac]
b = [vac, -g[1], -g[2], -g[3]]; c = [full, f[1], f[2], f[3]]
zero = lambda M: all(sp.simplify(v) == 0 for v in M)
num = lambda M: np.array(M.tolist(), dtype=float)
E = [None] + [num(m) for m in e[1:]]; Bas = num(sp.Matrix.hstack(*b)); Cas = num(sp.Matrix.hstack(*c))
rng = np.random.default_rng(1)

def Rq(q):                                   # homogeneous quaternion formula, |q|^2 times a rotation
    q0, v = q[0], sp.Matrix(q[1:]); n = v.dot(v)
    cross = sp.Matrix([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return (q0**2 - n) * sp.eye(3) + 2 * v * v.T + 2 * q0 * cross
def Rn(q): q = np.asarray(q, float) / np.linalg.norm(q); return num(Rq([sp.Float(x, 30) for x in q]))
def vecop(t, s): return sum((t[i] * e[i + 1] + s[i] * e[i + 4] for i in range(3)), sp.zeros(8))
def randq(): q = rng.normal(size=4); return q / np.linalg.norm(q)
def randR():
    Q, r = np.linalg.qr(rng.normal(size=(3, 3))); Q = Q * np.sign(np.diag(r)); return Q if np.linalg.det(Q) > 0 else -Q
sym = lambda M: (M + M.T) / 2
def sig(M, tol=1e-9): w = np.linalg.eigvalsh(M); return (int((w > tol).sum()), int((w < -tol).sum()))

# os-1 : which sign of the vector part belongs to the graph is decided here once
q = sp.symbols('q0:4', real=True); t = sp.Matrix(sp.symbols('t1:4', real=True)); n2 = sum(x**2 for x in q)
psi = sum((q[m] * b[m] for m in range(4)), sp.zeros(8, 1)); xi = sum((q[m] * c[m] for m in range(4)), sp.zeros(8, 1))
def test(s, eps, chi):
    R = Rq([q[0]] + [eps * x for x in q[1:]]); return zero(vecop(n2 * t, -s * R * t) * chi)
even = [ep_ for ep_ in (1, -1) if test(1, ep_, psi)]; odd = [ep_ for ep_ in (1, -1) if test(-1, ep_, xi)]
R0 = Rq(q)
report('os-1', len(even) == 1 and len(odd) == 1 and zero(R0.T * R0 - n2**2 * sp.eye(3)) and sp.factor(R0.det() - n2**3) == 0,
       f"annihilator of q in M is the graph s = -R(q) t, orientation {even}; of q in M* the graph s = +R(q) t, orientation {odd}; R(q)/|q|^2 in SO(3)")
sE, sO = even[0], odd[0]
Reven = lambda q_: Rn([q_[0]] + [sE * x for x in q_[1:]]); Rodd = lambda q_: -Rn([q_[0]] + [sO * x for x in q_[1:]])

# os-2
unit = np.eye(4); ok = True
want_e = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
for m in range(4):
    ok &= np.allclose(Reven(unit[m]), np.diag(want_e[m])) and np.allclose(Rodd(unit[m]), -np.diag(want_e[m]))
    psi_m = b[m]; ok &= all((pole[i + 1] * psi_m - want_e[m][i] * psi_m) == sp.zeros(8, 1) for i in range(3))
G = [None] + [e[i] * om for i in (1, 2, 3)]
P = sp.Matrix.hstack(*b); onM = lambda A: P.T * A * P
I_, J_, K_ = onM(G[2] * G[3]), onM(G[3] * G[1]), onM(G[1] * G[2])
ok &= all(X * X == -sp.eye(4) for X in (I_, J_, K_)) and I_ * J_ in (K_, -K_) and I_ * J_ == -J_ * I_
group = {tuple(sp.eye(8))}; frontier = [sp.eye(8)]
while frontier:
    new = []
    for A in frontier:
        for h in G[1:]:
            Bm = A * h
            if tuple(Bm) not in group: group.add(tuple(Bm)); new.append(Bm)
    frontier = new
ok &= len(group) == 16
for _ in range(20):                          # rotation of V+ alone: spin lift exp(a . t), plane R -> R A^T
    a = rng.normal(size=3); lift = sum(a[i] * (E[(i + 1) % 3 + 1] @ E[(i + 2) % 3 + 1]) / 2 for i in range(3))
    w, U = np.linalg.eig(lift); S = (U @ np.diag(np.exp(w)) @ np.linalg.inv(U)).real
    Av = np.array([[np.trace(S @ E[j + 1] @ np.linalg.inv(S) @ E[i + 1]) / 8 for j in range(3)] for i in range(3)])
    q_ = randq(); q2 = Bas.T @ (S @ (Bas @ q_)); ok &= np.allclose(Reven(q2), Reven(q_) @ Av.T)
report('os-2', ok, "corners = diagonal R with the pole signs; the lifts have order 16 and g_i g_j act on M as quaternion units; A in SO(V+): R -> R A^T")

# os-3
ok = all(e[i + 3] == e[i] * pole[i] for i in (1, 2, 3))
ts = sp.symbols('t1:4', real=True); xs = sp.symbols('x1:4', real=True); F = sp.Function('F')
box = lambda u: sum(sp.diff(u, a, 2) for a in ts) - sum(sp.diff(u, a, 2) for a in xs)
def D6(v): return sum((e[i + 1] * v.diff(ts[i]) - e[i + 4] * v.diff(xs[i]) for i in range(3)), sp.zeros(8, 1))
for s in it.product((1, -1), repeat=3):
    u = F(*[ts[i] + s[i] * xs[i] for i in range(3)])
    ok &= all(sp.simplify((sp.diff(u, ts[i], 2) - sp.diff(u, xs[i], 2)).doit()) == 0 for i in range(3))
Q = [sp.Rational(1), sp.Rational(2), sp.Rational(-1), sp.Rational(3)]; N2 = sum(x**2 for x in Q)   # a rational rotation, not a corner
for basis, sgn, orient in ((b, 1, sE), (c, -1, sO)):
    R = sgn * Rq([Q[0]] + [orient * x for x in Q[1:]]) / N2; y = sp.Matrix(ts) + R.T * sp.Matrix(xs)
    chi = sum((Q[m] * basis[m] for m in range(4)), sp.zeros(8, 1))
    for u in (sp.sin(y[0] + 2 * y[1]) * sp.exp(y[2]), y[0]**3 * y[1] - y[2]**4):
        ok &= sp.simplify(box(u)) == 0 and zero(D6(u * chi))
report('os-3', ok, "three equations = eight d'Alembert waves, one per octant; F(t + R^T x) psi_R solves the wave and the Dirac equation of R^(3,3)")

# os-4
x_, wx = np.polynomial.legendre.leggauss(24); ph = 2 * pi * np.arange(48) / 48
def Rz(a): return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
def Ry(cb): s = np.sqrt(1 - cb**2); return np.array([[cb, 0, s], [0, 1, 0], [-s, 0, cb]])
om3 = np.array([1.1, -0.4, 0.7]); X3 = np.array([0.3, 0.5, -0.8]); amp = lambda k: 1 + k[0] * k[1] - 2 * k[2]**2 + k[1]
r = np.linalg.norm(om3); I1 = 0; I2_ = 0
for cb, w in zip(x_, wx):
    for a in ph:
        k = np.array([np.sqrt(1 - cb**2) * np.cos(a), np.sqrt(1 - cb**2) * np.sin(a), cb])
        I2_ += w / 2 / 48 * amp(k) * np.exp(1j * r * k @ X3)
x8, w8 = np.polynomial.legendre.leggauss(14); p24 = 2 * pi * np.arange(24) / 24
for cb, w in zip(x8, w8):
    for a in p24:
        for g_ in p24:
            Rm = Rz(a) @ Ry(cb) @ Rz(g_); I1 += w / 2 / 24**2 * amp(Rm @ om3 / r) * np.exp(1j * om3 @ (Rm.T @ X3))
corners = [np.array(s) * om3 for s in it.product((1, -1), repeat=3)]
report('os-4', abs(I1 - I2_) < 1e-9 and all(abs(np.linalg.norm(k) - r) < 1e-12 for k in corners),
       f"SO(3) average of F_R(t + R^T x) = sphere average over k ({I1.real:.8f}); (+-w1,+-w2,+-w3) are eight points of the sphere |k| = |w|")

# os-5
eta = np.diag([1, 1, 1, -1, -1, -1.]); th = eta.copy()
def metric(X, R):                            # (1/2) eta(P t, theta D_x P t') from the commutator with B_x, not from the formula
    Bx = sum(X[i, i] * E[i + 1] @ E[i + 4] for i in range(3))
    D = np.array([[np.trace((Bx @ E[a + 1] - E[a + 1] @ Bx) / 2 @ E[d + 1]) / 8 * eta[d, d] for a in range(6)] for d in range(6)])
    Pm = np.vstack([np.eye(3), -R]); return Pm.T @ eta @ th @ D @ Pm / 2, Bx
ok = True
for _ in range(40):
    X = np.diag(rng.uniform(.2, 3, 3)); q_ = randq()
    for Rf, Bs in ((Reven, Bas), (Rodd, Cas)):
        R = Rf(q_); M, Bx = metric(X, R); v = Bs @ q_
        ok &= np.allclose(M, sym(X @ R)) and abs(np.trace(M) - v @ Bx @ v) < 1e-10
    h = q_[0]**2 - q_[1:] @ q_[1:]; w = np.linalg.eigvalsh(sym(Reven(q_)))
    ok &= np.allclose(np.sort(w), np.sort([1, h, h])) and np.allclose(sym(Rodd(q_)), -sym(-Rodd(q_)))
report('os-5', ok, "metric = sym(XR) on both spheres, trace = <psi,B_x psi>; X = 1: eigenvalues 1, h, h with h = q0^2 - |q|^2")

# os-6
ok = True; seen = {}
for _ in range(20000):
    x = rng.uniform(.2, 3, 3); s_ = sig(sym(np.diag(x) @ randR())); seen[s_] = seen.get(s_, 0) + 1
ok &= (0, 3) not in seen and {(3, 0), (2, 1), (1, 2)} <= set(seen)
iso = {}
for _ in range(20000): s_ = sig(sym(randR())); iso[s_] = iso.get(s_, 0) + 1
share = iso[(3, 0)] / 20000; ok &= set(iso) == {(3, 0), (1, 2)} and abs(share - (.5 - 1 / pi)) < .012
al = sp.symbols('a'); ok &= sp.simplify(sp.integrate((1 - sp.cos(al)) / sp.pi, (al, 0, sp.pi / 2)) - (sp.Rational(1, 2) - 1 / sp.pi)) == 0
a_, b_ = sp.symbols('a_ b_', positive=True); blk = sp.Matrix([[a_ * sp.cos(al), -a_ * sp.sin(al)], [b_ * sp.sin(al), b_ * sp.cos(al)]]); blk = (blk + blk.T) / 2
ok &= sp.simplify(blk.det() - (a_ * b_ * sp.cos(al)**2 - (a_ - b_)**2 * sp.sin(al)**2 / 4)) == 0
report('os-6', ok, f"unequal clocks: {dict(sorted(seen.items()))}; equal clock: {dict(sorted(iso.items()))}, definite share {share:.4f} (exact {0.5 - 1/pi:.4f})")

# os-7
Ls = [np.array(m, float) for m in ([[0, 0, 0], [0, 0, -1], [0, 1, 0]], [[0, 0, 1], [0, 0, 0], [-1, 0, 0]], [[0, -1, 0], [1, 0, 0], [0, 0, 0]])]
def hess(X, R): return np.array([[np.trace(X @ R @ (A @ B_ + B_ @ A)) / 2 for B_ in Ls] for A in Ls])
grad = lambda X, R: np.array([np.trace(X @ R @ A) for A in Ls])
X = np.diag([1., 1.7, 2.6]); ok = True; idx = {}
for s in it.product((1, -1), repeat=3):
    R = np.diag(s).astype(float); ok &= np.allclose(grad(X, R), 0); idx.setdefault(int(np.prod(s)), []).append(int((np.linalg.eigvalsh(hess(X, R)) < 0).sum()))
ok &= sorted(idx[1]) == [0, 1, 2, 3] and sorted(idx[-1]) == [0, 1, 2, 3]
Bx = sum(X[i, i] * E[i + 1] @ E[i + 4] for i in range(3)); limits = []
for Bs, Rf in ((Bas, Reven), (Cas, Rodd)):
    ok &= np.allclose(np.linalg.norm(Bs @ Bs.T @ Bx @ Bs - Bx @ Bs), 0)
    for _ in range(200):                     # gradient zero <=> eigenline of B_x; the flow ends in a corner
        q_ = randq(); v = Bs @ q_; ray = Bx @ v - (v @ Bx @ v) * v
        ok &= (np.linalg.norm(ray) < 1e-9) == (np.linalg.norm(grad(X, Rf(q_))) < 1e-9)
        m = Bs.T @ Bx @ Bs; qs = np.exp(8 * np.diag(m)) * q_; R = Rf(qs); limits.append(np.abs(np.abs(R) - np.eye(3)).max())
ok &= max(limits) < 1e-2
for _ in range(100):                         # isotropic: stationary iff R^2 = 1
    u = rng.normal(size=3); u /= np.linalg.norm(u); H = 1 * np.eye(3) - 2 * np.outer(u, u)
    ok &= np.allclose(grad(np.eye(3), H), 0) and np.allclose(grad(np.eye(3), -H), 0)
    R = randR(); ok &= (np.linalg.norm(grad(np.eye(3), R)) < 1e-9) == np.allclose(R @ R, np.eye(3))
    he = np.sort(np.linalg.eigvalsh(hess(np.eye(3), -H))); ok &= np.allclose(he[1:], 0) is False and (np.abs(he) < 1e-9).sum() == 2
report('os-7', ok, f"stationary points of tr(XR), X = diag(1,1.7,2.6): the eight corners, indices even {sorted(idx[1])}, odd {sorted(idx[-1])}; X = 1: R^2 = 1; clock flow ends in the corners")

# os-8
ok = True
for _ in range(60):
    Cm = rng.normal(size=(3, 3)); U, s, Vt = np.linalg.svd(Cm)
    BC = sum(Cm[i, a] * E[i + 1] @ E[a + 4] for i in range(3) for a in range(3)); w, W = np.linalg.eigh(BC)
    ok &= np.allclose(w[-1], s.sum()); v = W[:, -1]; pol = Vt.T @ U.T                     # maximiser of tr(C R)
    par = np.linalg.det(Cm) > 0; Bs, Rf = (Bas, Reven) if par else (Cas, Rodd)
    q_ = Bs.T @ v; ok &= abs(np.linalg.norm(q_) - 1) < 1e-9 and np.allclose(Rf(q_), pol)
report('os-8', ok, "conversion matrix C: top eigenvalue = sum of singular values, its line = octant of the polar rotation, chirality = sign det C")

# os-9
Gd = np.block([[np.zeros((3, 3)), -np.eye(3)], [np.eye(3), np.zeros((3, 3))]]); ok = True
Pm = lambda R: np.vstack([np.eye(3), -R]); proj = lambda A: A @ np.linalg.pinv(A)
for _ in range(60):
    R, S = randR(), randR(); ok &= np.allclose(proj(Gd @ Pm(R)), proj(Pm(-R.T)))
    ok &= np.allclose(-R.T, -R) == np.allclose(R @ R, np.eye(3))
    X = np.diag(rng.uniform(.2, 3, 3)); Bx = sum(X[i, i] * E[i + 1] @ E[i + 4] for i in range(3))
    form = np.block([[np.zeros((3, 3)), -X], [-X, np.zeros((3, 3))]]) / 2
    ok &= np.allclose((Gd @ Pm(R)).T @ form @ Gd @ Pm(R), -Pm(R).T @ form @ Pm(R)) and np.allclose(Pm(R).T @ form @ Pm(R), sym(X @ R))
    q1, q2 = randq(), randq(); Tn = num(T); pair = lambda u, v: u @ Tn @ v
    ok &= 6 - np.linalg.matrix_rank(np.hstack([Pm(Reven(q1)), Pm(Reven(q2))]), tol=1e-8) == 1
    ok &= np.linalg.matrix_rank(np.hstack([Pm(Reven(q1)), Pm(Rodd(q2))]), tol=1e-8) == 6 and abs(pair(Bas @ q1, Cas @ q2)) > 1e-9
    q3 = q2 - (q2 @ q1) * q1; ok &= np.linalg.matrix_rank(np.hstack([Pm(Reven(q1)), Pm(Rodd(q3))]), tol=1e-8) == 4 and abs(pair(Bas @ q1, Cas @ q3)) < 1e-9
report('os-9', ok, "G N_R = N_(-R^T), metric reversed; antipode iff R^2 = 1; same parity: planes meet in a line; opposite parity: transverse iff q.q' != 0")

# os-10
C8 = [sp.Matrix(s) / sp.sqrt(3) for s in it.product((1, -1), repeat=3)]
th_, ph_ = sp.symbols('theta phi'); nn = sp.Matrix([sp.sin(th_) * sp.cos(ph_), sp.sin(th_) * sp.sin(ph_), sp.cos(th_)])
def avS(p): return sp.integrate(sp.integrate(sp.expand(p(nn) * sp.sin(th_)), (ph_, 0, 2 * sp.pi)), (th_, 0, sp.pi)) / (4 * sp.pi)
def avC(p): return sum(p(n) for n in C8) / 8
ok = True
for d in range(4):
    for ex in it.product(range(d + 1), repeat=3):
        if sum(ex) == d: p = lambda n, ex=ex: n[0]**ex[0] * n[1]**ex[1] * n[2]**ex[2]; ok &= sp.simplify(avS(p) - avC(p)) == 0
four = [(sp.nsimplify(avC(p)), sp.simplify(avS(p))) for p in (lambda n: n[0]**4, lambda n: n[0]**2 * n[1]**2)]
ok &= four == [(sp.Rational(1, 9), sp.Rational(1, 5)), (sp.Rational(1, 9), sp.Rational(1, 15))]
for av in (avS, avC): ok &= all(sp.simplify(av(lambda n: (1 if i == j else 0) - 2 * n[i] * n[j]) - (sp.Rational(1, 3) if i == j else 0)) == 0 for i in range(3) for j in range(3))
k = sp.symbols('k1:4', real=True); L = sp.symbols('L', positive=True); K2 = sum(a**2 for a in k)
cube = sp.series(reduce(lambda a, b_: a * b_, [sp.cos(L * a / sp.sqrt(3)) for a in k]), L, 0, 6).removeO()
sph = 1 - L**2 * K2 / 6 + L**4 * K2**2 / 120
ok &= sp.expand(cube.coeff(L, 2) + K2 / 6) == 0 and sp.expand((cube - sph).coeff(L, 4) - (sum(a**4 for a in k) / 216 + sum(k[i]**2 * k[j]**2 for i, j in ((0, 1), (0, 2), (1, 2))) / 36 - K2**2 / 120)) == 0
aniso = sp.expand((cube - sph).coeff(L, 4) - (sp.Rational(1, 180) * K2**2 - sp.Rational(1, 108) * sum(a**4 for a in k))); ok &= aniso == 0
report('os-10', ok, "averages over the 8 corners and over the sphere agree up to degree 3 (hence D = 3<e_n d_n>, <1-2nn^T> = 1/3) and differ at degree 4: 1/9,1/9 against 1/5,1/15")

# os-11
z = sp.symbols('z'); ok = True
def gbin(m, r):                              # Gaussian binomial = Z2 Poincare polynomial of Gr(r, R^m)
    p = sp.Integer(1)
    for i in range(r): p = p * (1 - z**(m - i)) / (1 - z**(i + 1))
    return sp.expand(sp.cancel(p))
for m in (3, 6, 9):
    x = np.arange(1, m + 1) + rng.uniform(0, .4, m); poly = 0; cnt = {}
    for s in it.product((1, -1), repeat=m):
        d = np.array(s) * x; i_ = sum(1 for i in range(m) for j in range(i) if d[i] + d[j] > 0); cnt[i_] = cnt.get(i_, 0) + 1
    target = sp.Poly(sp.expand(2 * reduce(lambda a, b_: a * b_, [1 + z**i for i in range(1, m)])), z)
    ok &= all(cnt.get(i, 0) == target.coeff_monomial(z**i) for i in range(target.degree() + 1)) and sum(cnt.values()) == 2**m
    ok &= all(gbin(m, r).subs(z, 1) == comb(m, r) for r in range(m + 1))
dims = [(m * (m - 1) // 2, 2**(m - 1) - 1) for m in (3, 6, 9)]
ok &= dims == [(3, 3), (15, 31), (36, 255)]
report('os-11', ok, f"2^m corners = Poincare polynomial of O(m) at m = 3,6,9; Betti sum of Gr(N,m) = C(m,N); (planes, half-spinor sphere) dimensions {dims}")

# os-12
S_, r_ = sp.symbols('s rho', positive=True); V = sp.Function('U')(S_, r_); ok = True
lap = lambda u, r, l: sp.diff(r**2 * sp.diff(u, r), r) / r**2 - l * (l + 1) * u / r**2
for l, l2 in ((0, 0), (1, 0), (2, 3)):
    ok &= sp.simplify(S_ * r_ * (lap(V / (S_ * r_), S_, l) - lap(V / (S_ * r_), r_, l2)) - (sp.diff(V, S_, 2) - l * (l + 1) * V / S_**2 - sp.diff(V, r_, 2) + l2 * (l2 + 1) * V / r_**2)) == 0
tv, xv = np.array([.6, -.2, .9]), np.array([.4, 1.1, .3]); s0, r0 = np.linalg.norm(tv), np.linalg.norm(xv)
av = 0                                       # f(r) = exp(-r^2) r^2, Phi(r) = -(1 + r^2) exp(-r^2) / 2
for cb, w in zip(x8, w8):
    for a in p24:
        for g_ in p24:
            y2 = np.sum((tv + (Rz(a) @ Ry(cb) @ Rz(g_)).T @ xv)**2); av += w / 2 / 24**2 * y2 * np.exp(-y2)
Phi = lambda r: -(1 + r * r) * np.exp(-r * r) / 2
ok &= abs(av - (Phi(s0 + r0) - Phi(s0 - r0)) / (2 * s0 * r0)) < 1e-7
report('os-12', ok, f"radial equation with angular momenta; average of a spherical profile {av:.8f} = [Phi(s+rho) - Phi(s-rho)]/(2 s rho)")

# os-13
Fe, Fb = num(sp.Matrix.hstack(*f[1:])), num(sp.Matrix.hstack(*g[1:])); ok = True
nul = lambda A: A.shape[1] - int((np.linalg.svd(A)[1] > 1e-9).sum()); unitv = lambda: (lambda v: v / np.linalg.norm(v))(rng.normal(size=3))
crs = lambda v: np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
for case in ['generic'] * 10 + ['+', '-']:
    n_ = unitv(); k_ = unitv() if case == 'generic' else (n_ if case == '+' else -n_)
    Ps = sum(n_[i] * E[i + 1] - k_[i] * E[i + 4] for i in range(3)); tr = np.block([[k_, np.zeros(3)], [np.zeros(3), k_]])
    EB = rng.normal(size=6); lhs = np.linalg.norm(Ps @ (Fe @ EB[:3] + Fb @ EB[3:]))**2       # sum of the squares of the four conditions
    rhs = ((n_ + k_) @ EB[:3])**2 + ((n_ - k_) @ EB[3:])**2 + np.linalg.norm(np.cross(n_ - k_, EB[:3]))**2 + np.linalg.norm(np.cross(n_ + k_, EB[3:]))**2
    ok &= nul(Ps) == 4 and abs(lhs - rhs) < 1e-9 and nul(np.vstack([Ps @ np.hstack([Fe, Fb]), tr])) == (0 if case == 'generic' else 2)
    ok &= all(nul(np.vstack([Ps @ (Fe + s_ * Fb @ crs(k_)), k_])) == 0 for s_ in (1, -1))
report('os-13', ok, "four conditions on (E, B); no transverse solution for k != +-n, one field only for k = +-n; no Maxwell wave")

# os-14
ok = True; reached = 0
for S in ([1, 2, 4], [2, 2, 5], [3, 3, 3], [2, 0, 0], [1, 1, 0]):
    S = np.array(S, float); blocks = [S == s_ for s_ in sorted(set(S))]
    for _ in range(60):
        U, V = randR(), -randR(); C_ = U @ np.diag(S) @ V.T; Q_ = np.zeros((3, 3)); n_ = unitv()
        for bl in blocks:
            d = bl.sum(); o = np.linalg.qr(rng.normal(size=(d, d)))[0]; Q_[np.ix_(bl, bl)] = o if S[bl][0] == 0 else o @ np.diag(rng.choice([1., -1], d)) @ o.T
        R = V @ Q_ @ U.T; ok &= np.allclose(C_ @ R, (C_ @ R).T) and all(abs(np.linalg.norm((U.T @ n_)[bl]) - np.linalg.norm((V.T @ R @ n_)[bl])) < 1e-9 for bl in blocks)
        k_ = unitv(); a_n, a_k = U.T @ n_, V.T @ k_; match = all(abs(np.linalg.norm(a_n[bl]) - np.linalg.norm(a_k[bl])) < 1e-9 for bl in blocks); ok &= match == (len(blocks) == 1)
        if not match: a_k = np.zeros(3)
        for bl in blocks:
            if not match: v_ = rng.normal(size=bl.sum()); a_k[bl] = v_ / np.linalg.norm(v_) * np.linalg.norm(a_n[bl])
        Q_ = np.zeros((3, 3))
        for bl in blocks: w_ = (a_n - a_k)[bl]; Q_[np.ix_(bl, bl)] = np.eye(bl.sum()) - (2 * np.outer(w_, w_) / (w_ @ w_) if w_ @ w_ > 1e-20 else 0)
        R = V @ Q_ @ U.T; ok &= np.allclose(C_ @ R, (C_ @ R).T) and np.allclose(R @ n_, V @ a_k); reached += 1
report('os-14', ok, f"stationary octants keep the length in each singular block, and every direction with these lengths is reached ({reached} cases)")

# os-15
ok = True; X = np.diag([1., -1.7, 2.6]); Bx = sum(X[i, i] * E[i + 1] @ E[i + 4] for i in range(3)); lam, W_ = np.linalg.eigh(Bx)
Rbil = lambda v: np.array([[v @ E[i + 1] @ E[a + 4] @ v for i in range(3)] for a in range(3)]) / (v @ v)
for Bs in (Bas, Cas):
    v = Bs @ randq(); fl = lambda s_: Rbil(W_ @ np.diag(np.exp(s_ * lam / 2)) @ W_.T @ v); R = fl(0); Rd = (fl(1e-4) - fl(-1e-4)) / 2e-4
    ok &= np.abs(Rd - (X - R @ X @ R)).max() < 1e-6 and abs(np.trace(X @ Rd) - np.linalg.norm(Rd)**2 / 2) < 1e-6
for _ in range(50):
    Sg = np.diag(rng.choice([1., -1], 3)); R = randR() * rng.choice([1, -1]); ok &= (np.linalg.norm(grad(Sg, R)) < 1e-9) == np.allclose(Sg @ R @ Sg @ R, np.eye(3))
    w_ = unitv(); R = Sg @ (np.eye(3) - 2 * np.outer(w_, w_)); ok &= np.linalg.norm(grad(Sg, R)) < 1e-9
report('os-15', ok, "R' = X - R X R and f' = |R'|^2/2 from the spinor flow; X = S: stationary iff (S R)^2 = 1")

print(f"{'all checks pass' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}"); sys.exit(1 if FAILED else 0)
