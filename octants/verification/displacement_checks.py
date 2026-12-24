"""Checks of the article: rules from a field to a displacement. Metric diag(1,-1,-1,-1), F_{0i} = E_i, e/4pi = 1 where not stated.
fd-1: polynomial rules F -> vector of degree 1 to 5: none; control F F -> symmetric tensors: 3.
fd-2: what the stabiliser of F fixes: nothing (F not null), two light-like lines, one vector (F null).
fd-3: linear rules with m derivatives, m = 0..4: 0, 2, 0, 2, 0, and all of them vanish on plane waves in empty space.
fd-4: rules quadratic in the field with one derivative, on empty-space fields: exactly two, the gradients of the two invariants.
fd-5: moving charge: R = -2k/(k.d log lam) is the displacement from the retarded position, w = F.d log lam / 2, F = R ^ w; no change for F -> 5F.
fd-6: random simple F and random gradient: the pair (R, w) with F = R ^ w, R.g = -2, w.g = 0, R null along k is unique.
fd-7: second derivatives: velocity, rest-frame distance and size of the charge.
fd-8: first derivatives are not enough for these: the map from the data of the charge to (F, dF) has a kernel of dimension two, which changes e and leaves R.
fd-9: the second light direction: advanced position for uniform motion.
fd-10: covariance: the rule applied to the boosted field gives the boosted displacement.
fd-11: field in empty space with straight rays: R = 2k/div k (point charge, twisted charge).
"""
import sys
from itertools import combinations_with_replacement as cwr, product
import numpy as np
from scipy.optimize import brentq
from scipy.linalg import expm
rng = np.random.default_rng(334); eta = np.diag([1., -1, -1, -1]); I4 = np.eye(4); norm = np.linalg.norm; C = np.cross; bad = 0
def report(n, ok, txt):
    global bad; bad += not ok; print(('PASS ' if ok else 'FAIL ') + n + ': ' + txt)
gens = []                                                       # Lorentz algebra on upper-index vectors
for i in range(1, 4): K = np.zeros((4, 4)); K[0, i] = K[i, 0] = 1; gens.append(K)
for i, j in ((1, 2), (2, 3), (3, 1)): J = np.zeros((4, 4)); J[i, j], J[j, i] = -1, 1; gens.append(J)
pairs = [(a, b) for a in range(4) for b in range(a + 1, 4)]
def form(c):
    F = np.zeros((4, 4))
    for x, (a, b) in zip(c, pairs): F[a, b], F[b, a] = x, -x
    return F
vec = lambda F: np.array([F[a, b] for a, b in pairs])
def onF(X): return np.array([vec(-X.T @ form(e) - form(e) @ X) for e in np.eye(6)]).T      # action on lower-index two-forms
rF = [onF(X) for X in gens]; rV = gens; rP = [-X.T for X in gens]                           # P: derivatives (lower index)
null = lambda A, t=1e-9: (lambda s: A.shape[1] - int((s > t * max(1, s[0])).sum()))(np.linalg.svd(A, compute_uv=False)) if A.size else A.shape[1]
def symp(r, d):                                                  # action on the d-th symmetric power (monomials)
    n = r.shape[0]
    if d == 0: return np.zeros((1, 1))
    mon = list(cwr(range(n), d)); ix = {m: k for k, m in enumerate(mon)}; M = np.zeros((len(mon),) * 2)
    for c, m in enumerate(mon):
        for p in range(d):
            for a in range(n):
                if r[a, m[p]]: M[ix[tuple(sorted(m[:p] + (a,) + m[p + 1:]))], c] += r[a, m[p]]
    return M
def hom(src, tgt):                                               # dim of equivariant linear maps, by a random element of the normal equations
    n, m = src[0].shape[0], tgt[0].shape[0]; A = sum((lambda D: D.T @ D)(np.kron(np.eye(n), t) - np.kron(s.T, np.eye(m))) for s, t in zip(src, tgt)); w = np.linalg.eigvalsh(A); return int((w < 1e-8).sum())
dims = [hom([symp(r, d) for r in rF], rV) for d in (1, 2, 3, 4, 5)] ; ctl = hom([symp(r, 2) for r in rF], [symp(r, 2) for r in rV])
report('fd-1', dims == [0] * 5 and ctl == 3, f"polynomial rules of degree 1..5: {dims}; control, quadratic to symmetric tensors: {ctl}")

def EBform(E, B): F = np.zeros((4, 4)); F[0, 1:] = E; F[1:, 0] = -E; F[1:, 1:] = -np.array([[0, B[2], -B[1]], [-B[2], 0, B[0]], [B[1], -B[0], 0]]); return F
def stab(F): A = np.array([vec(-X.T @ F - F @ X) for X in gens]).T; _, s, Vt = np.linalg.svd(A); return [sum(c * X for c, X in zip(v, gens)) for v in Vt[(s > 1e-9).sum():]]
def split(f, lam): E, B = f.real, f.imag; u = (E @ E + B @ B) / 2; return (C(E, B) + lam.real * E + lam.imag * B) / (u + abs(lam)**2 / 2)
ok = True
for _ in range(50):
    E, B = rng.normal(size=(2, 3)); st = stab(EBform(E, B)); f = E + 1j * B; l = np.sqrt(f @ f); ok &= len(st) == 2 and null(np.vstack(st)) == 0
    lines = [np.r_[1, split(f, s * l)] for s in (1, -1)]; ok &= all(abs(k @ eta @ k) < 1e-9 and all(np.linalg.matrix_rank(np.c_[k, X @ k], tol=1e-7) == 1 for X in st) for k in lines)
    ev = np.linalg.eig(sum(rng.normal() * X for X in st)); ok &= sum(abs(ev[0].imag) < 1e-9) == 2          # exactly two real invariant lines
    n = E / norm(E); B0 = C(n, B); B0 *= norm(E) / norm(B0); st = stab(EBform(E, B0)); N = np.vstack(st); k = np.r_[1, C(E, B0) / (E @ E)]; ok &= len(st) == 2 and null(N) == 1 and norm(N @ k) < 1e-8
report('fd-2', ok, "F not null: no fixed vector, exactly two fixed lines, both light-like; F null: one fixed vector, along E x B (50 fields)")

lin = [hom([np.kron(symp(p, m), np.eye(6)) + np.kron(np.eye(symp(p, m).shape[0]), r) for p, r in zip(rP, rF)], rV) for m in range(5)]
ok = lin == [0, 2, 0, 2, 0]; star = lambda F: EBform(-F_B(F), F_E(F)); F_E = lambda F: F[0, 1:]; F_B = lambda F: np.array([-F[2, 3], F[1, 3], -F[1, 2]])
for _ in range(20):
    k = rng.normal(size=3); k /= norm(k); E = C(k, rng.normal(size=3)); F = EBform(E, C(k, E)); p = np.r_[1, k]; ok &= norm(p @ F) + norm(p @ star(F)) < 1e-12
report('fd-3', ok, f"linear rules with 0..4 derivatives: {lin}; the two basic ones are p.F and p.*F and vanish on waves")

def onJ(p, r): return np.kron(p, np.eye(6)) + np.kron(np.eye(4), r)                         # d_a F_bc, index a first
cons = []
for nu in range(4):
    for S in (lambda F: F, star):
        row = np.zeros(24)
        for a in range(4):
            for q in range(6): row[6 * a + q] = eta[a, a] * S(form(np.eye(6)[q]))[a, nu]
        cons.append(row)
_, s, Vt = np.linalg.svd(np.array(cons)); Jb = Vt[(s > 1e-9).sum():].T
rJ = [Jb.T @ onJ(p, r) @ Jb for p, r in zip(rP, rF)]; ok = Jb.shape[1] == 16 and all(norm(onJ(p, r) @ Jb - Jb @ q) < 1e-9 for p, r, q in zip(rP, rF, rJ))
q2 = hom([np.kron(j, np.eye(6)) + np.kron(np.eye(16), r) for j, r in zip(rJ, rF)], rP); report('fd-4', ok and q2 == 2, f"first derivatives of a field in empty space: {Jb.shape[1]} numbers; quadratic rules with one derivative: {q2}")

w1, w2 = .7, .4
z = lambda s: np.array([.5 * np.cos(w1 * s), .6 * np.sin(w2 * s), .3 * s + .2 * np.sin(s)]); v = lambda s: np.array([-.5 * w1 * np.sin(w1 * s), .6 * w2 * np.cos(w2 * s), .3 + .2 * np.cos(s)])
a = lambda s: np.array([-.5 * w1**2 * np.cos(w1 * s), -.6 * w2**2 * np.sin(w2 * s), -.2 * np.sin(s)]); u0 = np.array([.3, .1, -.5]); W0 = (z, v, a); W1 = (lambda s: u0 * s, lambda s: u0, lambda s: 0 * u0)
def ret(X, W): s = brentq(lambda s: X[0] - s - norm(X[1:] - W[0](s)), X[0] - 400, X[0], xtol=1e-14, rtol=1e-15); return s, np.r_[X[0] - s, X[1:] - W[0](s)]
def field(X, W=W0, e=1.):
    s, R = ret(X, W); r = R[0]; n = R[1:] / r; V, A = W[1](s), W[2](s); k = 1 - n @ V; E = e * ((n - V) * (1 - V @ V) / (k**3 * r * r) + C(n, C(n - V, A)) / (k**3 * r)); return E + 1j * C(n, E)
def grad(g, X, h): return np.array([(-g(X + 2 * h * e) + 8 * g(X + h * e) - 8 * g(X - h * e) + g(X - 2 * h * e)) / 12 / h for e in I4])   # lower index
def rule(fld, X, sg=1, h=1e-3):
    lam = lambda Y: np.sqrt((fld(Y) @ fld(Y)).real); G = grad(lambda Y: np.log(lam(Y)), X, h); f = fld(X); k = np.r_[1, split(f, complex(sg * lam(X)))]; return -2 * k / (k @ G), G, f, lam(X)
wed = lambda R, w: np.outer(eta @ R, eta @ w) - np.outer(eta @ w, eta @ R); pts = [np.r_[rng.uniform(-3, 3), rng.normal(size=3) * 3] for _ in range(12)]; m = m5 = 0
for X in pts:
    s, R0 = ret(X, W0); h = 1e-3 * R0[0]; R, G, f, l = rule(field, X, 1, h); F = EBform(f.real, f.imag); w = .5 * eta @ (F @ (eta @ G)); m = max(m, norm(R - R0) / norm(R0), norm(F - wed(R, w)) / norm(F), abs(R @ eta @ w / l - 1), abs(w @ G) / norm(w) / norm(G))
    m5 = max(m5, norm(rule(lambda Y: 5 * field(Y), X, 1, h)[0] - R) / norm(R)); m5 = max(m5, norm(rule(lambda Y: field(Y, e=-1.), X, -1, h)[0] - R) / norm(R))
report('fd-5', m < 1e-7 and m5 < 1e-9, f"accelerated charge: R = displacement from the charge, F = R ^ w, relative error {m:.1e}; same R for 5e and for -e")

ok = True
for _ in range(200):
    k = np.r_[1, rng.normal(size=3)]; k[1:] /= norm(k[1:]); p = rng.normal(size=4); F = wed(k, p); G = rng.normal(size=4); R = -2 * k / (k @ G); l = k @ eta @ p
    w = .5 * eta @ (F @ (eta @ G)); ok &= norm(F - wed(R, w)) < 1e-9 * (1 + norm(F)) * (1 + norm(R) * norm(w)) and abs(R @ G + 2) < 1e-9 and abs(w @ G) < 1e-8 * (1 + norm(w)) and norm(R @ F + l * eta @ R) < 1e-7 * (1 + norm(R))
    A = np.array([vec(wed(R, e)) for e in I4]).T; ok &= null(np.vstack([A, G])) == 0
report('fd-6', ok, "random simple fields and gradients: F = R ^ w with R.g = -2, w.g = 0; w unique (200 cases)")

m = 0
for X in pts:
    s, R0 = ret(X, W0); h = 1e-3 * R0[0]; Rf = lambda Y: rule(field, Y, 1, h)[0]; D = np.array([grad(lambda Y: Rf(Y)[i], X, h) for i in range(4)]); A = I4 - D; y = np.r_[1, 0, 0, 0]
    uq = A @ y / (y @ eta @ Rf(X)); q = 1 / np.sqrt(uq @ eta @ uq); u = uq * q; V = v(s); g = 1 / np.sqrt(1 - V @ V); e = rule(field, X, 1, h)[3] * q * q
    m = max(m, norm(u - g * np.r_[1, V]) / g, abs(e - 1), norm(A - np.outer(uq, eta @ Rf(X))) / norm(A), abs(np.trace(D) - 3))
report('fd-7', m < 1e-5, f"second derivatives: velocity, distance rho and e of the charge recovered, largest error {m:.1e}")

def data(p):                                                     # (F, dF) at a point from n, r, v, a, jerk, e; worldline as a cubic near the retarded time
    r = p[0]; th, ph = p[1:3]; n = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]); V, A, Jk, e = p[3:6], p[6:9], p[9:12], p[12]
    W = (lambda s: V * s + A * s * s / 2 + Jk * s**3 / 6, lambda s: V + A * s + Jk * s * s / 2, lambda s: A + Jk * s)
    def fl(X):
        s = 0.; 
        for _ in range(30): d = X[1:] - W[0](s); s -= (X[0] - s - norm(d)) / (-1 + d @ W[1](s) / norm(d))
        d = X[1:] - W[0](s); rr = norm(d); nn = d / rr; VV, AA = W[1](s), W[2](s); k = 1 - nn @ VV; E = e * ((nn - VV) * (1 - VV @ VV) / (k**3 * rr * rr) + C(nn, C(nn - VV, AA)) / (k**3 * rr)); return np.r_[E, C(nn, E)]
    X = np.r_[r, r * n]; return np.r_[fl(X), grad(fl, X, 2e-3).ravel()]
ks = []; gap = []; mR = 0; me = 1
for _ in range(5):
    p = np.r_[rng.uniform(1, 2), rng.uniform(.6, 2.4), rng.uniform(-2, 2), rng.normal(size=3) * .2, rng.normal(size=3) * .3, rng.normal(size=3) * .3, 1.]
    J = np.array([(-data(p + 2e-3 * e) + 8 * data(p + 1e-3 * e) - 8 * data(p - 1e-3 * e) + data(p - 2e-3 * e)) / 12e-3 for e in np.eye(13)]).T; _, s, Vt = np.linalg.svd(J / norm(J, axis=0)); ks.append(int((s < 1e-6 * s[0]).sum())); gap.append((s[-3] / s[0], s[-2] / s[0])); K0 = Vt[-ks[-1]:] / norm(J, axis=0); mR = max(mR, norm(K0[:, :3]) / norm(K0)); me = min(me, norm(K0[:, 12]) / norm(K0))
report('fd-8', ks == [2] * 5 and mR < 1e-6 and me > 1e-3, f"13 data of the charge -> (F, dF): kernel dimension {ks[0]} in five cases (singular values {min(g[0] for g in gap):.0e} against {max(g[1] for g in gap):.0e}); it changes e but not R")

m = 0
for X in pts[:6]:
    R = rule(lambda Y: field(Y, W1), X, -1, 1e-3 * ret(X, W1)[1][0])[0]; ev = X - R; m = max(m, norm(ev[1:] - u0 * ev[0]) / norm(R), abs(R @ eta @ R) / norm(R)**2); m += R[0] > 0
report('fd-9', m < 1e-7, f"uniform motion, other light direction: R leads to the advanced position of the charge, {m:.1e}")

m = 0
for X in pts[:6]:
    L = expm(sum(rng.normal() * .4 * G for G in gens)); Li = np.linalg.inv(L)
    def fb(Y): f = field(Li @ Y); F = Li.T @ EBform(f.real, f.imag) @ Li; return F_E(F) + 1j * F_B(F)
    h = 1e-3 * ret(X, W0)[1][0]; m = max(m, norm(rule(fb, L @ X, 1, h)[0] - L @ rule(field, X, 1, h)[0]) / norm(L @ ret(X, W0)[1]))
report('fd-10', m < 1e-7, f"boosted and rotated field: the rule gives the transformed displacement, {m:.1e}")

m = 0; a0 = np.array([0, 0, 1.])
def ring(X): c = X[1:] - 1j * a0; rc = np.sqrt(c @ c + 0j); rc = rc if rc.real > 0 else -rc; return c / rc**3, 1 / rc**2
for X in pts[:8]:
    X = X + np.r_[0, 0, 0, .3 * np.sign(X[3])]
    for fl in (lambda Y: (lambda f: (f, np.sqrt((f @ f).real) + 0j))(field(Y)), ring):
        k = lambda Y: split(*fl(Y)); h = 3e-4 * (ret(X, W0)[1][0] if fl is not ring else 1); G = grad(lambda Y: np.log(abs(fl(Y)[1])), X, h); dk = sum(grad(lambda Y: k(Y)[i], X, h)[i + 1] for i in range(3)); K = np.r_[1, k(X)]; m = max(m, abs(-2 / (K @ G) * dk / 2 - 1))
report('fd-11', m < 1e-6, f"straight rays in empty space: R = 2k/div k, {m:.1e}")
print('all checks pass' if not bad else f'{bad} FAIL'); sys.exit(bad > 0)
