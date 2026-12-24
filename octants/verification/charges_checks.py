"""Checks of the article: the test for one charge, two charges and the clock in a field. Metric diag(1,-1,-1,-1), F_{0i} = E_i, e/4pi = 1.
tc-1: test matrix 1 - dR: rank one for one charge, not for two.   tc-2: a charge plus light along its own rays passes the test with the same R.
tc-3: two charges at rest: R near a charge, far away (charge centre), far from a neutral pair.   tc-4: where R is infinite.
tc-5: |E.B| of two charges in uniform motion.   tc-6: what the derivatives up to order m determine, one to six charges.
tc-7: second derivatives in special positions.   tc-8: two pairs of charges with the same field and first derivatives.   tc-9: recovery of two charges.
tc-10: the clock of a charge from the field, u/rho = 4 pi A/e; when it has a common time.   tc-11: which four directions, and which observer: the groups.
tc-12: charges at rest: how many derivatives suffice, and the exception on a line through the point.
"""
import os; os.environ['OPENBLAS_NUM_THREADS'] = '1'
import sys
import numpy as np
import sympy as sp
from scipy.optimize import least_squares, brentq
from jets import total, jac, ranks, random_charges, table
rng = np.random.default_rng(55); eta = np.diag([1., -1, -1, -1]); I4 = np.eye(4); norm = np.linalg.norm; C = np.cross; bad = 0
def report(n, ok, txt):
    global bad; bad += not ok; print(('PASS ' if ok else 'FAIL ') + n + ': ' + txt)
def grad(g, X, h): return np.array([(-g(X + 2 * h * e) + 8 * g(X + h * e) - 8 * g(X - h * e) + g(X - 2 * h * e)) / 12 / h for e in I4])
def split(f, lam): E, B = f.real, f.imag; u = (E @ E + B @ B) / 2; return (C(E, B) + lam.real * E + lam.imag * B) / (u + abs(lam)**2 / 2)
def rule(fld, X, sg=1, h=1e-3):
    ref = np.sqrt(fld(X) @ fld(X) + 0j) * sg
    lam = lambda Y: (lambda l: l if (l * ref.conjugate()).real > 0 else -l)(np.sqrt(fld(Y) @ fld(Y) + 0j))
    G = grad(lambda Y: np.log(abs(lam(Y))), X, h); k = np.r_[1, split(fld(X), lam(X))]; return -2 * k / (k @ G)
def test(fld, X, sg=1, h=2e-3): D = np.array([grad(lambda Y: rule(fld, Y, sg, h)[i], X, h) for i in range(4)]); return I4 - D
def ret(X, z): s = brentq(lambda s: X[0] - s - norm(X[1:] - z(s)), X[0] - 4000, X[0], xtol=1e-14, rtol=1e-15); return s, np.r_[X[0] - s, X[1:] - z(s)]
def lw(X, W, e=1.):
    s, R = ret(X, W[0]); r = R[0]; n = R[1:] / r; V, A = W[1](s), W[2](s); k = 1 - n @ V; E = e * ((n - V) * (1 - V @ V) / (k**3 * r * r) + C(n, C(n - V, A)) / (k**3 * r)); return E + 1j * C(n, E)
line = lambda z0, v: (lambda s: np.array(z0) + np.array(v) * s, lambda s: np.array(v, float), lambda s: np.zeros(3))
z = lambda s: np.array([.5 * np.cos(.7 * s), .6 * np.sin(.4 * s), .3 * s]); W0 = (z, lambda s: np.array([-.35 * np.sin(.7 * s), .24 * np.cos(.4 * s), .3]), lambda s: np.array([-.245 * np.cos(.7 * s), -.096 * np.sin(.4 * s), 0.]))
W1, W2 = line([0, 0, 0], [.2, .1, 0]), line([1.5, .3, -.4], [-.3, 0, .25]); S1, S2 = line([0, 0, 0], [0, 0, 0]), line([2., 0, 0], [0, 0, 0])
sv = lambda A: (lambda s: s[1] / s[0])(np.linalg.svd(A, compute_uv=False)); pts = [np.r_[rng.uniform(-1, 1), rng.normal(size=3) * 2 + [1, 2, 0]] for _ in range(8)]
m1 = max(sv(test(lambda Y: lw(Y, W0), X)) for X in pts); m2 = min(sv(test(lambda Y: lw(Y, S1) + lw(Y, S2, .8), X)) for X in pts); m3 = min(sv(test(lambda Y: lw(Y, W1) + lw(Y, W2, -.8), X)) for X in pts)
report('tc-1', m1 < 1e-5 and min(m2, m3) > 1e-3, f"second singular value of 1 - dR over the first: one charge < {m1:.0e}; two at rest > {m2:.0e}; two moving > {m3:.0e}")

def ray(Y): x = Y[1:]; r = norm(x); n = x / r; st2 = 1 - n[2]**2; E = np.sin(Y[0] - r) * np.r_[n[0] * n[2], n[1] * n[2], n[2]**2 - 1] / st2 / r; return E + 1j * C(n, E)       # light along the rays of a charge at rest
fr = lambda Y: lw(Y, S1) + .7 * ray(Y); m = 0
for X in pts:
    dF = np.array([(fr(X + 1e-3 * e) * 8 - fr(X - 1e-3 * e) * 8 - fr(X + 2e-3 * e) + fr(X - 2e-3 * e)) / 12e-3 for e in I4]); mx = norm(np.r_[dF[0] + 1j * np.array([dF[2, 2] - dF[3, 1], dF[3, 0] - dF[1, 2], dF[1, 1] - dF[2, 0]]), dF[1, 0] + dF[2, 1] + dF[3, 2]]) / norm(dF)
    m = max(m, mx, norm(rule(fr, X) - np.r_[norm(X[1:]), X[1:]]) / norm(X), sv(test(fr, X)))
report('tc-2', m < 1e-5, f"charge plus light along its rays: Maxwell holds, same R, test passed, {m:.0e}")

n = np.array([.48, .6, .64]); q1, q2 = 1., .6; pair = lambda Y, a=q1, b=q2: lw(Y, S1, a) + lw(Y, S2, b); cen = q2 / (q1 + q2) * np.array([2., 0, 0]); off = []
for r in (20., 40., 80.): X = np.r_[0, cen + r * n]; R = rule(pair, X, 1, 1e-3 * r); off.append(norm(X[1:] - R[1:] - cen) * r)
near = []
for r in (.1, .05): X = np.r_[0, r * n]; near.append(norm(rule(pair, X, 1, 1e-3 * r) - np.r_[r, r * n]) / r**3)
dip = rule(lambda Y: pair(Y, 1, -1), np.r_[0, 401., 0, 0], -1, .4); ok = max(off) / min(off) < 1.1 and max(near) / min(near) < 1.2 and norm(abs(dip) - np.r_[1, 1, 0, 0] * 800 / 3) < .05
report('tc-3', ok, f"distance to the charge centre times r: {off[0]:.2f}, {off[1]:.2f}, {off[2]:.2f}; error near a charge over r^3: {near[0]:.2f}, {near[1]:.2f}; neutral pair on its axis: 2r/3")

E2 = lambda x, a, b: a * x / norm(x)**3 + b * (x - [2., 0, 0]) / norm(x - np.array([2., 0, 0]))**3
def rate(x, a, b, h=1e-3): E = E2(x, a, b); u = E / norm(E); return (np.log(norm(E2(x + h * u, a, b))) - np.log(norm(E2(x - h * u, a, b)))) / 2 / h
r0 = brentq(lambda r: rate(np.array([1., r, 0]), 1, 1), .3, 2); mid = max(abs(rate(np.array([1., r, 0]), 1, -1)) for r in (.3, 1., 3.)); e = 1e-2; an = brentq(lambda t: rate(np.array([1 + e * np.cos(t), e * np.sin(t), 0]), 1, 1, 1e-6), .3, 1.5)
report('tc-4', abs(r0 - 1 / np.sqrt(2)) < 1e-6 and mid < 1e-9 and abs(np.tan(an) - np.sqrt(8)) < 2e-2, f"R infinite: equal charges at distance 2a, circle of radius {r0:.6f} a in the middle plane and cone with tan = {np.tan(an):.3f} at the neutral point; opposite charges: middle plane")

m = 0
for X in pts:
    f = lw(X, W1, 1.) + lw(X, W2, -.8); d = []
    for W, e in ((W1, 1.), (W2, -.8)): R = ret(X, W[0])[1]; v = W[1](0); u = np.r_[1, v] / np.sqrt(1 - v @ v); rho = u @ eta @ R; d += [R, e / rho**3 * u]
    m = max(m, abs(abs(np.linalg.det(np.array(d))) - abs((f @ f).imag / 2)) / norm(f)**2)
report('tc-5', m < 1e-12, f"E.B = lam1 lam2/(rho1 rho2) det(R1,u1,R2,u2) up to sign, {m:.0e}")

T = {}; ok = True; numb = lambda m: (m + 1) * (m + 2) * (2 * m + 9) // 3; gap = 1
for m, Ns in ((0, (1, 2)), (1, (1, 2, 3)), (2, (1, 2, 3, 4)), (3, (1, 2, 4, 5, 6))):
    for N in Ns:
        r, K, lo, hi = ranks(random_charges(rng, N, m + 2), m, m + 2); see = [float(np.abs(K[:, :, ix]).max()) < 1e-9 for ix in ([1, 2, 3], [0], [4, 5, 6], [7, 8, 9])]; T[m, N] = r, ''.join(c for c, s in zip('Reva', see) if s); ok &= hi < 1e-12; gap = min(gap, lo)
exp = {(0, 1): (5, ''), (0, 2): (6, ''), (1, 1): (11, 'R'), (1, 2): (22, 'R'), (1, 3): (22, ''), (2, 1): (15, 'Reva'), (2, 2): (30, 'Reva'), (2, 3): (45, 'Reva'), (2, 4): (52, ''), (3, 1): (18, 'Reva'), (3, 2): (36, 'Reva'), (3, 4): (72, 'Reva'), (3, 5): (90, 'Reva'), (3, 6): (100, '')}
report('tc-6', ok and T == exp and [numb(m) for m in range(4)] == [6, 22, 52, 100], "rank and what is fixed, by (order, charges): " + ', '.join(f"{k}: {v[0]} {v[1] or '-'}" for k, v in T.items()) + f"; smallest nonzero singular value {gap:.0e}")

ok = True; out = []
for name in ('same ray', 'opposite sides', 'at rest', 'same velocity'):
    P = random_charges(rng, 2, 4)
    if name == 'same ray': P[1, 1:4] = 1.7 * P[0, 1:4]
    if name == 'opposite sides': P[1, 1:4] = -1.3 * P[0, 1:4]
    if name == 'at rest': P[:, 4:] = 0
    if name == 'same velocity': P[:, 7:] = 0; P[1, 4:7] = P[0, 4:7]
    r, K, lo, hi = ranks(P, 2, 4); ok &= np.abs(K[:, :, :10]).max() < 1e-9 and hi < 1e-12; out.append(f'{name} {r}')
report('tc-7', ok, "second derivatives, two charges, R, e, v and acceleration fixed in each case; rank: " + ', '.join(out))

P = np.array([[1, 1, 0, 0, .2, .1, 0, 0, .1, 0, 0, 0, 0], [-1, 0, 1, .5, -.1, 0, .2, 0, 0, 0, 0, 0, 0]])
Q = np.array([[2.51883, 1.05089, -.03008, -.01966, -.15605, .0527, -.03868, .32503, .17585, .06858, .65446, -.12785, -.1035], [-1.09517, .07773, .93234, .45, .03034, -.18682, .13132, -.24997, .27882, .13616, .39344, -.52256, -.29794]])
o = dict(x_scale='jac', max_nfev=300, ftol=1e-15, xtol=1e-15, gtol=1e-15); y = total(P, 1, 3); s = least_squares(lambda p: total(p, 1, 3) - y, Q.ravel(), jac=lambda p: jac(p, 1, 3), **o); Q = s.x.reshape(2, 13); eq = norm(s.fun) / norm(y)
Y = total(np.c_[P, np.zeros((2, 3))], 2, 4); D = Q[:, 1:4]; free = np.r_[0, 4:16, 16, 20:32]; low = np.inf
def full(p): A = np.zeros(32); A[free] = p; A[[1, 2, 3]] = D[0]; A[[17, 18, 19]] = D[1]; return A
for i in range(10):
    p0 = np.c_[Q, np.zeros((2, 3))].ravel()[free]; p0 = p0 + (i > 0) * rng.normal(size=26) * .3; low = min(low, norm(least_squares(lambda p: total(full(p), 2, 4) - Y, p0, jac=lambda p: jac(full(p), 2, 4)[:, free], **{**o, 'max_nfev': 80}).fun) / norm(Y))
report('tc-8', eq < 1e-12 and norm(D[0] - P[0, 1:4]) > .05 and norm(D[1] - P[1, 1:4]) > .1 and max(norm(q[4:7]) for q in Q) < .3 and low > 1e-3, f"second pair at {np.round(D[0], 3)}, {np.round(D[1], 3)}: same F and dF to {eq:.0e}; second derivatives differ by at least {low:.1e} (best of 10 fits)")

hit = 0; w = 0
for i in range(8):
    P = random_charges(rng, 2, 4); y = total(P, 2, 4); s = least_squares(lambda p: total(p, 2, 4) - y, (P * (1 + .1 * rng.normal(size=P.shape))).ravel(), jac=lambda p: jac(p, 2, 4), **{**o, 'max_nfev': 200}); q = s.x.reshape(2, 16)
    if norm(s.fun) < 1e-10 * norm(y): hit += 1; w = max(w, norm(q[:, :10] - P[:, :10]) / norm(P[:, :10]))
report('tc-9', hit >= 6 and w < 1e-7, f"two moving charges recovered from the second derivatives at one point, start 10 per cent off: {hit} of 8 runs converge, largest error in e, R, v, a {w:.0e}")

m = 0; X0 = pts[0]
def clock(Y): s, R = ret(Y, W0[0]); v = W0[1](s); return np.r_[1, v] / np.sqrt(1 - v @ v)
for X in pts:
    R = rule(lambda Y: lw(Y, W0), X); A = test(lambda Y: lw(Y, W0), X); s, R0 = ret(X, W0[0]); u = clock(X); rho = u @ eta @ R0; q = A @ I4[0] / (eta @ R)[0]; m = max(m, norm(q - u / rho) * rho)                         # q = 4 pi A_LW / e
    du = np.array([grad(lambda Y: (eta @ clock(Y))[j], X, 1e-3) for j in range(4)]).T; v, a = W0[1](s), W0[2](s); g = 1 / np.sqrt(1 - v @ v); acc = np.r_[g**4 * (v @ a), g * g * a + g**4 * (v @ a) * v]
    m = max(m, norm(du - np.outer(eta @ R0, eta @ acc) / rho))
report('tc-10', m < 1e-5, f"u/rho from the second derivatives; d_mu u_nu = R_mu a_nu/rho; {m:.0e}")

g6 = np.diag([1., 1, 1, -1, -1, -1]); gen = [];
for i in range(6):
    for j in range(i + 1, 6): M = np.zeros((6, 6)); M[i, j] = 1; M[j, i] = -1; gen.append(M @ g6)
def ker(*fs): A = np.array([np.concatenate([np.ravel(f(M)) for f in fs]) for M in gen]).T; _, s, V = np.linalg.svd(A); return [sum(c * M for c, M in zip(v, gen)) for v in V[(s > 1e-9).sum():]]
fixd = lambda L: 6 - np.linalg.matrix_rank(np.vstack(L), tol=1e-9)
b = np.zeros((6, 6)); b[0, 1], b[1, 0] = -1, 1; al = .8; u = np.r_[0, 0, np.cosh(al), np.sinh(al) * np.array([.6, 0, .8])]; cb, cu = (lambda M: M @ b - b @ M), (lambda M: M @ u); Lb, Lu, Lbu = ker(cb), ker(cu), ker(cb, cu)
trip = np.array([I for I in (np.eye(6)[0], np.eye(6)[1], u)]); ct = lambda M: (np.eye(6) - trip.T @ trip @ g6) @ M @ trip.T; Lt, Ltu = ker(ct), ker(ct, cu)
got = [len(Lb), fixd(Lb), len(Lu), fixd(Lu), len(Lbu), len(Lt), len(Ltu)]; ok = got == [7, 0, 10, 1, 4, 6, 4] and np.linalg.matrix_rank(np.array([M.ravel() for M in Lbu + Ltu]), tol=1e-9) == 4 and np.allclose(trip @ g6 @ trip.T, np.eye(3))
report('tc-11', ok, f"stabilisers in so(3,3): charge {got[0]}, observer {got[2]}, both {got[4]} = the stabiliser of (temporal triple, clock in it); vectors fixed by the charge's stabiliser: {got[1]}")
# charges at rest: sum_j w_j h(y_j) = 0 for harmonic h of degree 1..m+1, y = p/|p|^2, w = q/|p|
def derivs(ps, qs, m):                                        # exact derivatives of the field at 0, orders 0..m
    X = sp.symbols('x1:4'); f = sum(q / sp.sqrt(sum((x - c)**2 for x, c in zip(X, p))) for p, q in zip(ps, qs)); return [[sp.simplify(sp.diff(f, *([X[0]] * i + [X[1]] * j + [X[2]] * (l - i - j))).subs(dict(zip(X, (0, 0, 0))))) for i in range(l + 1) for j in range(l + 1 - i)] for l in range(1, m + 2)]
Ra = sp.Rational; nn = (Ra(3, 13), Ra(4, 13), Ra(12, 13)); at = lambda d: [c * d for c in nn]
da, db = derivs([at(1), at(Ra(2, 3))], [1, Ra(8, 9)], 3), derivs([at(Ra(4, 5)), at(Ra(1, 2))], [Ra(128, 75), Ra(1, 12)], 3); same = [a == b for a, b in zip(da, db)]
nul = [q @ np.array([1, 1j * np.cos(t), 1j * np.sin(t)]) for q in (np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(3)) for t in np.linspace(0, 6, 12)]
ev = lambda Y, ls: np.array([[g((n @ y)**l) for n in nul for l in ls for g in (np.real, np.imag)] for y in Y])
ok = same == [True, True, True, False]; cnt = [0, 0]
while min(cnt) < 5 or sum(cnt) < 600:                         # four different places with small integer coordinates: special positions are frequent
    Y = rng.integers(-2, 3, size=(4, 3)).astype(float)
    if rng.random() < .02: Y = np.outer(rng.permutation([-2., -1, 1, 2, 3])[:4], rng.integers(1, 3, size=3))
    if min(norm(Y, axis=1)) == 0 or len({tuple(y) for y in Y}) < 4: continue
    line = np.linalg.matrix_rank(Y) == 1; cnt[int(line)] += 1; ok &= np.linalg.matrix_rank(ev(Y, (1, 2, 3)), tol=1e-9) == (3 if line else 4)
for N in (2, 3):                                              # on a ray: 2N places, order 2N-1 suffices, 2N-2 does not; the same for masses with the tide
    Y = np.outer(1 + np.arange(2 * N) / 3, [.6, 0, .8])
    for l0 in (1, 2): ok &= np.linalg.matrix_rank(ev(Y, range(l0, l0 + 2 * N)), tol=1e-9) == 2 * N and np.linalg.matrix_rank(ev(Y, range(l0, l0 + 2 * N - 1)), tol=1e-9) == 2 * N - 1
report('tc-12', ok, f"charges at rest: two pairs on a ray agree up to second derivatives, not third: {same}; {cnt[0]} other configurations: second derivatives suffice; {cnt[1]} on a line: they do not")
print('all checks pass' if not bad else f'{bad} FAIL'); sys.exit(bad > 0)
