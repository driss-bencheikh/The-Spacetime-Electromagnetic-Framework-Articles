"""Checks of the article: many bodies with one clock. hbar = c = 1.
cm-1: one clock: commutant of the permutations; examples with two clocks and with a complex clock.   cm-2: n+1 bodies: first-order law on R^{3n,3n}, energy, sharp bound by the network resistance.
cm-3: three springs, one may push.   cm-4: body energies.   cm-5: couplings that ran away in Part III.   cm-6: four charged bodies, light and electrostatic force, finite size.
cm-7: relativistic bodies on one clock.   cm-8: relativistic levels of two equal bodies.
"""
import sys, itertools
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm, sqrtm, null_space
rng = np.random.default_rng(5); bad = 0
def report(n, ok, txt):
    global bad; bad += not ok; print(('PASS ' if ok else 'FAIL ') + n + ': ' + txt, flush=True)
def run(f, z, T, n=200, tol=1e-10): return solve_ivp(f, (0, T), z, t_eval=np.linspace(0, T, n), rtol=tol, atol=tol, method='DOP853').y.T
def lap(k): N = len(k); return np.diag(k.sum(1)) - k
def strengths(N, lo=.3, hi=2.): k = np.triu(rng.uniform(lo, hi, (N, N)), 1); return k + k.T
def jac(m): N = len(m); u = np.sqrt(m / m.sum()); return null_space(u[None]).T  # rows: mass-scaled relative directions
# cm-1
dims = []
for N in range(2, 7):
    O = jac(np.ones(N)); R = [O @ np.eye(N)[list(p)] @ O.T for p in ([1, 0] + list(range(2, N)), list(range(1, N)) + [0])]; n = N - 1
    dims.append(int(n * n - np.linalg.matrix_rank(np.vstack([np.kron(np.eye(n), r) - np.kron(r.T, np.eye(n)) for r in R]), tol=1e-9)))
eta = np.diag([1., -1, -1, -1, 1, 1]); J = np.zeros((6, 6)); J[4, 5], J[5, 4] = -1, 1
def comp(u): return null_space((eta @ u)[None] if u.ndim == 1 else eta @ u)
def spl(u): B = null_space(np.vstack([(eta @ u), np.eye(6)[4], np.eye(6)[5]])); return B
u1, u2 = np.eye(6)[0], np.array([np.cosh(.8), np.sinh(.8), 0, 0, 0, 0]); O = jac(np.ones(3)); e = np.eye(2)
two = np.hstack([np.kron(spl(u1), e[:, [0]]), np.kron(spl(u2), e[:, [1]])]); eta2 = np.kron(eta, np.eye(2)); C3 = np.kron(np.eye(6), O @ np.eye(3)[[1, 2, 0]] @ O.T); T2 = np.kron(np.eye(6), O @ np.eye(3)[[1, 0, 2]] @ O.T)
inv = lambda U, A: np.linalg.matrix_rank(np.hstack([U, A @ U]), tol=1e-8) == U.shape[1]
ee = np.array([[0., -1], [1, 0]]); a, b = np.eye(6)[0], .5 * np.eye(6)[1]; w = np.hstack([(np.kron(a[:, None], e[:, [0]]) + np.kron(b[:, None], e[:, [1]])), (np.kron(a[:, None], e[:, [1]]) - np.kron(b[:, None], e[:, [0]]))])
cx = null_space(np.vstack([(eta2 @ w).T, np.kron(np.eye(6)[4:], np.eye(2))])); neg = lambda U: np.linalg.eigvalsh(U.T @ eta2 @ U).max() < 0
one = np.kron(spl(u2), np.eye(2)); JJ = np.kron(J, np.eye(2))
report('cm-1', dims == [1] * 5 and neg(two) and inv(two, JJ) and not inv(two, C3) and cx.shape[1] == 6 and neg(cx) and inv(cx, JJ) and inv(cx, C3) and not inv(cx, T2) and neg(one) and inv(one, C3) and inv(one, T2), f'commutant of the permutations of 2..6 bodies has dimension {dims}; two different clocks: definite, kept by the charge, not by permutations; complex clock: kept by cyclic permutations, not by exchanges; one clock: kept by all')
# cm-2
err = 0; sharp = 0; viol = 0
for N in range(2, 7):
    m = rng.uniform(.5, 3, N); k = strengths(N); L = lap(k); O = jac(m); Mi = np.diag(m**-.5); K = O @ Mi @ L @ Mi @ O.T; Om = np.real(sqrtm(K)); n = N - 1
    y0, p0 = rng.normal(size=(2, n, 3)); X = np.array([-np.linalg.solve(Om, p0), y0]); H = .5 * (p0**2).sum() + .5 * np.sum(y0 * (K @ y0)); err = max(err, abs(H - .5 * np.sum((Om @ X)**2)))
    r0 = Mi @ O.T @ y0; v0 = Mi @ O.T @ p0; Y = run(lambda t, z: np.r_[z[3 * N:], (-(L @ z[:3 * N].reshape(N, 3)) / m[:, None]).ravel()], np.r_[r0.ravel(), v0.ravel()], 30, 61, 1e-11)
    A = np.block([[np.zeros((n, n)), Om], [-Om, np.zeros((n, n))]]); Rm = np.linalg.pinv(L)
    for t, z in zip(np.linspace(0, 30, 61), Y):
        Xt = expm(A * t) @ np.vstack([X[0], X[1]]); err = max(err, abs(Mi @ O.T @ Xt[n:] - z[:3 * N].reshape(N, 3)).max())
        r = z[:3 * N].reshape(N, 3)
        for i, j in itertools.combinations(range(N), 2): R = Rm[i, i] + Rm[j, j] - 2 * Rm[i, j]; viol = max(viol, np.sum((r[i] - r[j])**2) / (2 * H * R))
    x = Rm[:, 0] - Rm[:, 1]; sharp = max(sharp, abs((x[0] - x[1])**2 / (x @ L @ x) / (Rm[0, 0] + Rm[1, 1] - 2 * Rm[0, 1]) - 1))
report('cm-2', err < 1e-7 and viol <= 1 and sharp < 1e-10, f'2 to 6 bodies, random masses and strengths: X\' = -(Omega x G)X gives Newton\'s motion and H = |Omega X|^2/2 to {err:.0e}; |r_a - r_b|^2/(2 H R_ab) at most {viol:.2f}, and 1 is reached to {sharp:.0e}')
# cm-3
agree = 0; push = 0
for _ in range(3000):
    k = rng.normal(size=3); kk = np.zeros((3, 3)); kk[0, 1], kk[0, 2], kk[1, 2] = k; kk += kk.T; m = rng.uniform(.3, 3, 3); O = jac(m); Mi = np.diag(m**-.5); pos = np.linalg.eigvalsh(O @ Mi @ lap(kk) @ Mi @ O.T).min() > 0; crit = k.sum() > 0 and k[0] * k[1] + k[0] * k[2] + k[1] * k[2] > 0; agree += pos == crit; push += pos and k.min() < 0
report('cm-3', agree == 3000 and push > 0, f'three bodies, 3000 random strengths and masses: bound iff sum > 0 and sum of products > 0 in {agree} cases; in {push} bound cases one pair pushes')
# cm-4
m = np.array([1., 2., 3.5]); M = m.sum(); ka = 1.3; O = jac(m); y, p = rng.normal(size=(2, 2, 3)); H = .5 * np.sum(p**2 + ka**2 * y**2); f = lambda y, p: .5 * ((O.T @ p)**2 + ka**2 * (O.T @ y)**2).sum(1); Ea = f(y, p); c, s = np.cos(2.), np.sin(2.); Eb = f(y * c + p * s / ka, p * c - y * ka * s)
gy = lambda a: ka**2 * np.outer(O[:, a], O[:, a] @ y); gp = lambda a: np.outer(O[:, a], O[:, a] @ p); br = lambda a, b: np.sum(gy(a) * gp(b) - gp(a) * gy(b)); L12 = y[0] @ p[1] - y[1] @ p[0]; th = lambda a, b: ka**2 * (O[:, a] @ O[:, b]) * (O[0, a] * O[1, b] - O[1, a] * O[0, b]) * L12
rat = 0
for _ in range(5000): yy, pp = rng.normal(size=(2, 2, 3)); rat = max(rat, (f(yy, pp) / ((1 - m / M) * .5 * np.sum(pp**2 + ka**2 * yy**2))).max())
report('cm-4', np.allclose(Ea, Eb) and np.isclose(Ea.sum(), H) and rat <= 1 and all(np.isclose(br(a, b), th(a, b)) for a, b in ((0, 1), (1, 2), (2, 0))) and abs(br(0, 1)) > 1e-3, f'one rate: body energies positive, constant, sum H, at most (1 - m_a/M) H (largest ratio {rat:.3f}); their bracket is the copy charge term of Part III, Theorem 7.17, here {br(0, 1):.3f}, not zero')
# cm-5
S4 = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.eye(2), np.zeros((2, 2))]]); grow = lambda Hm: np.linalg.eigvals(S4 @ Hm).real.max(); k1, k2 = 1., 3.; Om = np.diag([k1, k2]); r2 = np.sqrt(Om); B = np.array([[0., -1], [1, 0]]); bs = np.linspace(.05, 6, 240); g1 = []; g2 = []
for be in bs:
    g1.append(grow(np.block([[Om**2, be * B.T], [be * B, np.eye(2)]])))  # |p|^2/2 + y K y/2 + beta y1 p2 - ... : covariant derivative
    W = np.block([[Om, be * B.T], [be * B, Om]]); g2.append(grow(W))
g1, g2 = np.array(g1), np.array(g2); ins = (bs > k1 + .02) & (bs < k2 - .02); out = (bs < k1 - .02) | (bs > k2 + .02)
g = .4; full = np.linalg.eigvals(np.block([[np.zeros((2, 2)), np.eye(2)], [np.array([[-1, g], [-g, -1]]), np.zeros((2, 2))]])).real.max(); ph = np.linalg.eigvals(np.array([[0, 1.], [-1, 0]]) @ np.array([[1, g], [g, 1]])).real.max()
report('cm-5', g1[ins].min() > 1e-3 and g1[out].max() < 1e-6 and g2.max() < 1e-6 and full > .1 and ph < 1e-9, f'copy field, rates 1 and 3: as a covariant derivative it grows exactly for 1 < beta < 3 (rate up to {g1.max():.2f}); keeping the number of quanta: no growth up to beta = 6; coupling g x.y at one rate, g = {g}: growth {full:.2f} in the full frame, {ph:.0e} with one clock')
# cm-6: four bodies, form factor exp(-k^2 a^2/2), periodic box modes, light and longitudinal field
q0 = .7; ks = np.array([[i, j, l] for i in range(-2, 3) for j in range(-2, 3) for l in range(-2, 3) if (i, j, l) > (0, 0, 0)]) * q0; wk = np.linalg.norm(ks, axis=1); ff = np.exp(-wk**2 * .15)
pol = [];
for k in ks: n1 = np.cross(k, [1, .3, .2]); n1 /= np.linalg.norm(n1); pol.append((n1, np.cross(k, n1) / np.linalg.norm(k)))
K = np.repeat(ks, 4, axis=0); Om6 = np.repeat(wk, 4); F6 = np.repeat(ff, 4); Pol = np.array([v for a, b in pol for v in (a, b, a, b)]); sn = np.tile([0, 0, 1, 1], len(ks)).astype(bool); Mo = len(K); N = 4; ch = np.array([1.5, -1.5, 1., -1.]); ma = np.array([1., 2., 1.5, 3.]); k4 = strengths(4); L4 = lap(k4); gc = .25
def trig(r): ph = r @ K.T; return np.where(sn, np.sin(ph), np.cos(ph)), np.where(sn, np.cos(ph), -np.sin(ph))
def coul(r):
    ph = r @ ks.T; c, s = np.cos(ph), np.sin(ph); C, S = ch @ c, ch @ s; w = gc**2 * ff**2 / wk**2; U = .5 * np.sum(w * (C**2 + S**2)); return U, -(ch[:, None] * (-s * C + c * S) * w) @ ks
def rhs(t, z):
    r, p, q, pi = z[:12].reshape(4, 3), z[12:24].reshape(4, 3), z[24:24 + Mo], z[24 + Mo:]; f0, f1 = trig(r); A = gc * (f0 * q * F6) @ Pol; v = (p - ch[:, None] * A) / ma[:, None]; pv = v @ Pol.T; dp = ch[:, None] * gc * ((f1 * q * F6 * pv) @ K) - L4 @ r + coul(r)[1]; return np.r_[v.ravel(), dp.ravel(), pi, -Om6**2 * q + gc * F6 * (ch @ (f0 * pv))]
def ham(z):
    r, p, q, pi = z[:12].reshape(4, 3), z[12:24].reshape(4, 3), z[24:24 + Mo], z[24 + Mo:]; A = gc * (trig(r)[0] * q * F6) @ Pol; return np.sum((p - ch[:, None] * A)**2 / 2 / ma[:, None]) + .5 * np.sum(r * (L4 @ r)) + coul(r)[0] + .5 * np.sum(pi**2 + Om6**2 * q**2)
Y = run(rhs, np.r_[rng.normal(size=24), .2 * rng.normal(size=2 * Mo)], 40, 201, 1e-8); Hs = np.array([ham(z) for z in Y[::10]]); Rm = np.linalg.pinv(L4); rt = max(np.sum((Y[:, 3 * i:3 * i + 3] - Y[:, 3 * j:3 * j + 3])**2, 1).max() / (2 * Hs[0] * (Rm[i, i] + Rm[j, j] - 2 * Rm[i, j])) for i, j in itertools.combinations(range(4), 2)); cmin = min(coul(z[:12].reshape(4, 3))[0] for z in Y)
report('cm-6', np.ptp(Hs) / Hs[0] < 1e-5 and rt < 1 and cmin >= 0, f'four charged bodies of finite size, {Mo} modes of light and the electrostatic force, time 40: H constant to {np.ptp(Hs) / Hs[0]:.0e}; largest |r_a - r_b|^2 is {rt:.2f} of the bound; electrostatic energy with self-energies at least {cmin:.3f}')
# cm-7: M = sum sqrt(m^2 + q^2 + U/s), sum q = 0
def rel(m, k, r, q, T, tol=1e-11):
    s = np.sum(.5 / m); L = lap(k); eps = lambda r, q: np.sqrt(m**2 + (q**2).sum(1) + .5 * np.sum(r * (L @ r)) / s); n = len(m)
    def f(t, z): r, q = z[:3 * n].reshape(n, 3), z[3 * n:].reshape(n, 3); e = eps(r, q); return np.r_[(q / e[:, None]).ravel(), (-(L @ r) / s * np.sum(.5 / e)).ravel()]
    Y = run(f, np.r_[r.ravel(), q.ravel()], T, 401, tol); E = np.array([eps(z[:3 * n].reshape(n, 3), z[3 * n:].reshape(n, 3)) for z in Y]); return Y, E, s, L
m = np.array([1., 2., 1.5, .7]); k = strengths(4, .5, 1.5); r, q = rng.normal(size=(2, 4, 3)); q -= q.mean(0); Y, E, s, L = rel(m, k, 1.5 * r, 1.5 * q, 60); Mt = E.sum(1); D = Mt[0] - m.sum(); Rm = np.linalg.pinv(L); Ub = s * D * (D + 2 * m.min()); n = 4
rt = max(np.sum((Y[:, 3 * i:3 * i + 3] - Y[:, 3 * j:3 * j + 3])**2, 1).max() / (2 * Ub * (Rm[i, i] + Rm[j, j] - 2 * Rm[i, j])) for i, j in itertools.combinations(range(4), 2)); vm = max(np.linalg.norm(Y[:, 12 + 3 * a:15 + 3 * a], axis=1).__truediv__(E[:, a]).max() for a in range(4))
dv = []
for lam in (.02, .01):
    Y, E, s, L = rel(m, k * 1e0 * 1, lam * r, lam * q, 20); Z = run(lambda t, z: np.r_[(z[12:].reshape(4, 3) / m[:, None]).ravel(), (-L @ z[:12].reshape(4, 3)).ravel()], np.r_[lam * r.ravel(), lam * q.ravel()], 20, 401, 1e-12); dv.append(abs(Y - Z).max() / lam)
report('cm-7', np.ptp(Mt) < 1e-7 and Mt[0] > m.sum() and vm < 1 and rt < 1 and 3.5 < dv[0] / dv[1] < 4.5, f'four relativistic bodies: M = {Mt[0]:.2f} constant to {np.ptp(Mt):.0e}, rest masses {m.sum():.1f}; fastest body {vm:.3f} c; distances at most {rt:.2f} of the bound; difference from Newton falls by {dv[0] / dv[1]:.2f} when the speeds are halved')
# cm-8: radial l = 0, equal masses: M = 2 sqrt(m^2 + q^2 + (m kappa/2)^2 y^2)
m0, ka, h = 1., .8, .01; x = np.arange(1, 1600) * h; from scipy.linalg import eigh_tridiagonal
ev = eigh_tridiagonal(2 / h**2 + (m0 * ka / 2 * x)**2, -np.ones(len(x) - 1) / h**2, select='i', select_range=(0, 3))[0]; Mq = 2 * np.sqrt(m0**2 + ev); Nq = np.array([0, 2, 4, 6]); ex = np.sqrt(4 * m0**2 + 2 * m0 * ka * (2 * Nq + 3))
report('cm-8', abs(Mq - ex).max() < 1e-3, f'two equal bodies: M^2 = 4m^2 + 2 m kappa (2N + 3), computed levels N = 0, 2, 4, 6 agree to {abs(Mq - ex).max():.0e}; lowest level {Mq[0]:.3f} > 2m')
print(f'{8 - bad} PASS, {bad} FAIL'); sys.exit(bad > 0)
