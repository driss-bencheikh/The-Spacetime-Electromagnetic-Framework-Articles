"""Checks of the article: couplings that keep the energy. eta = diag(1,1,1,-1,-1,-1), X = (x, y), G = pairing, D = d/dtau + b, b in so(3,3).
sc-1: the identity for the change of the energy along any lapse, connection and measure.   sc-2: compact connections, any strength and time dependence: safe with Hooke's term, unsafe in the square.
sc-3: a rotation of two times (the charge of matter): the square grows, Hooke's form does not.   sc-4: a dynamical lapse and gauge variable: E+ constant, also at resonance; g phi eta grows.
sc-5: free fall in Schwarzschild: the energy of the falling body's measure is constant.   sc-6: an accelerated body: growth at most exp(2 a tau), attained; Fermi-Walker transport: none.
sc-7: phase space: every coupling that commutes with E+ (mixing, quartic, time-dependent) keeps E+.   sc-8: the split of g x.y into a safe and a dangerous part.
sc-9: boosts and E+ generate su(3,3), 35 generators, orbits of dimension 11.   sc-10: first-order test for a nonlinear coupling: change of E+ independent of eps for eta^2, small for its average.
sc-11: unequal rates: Hooke's form is bounded iff beta is not between the rates; the square iff beta^2 != k1 k2.   sc-12: both halves safe for confining nonlinear H1(x) - H2(y).
"""
import sys
import numpy as np
from scipy.linalg import expm
from scipy.integrate import solve_ivp
rng = np.random.default_rng(3); bad = 0; I3 = np.eye(3); Z3 = np.zeros((3, 3)); eta = np.diag([1., 1, 1, -1, -1, -1]); G = np.block([[Z3, -I3], [I3, Z3]]); g4 = np.diag([1., -1, -1, -1])
def report(n, ok, txt):
    global bad; bad += not ok; print(('PASS ' if ok else 'FAIL ') + n + ': ' + txt)
def hat(v): return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
def so33(s): A = rng.normal(size=(6, 6)) * s; return (A - eta @ A.T @ eta) / 2
def rot(u, v): return np.block([[hat(u), Z3], [Z3, hat(v)]])
def run(f, z, T, n=200, tol=1e-10): s = solve_ivp(f, (0, T), z, t_eval=np.linspace(0, T, n), rtol=tol, atol=tol, method='DOP853'); return s.t, s.y.T
def Ep(X, P, k=1.): return .5 * (P @ P + k * k * X @ X)
# L = eta(DX,DX)/2N - N k^2 eta(X,X)/2 ; P = DX/N ; D P = -N k^2 X
def eom(b, N, k=1.): return lambda t, z: np.r_[N(t) * z[6:] - b(t) @ z[:6], -N(t) * k * k * z[:6] - b(t) @ z[6:]]
def square(b, k=1.):  # Part I, (9.2): pi = X' + (b + kG) X, pi' = (-b + kG) pi
    return lambda t, z: np.r_[z[6:] - (b(t) + k * G) @ z[:6], (-b(t) + k * G) @ z[6:]]
def psq(X, pi, k=1.): return pi - k * G @ X  # DX from the square's momentum
# sc-1
err = 0
for _ in range(5):
    b0, b1, c0, c1 = so33(.4), so33(.4), so33(.2), so33(.2); b = lambda t: b0 + b1 * np.sin(1.3 * t); N = lambda t: 1 + .4 * np.cos(.7 * t)
    R = lambda t: expm(c0 * t) @ expm(c1 * np.sin(t)); th = lambda t: R(t) @ eta @ np.linalg.inv(R(t)); k = 1.3; z0 = rng.normal(size=12); t, Y = run(eom(b, N, k), z0, 3, 7, 1e-12); s = solve_ivp(eom(b, N, k), (0, 3), z0, rtol=1e-12, atol=1e-12, method='DOP853', dense_output=True).sol
    E = lambda t: .5 * (s(t)[6:] @ eta @ th(t) @ s(t)[6:] + k * k * s(t)[:6] @ eta @ th(t) @ s(t)[:6])
    for u in (.5, 1.1, 2.3):
        h = 1e-4; dE = (E(u + h) - E(u - h)) / 2 / h; Dt = (th(u + h) - th(u - h)) / 2 / h + b(u) @ th(u) - th(u) @ b(u); X, P = s(u)[:6], s(u)[6:]; rhs = .5 * (P @ eta @ Dt @ P + k * k * X @ eta @ Dt @ X); err = max(err, abs(dE - rhs) / (1 + abs(rhs)))
report('sc-1', err < 1e-6, f'random lapse, connection in so(3,3), moving measure: dE/dtau = half [eta(P, Dtheta P) + k^2 eta(X, Dtheta X)], deviation {err:.0e}')
# sc-2
dev = 0; gr = []
for _ in range(6):
    u0, u1, v0, v1 = rng.normal(size=(4, 3)) * 2; w = rng.uniform(.5, 2.5, 2); b = lambda t: rot(u0 + u1 * np.sin(w[0] * t), v0 + v1 * np.cos(w[1] * t)); N = lambda t: 1 + .9 * np.sin(2 * t); z = rng.normal(size=12)
    t, Y = run(eom(b, N), z, 60); e = np.array([Ep(y[:6], y[6:]) for y in Y]); dev = max(dev, abs(e / e[0] - 1).max()); t, Y = run(square(b), z, 60); e = np.array([Ep(y[:6], psq(y[:6], y[6:])) for y in Y]); gr.append(e.max() / e[0])
report('sc-2', dev < 1e-7 and min(gr) > 3, f'6 random time-dependent rotations of times and spaces (size ~2 kappa), lapse 1 + 0.9 sin 2t: E+ constant to {dev:.0e}; in the square E+ grows by factors {min(gr):.0f} to {max(gr):.0f}')
# sc-3
b = lambda t: rot(np.array([0, 0, .3]), np.zeros(3)); z = rng.normal(size=12); t, Y = run(square(b), z, 400, 401); nq = np.linalg.norm(Y[:, :6], axis=1); t, Y2 = run(eom(b, lambda t: 1), z, 400, 401); nh = np.linalg.norm(Y2[:, :6], axis=1)
Mq = np.block([[-(b(0) + G), np.eye(6)], [np.zeros((6, 6)), -b(0) + G]]); Mh = np.block([[-b(0), np.eye(6)], [-np.eye(6), -b(0)]]); nm = [np.linalg.norm(expm(M * T), 2) for M in (Mq, Mh) for T in (400, 800)]
report('sc-3', nm[1] > 1.7 * nm[0] and nm[0] > 20 and max(nm[2:]) < 1.0001 and nh.max() < 1.001 * np.sqrt(2 * Ep(z[:6], z[6:])), f'rotation of two times, size 0.3: norm of the flow at 400 and 800: square {nm[0]:.0f}, {nm[1]:.0f} (linear growth); Hooke form {nm[2]:.4f}, {nm[3]:.4f}')
# sc-4: scalar phi (mass m) as lapse N = 1 + l phi, rotor (q, h) with b = q-dependent rotations; all from one Hamiltonian
ua, va = rng.normal(size=(2, 3)); A0 = rot(ua, va)
def full(l, c, m):  # H = (1 + l f) E_X - c sin(q) p A0 X (p = eta P) + (pf^2 + m^2 f^2)/2 + h^2/2 + (1 - cos q)
    def f(t, z):
        X, P, ph, pf, qv, h = z[:6], z[6:12], z[12], z[13], z[14], z[15]; EX = .5 * (P @ eta @ P + X @ eta @ X); Q = P @ eta @ A0 @ X; N = 1 + l * ph; B = c * np.sin(qv) * A0
        return np.r_[N * P - B @ X, -N * X - B @ P, pf, -m * m * ph - l * EX, h, -np.sin(qv) + c * np.cos(qv) * Q]
    H = lambda z: (1 + l * z[12]) * .5 * (z[6:12] @ eta @ z[6:12] + z[:6] @ eta @ z[:6]) - c * np.sin(z[14]) * (z[6:12] @ eta @ A0 @ z[:6]) + .5 * (z[13]**2 + m * m * z[12]**2 + z[15]**2) + 1 - np.cos(z[14]); return f, H
dev = dH = 0; mx = 0
for m in (.9, 2.):
    f, H = full(.3, .5, m); z = np.r_[rng.normal(size=12), .3, 0, .4, .2]; t, Y = run(f, z, 200, 400, 1e-11); e = np.array([Ep(y[:6], y[6:12]) for y in Y]); hh = np.array([H(y) for y in Y]); dev = max(dev, abs(e / e[0] - 1).max()); dH = max(dH, abs(hh - hh[0]).max()); mx = max(mx, abs(Y[:, [12, 13, 15]]).max())
def geta(t, z): X, P, ph, pf = z[:6], z[6:12], z[12], z[13]; return np.r_[P, -(1 + .3 * ph) * X, pf, -4 * ph - .15 * X @ eta @ X]
ev = lambda t, z: np.linalg.norm(z[:6]) - 1e3
ev.terminal = True; r = solve_ivp(geta, (0, 400), np.r_[rng.normal(size=12), .3, 0], rtol=1e-9, atol=1e-9, events=ev); gg = np.linalg.norm(r.y[:6], axis=0).max()
report('sc-4', dev < 1e-7 and dH < 1e-6 and gg > 50, f'interior + scalar lapse + rotor (masses 0.9, 2): E+ constant to {dev:.0e}, energy to {dH:.0e}, fields below {mx:.1f}; phi eta at m = 2: |X| reaches {gg:.0f} by tau = {r.t[-1]:.0f}')
# sc-5: Schwarzschild M = 1, coordinates t r th ph, two-form with upper indices
def geom(x):
    r, th = x[1], x[2]; f = 1 - 2 / r; s, c = np.sin(th), np.cos(th); g = np.diag([f, -1 / f, -r * r, -r * r * s * s]); C = np.zeros((4, 4, 4)); C[0, 0, 1] = C[0, 1, 0] = 1 / r**2 / f; C[1, 0, 0] = f / r**2; C[1, 1, 1] = -1 / r**2 / f; C[1, 2, 2] = -r * f; C[1, 3, 3] = -r * f * s * s
    C[2, 1, 2] = C[2, 2, 1] = C[3, 1, 3] = C[3, 3, 1] = 1 / r; C[2, 3, 3] = -s * c; C[3, 2, 3] = C[3, 3, 2] = c / s; return g, C
def meas(g, u, F): Fl = g @ F @ g; T = -F @ g @ F.T + .25 * np.linalg.inv(g) * np.sum(Fl * F); ul = g @ u; return 2 * ul @ T @ ul
def path(acc, x0, u0, T, k=.3, fw=False):
    def f(t, z):
        x, u = z[:4], z[4:8]; X, P = z[8:24].reshape(4, 4), z[24:].reshape(4, 4); g, C = geom(x); a = acc(x, u, g, C); W = np.einsum('abc,b->ac', C, u)
        if fw: W = W + np.outer(u, g @ a) - np.outer(a, g @ u)  # D_FW V = DV + u (a.V) - a (u.V), written with g
        d = lambda F: -(W @ F + F @ W.T); return np.r_[u, a - np.einsum('abc,b,c->a', C, u, u), (P + d(X)).ravel(), (-k * k * X + d(P)).ravel()]
    A, B = np.random.default_rng(1).normal(size=(2, 4, 4)); g = geom(x0)[0]; sc = np.diag(1 / np.sqrt(abs(np.diag(g)))); z = np.r_[x0, u0, (sc @ (A - A.T) @ sc).ravel(), (sc @ (B - B.T) @ sc).ravel()]
    t, Y = run(f, z, T, 300, 1e-11); return t, Y, np.array([.5 * (meas(geom(y[:4])[0], y[4:8], y[24:].reshape(4, 4)) + k * k * meas(geom(y[:4])[0], y[4:8], y[8:24].reshape(4, 4))) for y in Y])
x0 = np.array([0, 10., 1.2, 0]); g, _ = geom(x0); v = np.array([0, .05, .012, .04]); u0 = v.copy(); u0[0] = np.sqrt((1 - v[1:] @ g[1:, 1:] @ v[1:]) / g[0, 0]); zero = lambda x, u, g, C: np.zeros(4)
t, Y, e = path(zero, x0, u0, 500); st = lambda x, u, g, C: np.einsum('abc,b,c->a', C, u, u); us = np.array([1 / np.sqrt(g[0, 0]), 0, 0, 0]); t2, Y2, e2 = path(st, x0, us, 600); a_ = 1 / 100 / np.sqrt(.8)
t3, Y3, e3 = path(st, x0, us, 600, fw=True)
report('sc-5', abs(e / e[0] - 1).max() < 1e-6 and e.min() > 0 and np.ptp(Y[:, 1]) > 1, f'orbit with r from {Y[:, 1].min():.1f} to {Y[:, 1].max():.1f} M: energy in the measure of the falling body constant to {abs(e / e[0] - 1).max():.0e}')
rate = np.polyfit(t2[150:], np.log(e2[150:]), 1)[0]
report('sc-6', np.all(e2 <= e2[0] * np.exp(2 * a_ * t2) * 1.0001) and abs(rate / (2 * a_) - 1) < .02 and abs(e3 / e3[0] - 1).max() < 1e-6, f'body held at r = 10 M, a = {a_:.5f}: growth rate {rate:.5f}, bound 2a = {2 * a_:.5f}; with Fermi-Walker transport constant to {abs(e3 / e3[0] - 1).max():.0e}')
# --- phase space: x + i px = sqrt2 a, for y the energy is negative: H = (px^2 + x^2)/2 - (py^2 + y^2)/2, canonical (x, px), (y, py)
J = np.block([[np.zeros((6, 6)), np.eye(6)], [-np.eye(6), np.zeros((6, 6))]]); HE = np.diag(np.r_[1., 1, 1, -1, -1, -1, 1, 1, 1, -1, -1, -1]); HP = np.eye(12); LE, LP = J @ HE, J @ HP
def avg(Q, L, n=48): return sum(expm(L * s).T @ Q @ expm(L * s) for s in np.arange(n) * 2 * np.pi / n) / n
def comm(Q, R): return Q @ J @ R - R @ J @ Q
S1, S2, S3 = [avg(rng.normal(size=(12, 12)), LP) for _ in range(3)]; S1, S2, S3 = [S + S.T for S in (S1, S2, S3)]; mix = np.linalg.norm(comm(S1, HE)) / np.linalg.norm(S1)
fn = lambda t, z: J @ (HE @ z + (1 + 2 * np.sin(1.7 * t)) * S1 @ z + .3 * (z @ S2 @ z) * (S3 @ z) + .3 * (z @ S3 @ z) * (S2 @ z)); t, Y = run(fn, rng.normal(size=12), 40, 200, 1e-11); e = (Y * Y).sum(1) / 2; ex = np.einsum('ij,jk,ik->i', Y, HE, Y) / 2
report('sc-7', abs(e / e[0] - 1).max() < 1e-7 and mix > .1 and np.ptp(ex) > .1 * e[0], f'quadratic and quartic couplings of both halves, driven, size > 1: E+ constant to {abs(e / e[0] - 1).max():.0e}, E varies by {np.ptp(ex) / e[0]:.2f} E+')
Q = np.zeros((12, 12)); Q[0, 3] = Q[3, 0] = 1.; sf = avg(Q, LP); dg = avg(Q - sf, LE); rest = Q - sf - dg; r = lambda q, ep: np.linalg.eigvals(J @ (HE + ep * q)).real.max() / ep
report('sc-8', np.linalg.norm(rest) < 1e-12 and np.allclose(sf[[0, 6], [3, 9]], [.5, .5]) and np.allclose(dg[[0, 6], [3, 9]], [.5, -.5]) and abs(r(Q, .01) - .5) < 1e-3 and abs(r(dg, .01) - .5) < 1e-3 and r(sf, .01) < 1e-6 and r(sf, .9) < 1e-6, f'x y = (x y + px py)/2 + (x y - px py)/2: growth rate / size: whole {r(Q, .01):.3f}, second part {r(dg, .01):.3f}, first part {abs(r(sf, .01)):.0e} (size 0.9: {abs(r(sf, .9)):.0e})')
gen = []
for i in range(6):
    for j in range(i): A = np.zeros((6, 6)); A[i, j] = 1; A = A - eta @ A.T @ eta; gen.append(np.block([[A, np.zeros((6, 6))], [np.zeros((6, 6)), -A.T]]))
def rk(L): return np.linalg.matrix_rank(np.array([l.ravel() for l in L]), tol=1e-8)
L = gen + [LP]; n0 = rk(gen)
while True:
    n = rk(L); L2 = L + [a @ b - b @ a for i, a in enumerate(L) for b in L[:i]]; U, s, V = np.linalg.svd(np.array([l.ravel() for l in L2]), full_matrices=False); L = [v.reshape(12, 12) for v in V[s > 1e-8 * s[0]]]
    if len(L) == n: break
z = rng.normal(size=12); orb = rk([l @ z for l in L]); ce = max(np.linalg.norm(l @ LE - LE @ l) for l in L)
report('sc-9', n0 == 15 and len(L) == 35 and orb == 11 and ce < 1e-9, f'so(3,3) ({n0}) and E+ generate {len(L)} generators, all commuting with E; orbits through a random point have dimension {orb} of 12')
# sc-10: H = E + eps (eta(X,X))^2 / 4 against its average over the E+ flow, time s/eps
def grad_avg(z, n=12):
    out = np.zeros(12)
    for s in np.arange(n) * 2 * np.pi / n: R = np.cos(s) * np.eye(12) + np.sin(s) * J; w = R @ z; X = w[:6]; out += R.T @ np.r_[(X @ eta @ X) * (eta @ X), np.zeros(6)]
    return out / n
z = np.array([1.2, .3, -.5, .8, 1., .4, .2, -.9, .6, -.7, .5, 1.1]); out = []
for ep in (.02, .01, .005):
    t, Y = run(lambda t, z: J @ (HE @ z + ep * np.r_[(z[:6] @ eta @ z[:6]) * (eta @ z[:6]), np.zeros(6)]), z, 1 / ep, 100, 1e-9); e = (Y * Y).sum(1); t, Y = run(lambda t, z: J @ (HE @ z + ep * grad_avg(z)), z, 1 / ep, 100, 1e-9); e2 = (Y * Y).sum(1); out.append((e[-1] / e[0] - 1, abs(e2 / e2[0] - 1).max()))
report('sc-10', all(abs(o[0]) > .03 for o in out) and abs(out[2][0] / out[1][0] - 1) < .3 and max(o[1] for o in out) < 1e-6, 'eta^2 coupling, eps = 0.02, 0.01, 0.005, at tau = 1/eps: change of E+ ' + ', '.join(f'{o[0]:+.3f}' for o in out) + f'; its average over the E+ flow: {max(o[1] for o in out):.0e}')
# sc-11
eps2 = np.array([[0, 1.], [-1, 0]]); okh = oks = True
for _ in range(400):
    k1, k2 = np.sort(rng.uniform(.3, 3, 2)); be = rng.uniform(.05, 4)
    if min(abs(be - k1), abs(be - k2), abs(be * be - k1 * k2)) < 1e-2: continue
    K = np.diag([k1, k2]); Mh = np.block([[-be * eps2, np.eye(2)], [-K @ K, -be * eps2]]); okh &= (np.linalg.eigvals(Mh).real.max() < 1e-7) == (not k1 < be < k2); G2 = np.array([[0, -1.], [1, 0]]); S = np.kron(K, G2) + be * np.kron(eps2, np.eye(2)); et = np.kron(np.eye(2), np.diag([1., -1])); M = np.block([[-S, np.eye(4)], [np.zeros((4, 4)), et @ S.T @ et]]); oks &= np.linalg.eigvals(M).real.max() < 1e-6
report('sc-11', bool(okh and oks), '400 random pairs of rates with a copy field beta: Hooke form unbounded exactly for k1 < beta < k2; square: no growing exponent away from beta^2 = k1 k2')
f = lambda t, z: np.r_[z[6:9], -z[9:], -(1 + z[:3] @ z[:3]) * z[:3], (1 + 3 * z[3:6] @ z[3:6]) * z[3:6]]; t, Y = run(f, rng.normal(size=12), 60, 200, 1e-12); h1 = (Y[:, 6:9]**2).sum(1) / 2 + (Y[:, :3]**2).sum(1) / 2 + (Y[:, :3]**2).sum(1)**2 / 4; h2 = (Y[:, 9:]**2).sum(1) / 2 + (Y[:, 3:6]**2).sum(1) / 2 + 3 * (Y[:, 3:6]**2).sum(1)**2 / 4
report('sc-12', max(np.ptp(h1), np.ptp(h2)) < 1e-6 and abs(Y).max() < 10, f'H1(x) - H2(y) with quartic terms: both constant to {max(np.ptp(h1), np.ptp(h2)):.0e}, |z| below {abs(Y).max():.1f}')
print(f'{12 - bad} PASS, {bad} FAIL'); sys.exit(bad > 0)
