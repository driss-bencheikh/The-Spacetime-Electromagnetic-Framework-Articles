"""Checks of the article: two systems that move past each other. hbar = c = 1.
ts-1: three clocks.   ts-2: the relativity algebra with interiors and an interaction.   ts-3: without interaction the pair is the sum of two free systems.
ts-4: relativistic passage: interiors bounded.   ts-5: the interior of a moving system is its clock.   ts-6: slow passage, split interior against one clock.
ts-7: exchange of quanta at equal and unequal rates.   ts-8: light and electrostatic force, two pairs.   ts-9: two systems in orbit around each other for a long time.
"""
import sys, itertools
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.linalg import null_space
rng = np.random.default_rng(8); bad = 0; tot = 0
def report(n, ok, txt):
    global bad, tot; tot += 1; bad += not ok; print(('PASS ' if ok else 'FAIL ') + n + ': ' + txt, flush=True)
def run(f, z, T, n=200, tol=1e-10, t0=0.): return solve_ivp(f, (t0, T), z, t_eval=np.linspace(t0, T, n), rtol=tol, atol=tol, method='DOP853').y.T
def grad(H, z, h=1e-30): Z = z.astype(complex) + 1j * h * np.eye(len(z)); return H(Z).imag / h
dot = lambda a, b: (a * b).sum(-1)
# ts-1
eta = np.diag([1., -1, -1, -1, 1, 1]); J = np.zeros((6, 6)); J[4, 5], J[5, 4] = -1, 1; ok = True
for _ in range(200):
    mm = rng.uniform(.5, 3, 2); v = rng.normal(size=(2, 3)); PA, PB = [np.r_[np.sqrt(mm[i]**2 + v[i] @ v[i]), v[i], 0, 0] for i in (0, 1)]; perp = lambda u: null_space(np.vstack([eta @ u, np.eye(6)[4], np.eye(6)[5]]))
    U = np.zeros((18, 9)); Um = [perp(PA), perp(PB), perp(PA + PB)]
    for i in range(3): U[6 * i:6 * i + 6, 3 * i:3 * i + 3] = Um[i]
    E = np.kron(np.eye(3), eta); JJ = np.kron(np.eye(3), J); s = PA + PB; ok &= np.linalg.eigvalsh(U.T @ E @ U).max() < 0 and np.linalg.matrix_rank(np.hstack([U, JJ @ U]), tol=1e-9) == 9 and s @ eta @ s >= (mm.sum())**2 - 1e-9
report('ts-1', bool(ok), 'own clocks u_A, u_B for the interiors and the clock of P_A + P_B for the separation: definite, nine-dimensional, kept by the charge, 200 random pairs')
# relativistic model: z = (R, q, yA, pA, yB, pB); interiors of two bodies each, ends R/2 +- y/2 etc.
mA, mB, kA, kB = 1., 1.6, .7, .5; eA, eB = np.array([1., -1.]), np.array([-1., 1.]); a2 = .5
def MA(y, p, m, k): return 2 * np.sqrt(m**2 + dot(p, p) + (m * k / 2)**2 * dot(y, y))
def V(R, yA, yB, c): return c * sum(eA[i] * eB[j] / np.sqrt(dot(d := R + (1 - 2 * i) * yA / 2 - (1 - 2 * j) * yB / 2, d) + a2) for i in (0, 1) for j in (0, 1)) - .3 * c / np.sqrt(dot(R, R) + a2)
def Mass(z, c): R, q, yA, pA, yB, pB = np.split(z, 6, -1); return np.sqrt(MA(yA, pA, mA, kA)**2 + dot(q, q)) + np.sqrt(MA(yB, pB, mB, kB)**2 + dot(q, q)) + V(R, yA, yB, c)
S18 = np.kron(np.eye(3), np.block([[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]])); flow = lambda c: (lambda t, z: S18 @ grad(lambda Z: Mass(Z, c), z))
# ts-2: generators on (Q, P, z)
S24 = np.kron(np.eye(4), np.block([[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]])); c0 = .8
def gen(W):
    Q, P, z = W[..., :3], W[..., 3:6], W[..., 6:]; M = Mass(z, c0); H = np.sqrt(M**2 + dot(P, P)); s = np.split(z, 6, -1); Sp = sum(np.cross(s[2 * i], s[2 * i + 1]) for i in range(3)); return dict(H=H, P=P, J=np.cross(Q, P) + Sp, K=Q * H[..., None] + np.cross(P, Sp) / (M + H)[..., None])
W = rng.normal(size=24); G = gen(W); g = lambda n, i=None: grad(lambda Z: gen(Z)[n] if i is None else gen(Z)[n][..., i], W); br = lambda a, b: a @ S24 @ b
def alg():
    K = [g('K', i) for i in range(3)]; P = [g('P', i) for i in range(3)]; Jg = [g('J', i) for i in range(3)]; H = g('H'); e = 0; eps = lambda i, j: np.cross(np.eye(3)[i], np.eye(3)[j])
    for i in range(3):
        e = max(e, abs(br(K[i], H) - G['P'][i]), abs(br(P[i], H)), abs(br(Jg[i], H)))
        for j in range(3): e = max(e, abs(br(K[i], P[j]) - (i == j) * G['H']), abs(br(K[i], K[j]) + eps(i, j) @ G['J']), abs(br(Jg[i], K[j]) - eps(i, j) @ G['K']), abs(br(Jg[i], Jg[j]) - eps(i, j) @ G['J']))
    return e
es = alg(); report('ts-2', es < 1e-9, f'energy, momentum, rotations and boosts of two interacting systems with moving interiors satisfy the relativity algebra to {es:.0e}')
# ts-3: no interaction: two free systems A, B with own (Q, P, y, p); mass and spin of the sum
er = 0
for _ in range(50):
    z = rng.normal(size=(2, 4, 3)); E = []; Pm = np.zeros(4); Jm = np.zeros(3); Km = np.zeros(3); Ms = []; 
    for (Q, P, y, p), m, k in zip(z, (mA, mB), (kA, kB)): M = MA(y, p, m, k); H = np.sqrt(M**2 + P @ P); S = np.cross(y, p); Pm += np.r_[H, P]; Jm += np.cross(Q, P) + S; Km += Q * H + np.cross(P, S) / (M + H); Ms.append(M)
    M2 = Pm[0]**2 - Pm[1:] @ Pm[1:]; M = np.sqrt(M2); PA = z[0, 1]; EA = np.sqrt(Ms[0]**2 + PA @ PA); q = PA - Pm[1:] * EA / M + Pm[1:] * (Pm[1:] @ PA) / (M * (M + Pm[0])); er = max(er, abs(M - np.sqrt(Ms[0]**2 + q @ q) - np.sqrt(Ms[1]**2 + q @ q)))
report('ts-3', er < 1e-10, f'without interaction the mass of the sum of two free systems is sqrt(M_A^2 + q^2) + sqrt(M_B^2 + q^2) to {er:.0e}')
# ts-4
cc = .8; Cm = cc * (4 + .3) / np.sqrt(a2); rows = []
for v in (.15, .6, 1.5):
    z = np.r_[[-14, .8, 0], [v, 0, 0], rng.normal(size=12) * .7]; Y = run(flow(cc), z, 14 * 2 * (mA * mB / (mA + mB) * 2 / v + 1), 400, 1e-9); Mt = Mass(Y, cc); a = MA(Y[:, 6:9], Y[:, 9:12], mA, kA); b = MA(Y[:, 12:15], Y[:, 15:18], mB, kB); bd = Mt[0] + Cm; rows.append((np.ptp(Mt), (a + b).max() / bd, a[0], a[-1], b[0], b[-1], np.linalg.norm(Y[-1, :3]), min(a.min() - 2 * mA, b.min() - 2 * mB)))
report('ts-4', all(r[0] < 1e-6 and r[1] < 1 and r[7] > 0 for r in rows), 'three passages with ends of finite size: total mass constant to ' + f'{max(r[0] for r in rows):.0e}; ' + '; '.join(f'M_A {r[2]:.2f} -> {r[3]:.2f}, M_B {r[4]:.2f} -> {r[5]:.2f}, final distance {r[6]:.0f}' for r in rows))
# ts-5: V depends on R only; phase of the interior of A against its proper time
def Hc(z): R, q, yA, pA = np.split(z, 4, -1); return np.sqrt(MA(yA, pA, mA, kA)**2 + dot(q, q)) + np.sqrt((2 * mB)**2 + dot(q, q)) - 1.5 / np.sqrt(dot(R, R) + a2)
S12 = np.kron(np.eye(2), np.block([[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]])); w = mA * kA / 2; z = np.r_[[-10, 1.5, 0], [1.4, 0, 0], [1.1, 0, 0], [0, w * 1.1, 0]]; Y = run(lambda t, z: S12 @ grad(Hc, z), z, 40, 4001, 1e-11); ph = np.unwrap(np.arctan2(Y[:, 7], Y[:, 6])); Ma = MA(Y[:, 6:9], Y[:, 9:12], mA, kA); t = np.linspace(0, 40, 4001); rate = Ma / np.sqrt(Ma**2 + dot(Y[:, 3:6], Y[:, 3:6])); tau = np.sum((rate[1:] + rate[:-1]) / 2) * (t[1] - t[0]); om = 2 * mA * kA / Ma[0]
report('ts-5', abs(ph[-1] - om * tau) < 1e-4 and np.ptp(Ma) < 1e-8 and tau < 39, f'circular interior of A during a passage: phase {ph[-1]:.4f}, own rate times own time {om * tau:.4f} (own time {tau:.2f}, common time 40)')
# ts-6: g(t) = g0/(1 + (v t/b)^2), kappa = 1, b = 1
g0 = .1; res = []
for v in (1., .5, .25, .125):
    T = 60 / v; gf = lambda t: g0 / (1 + (v * t)**2); f = lambda t, z: np.r_[z[2:], -z[0] + gf(t) * z[1], -z[1] - gf(t) * z[0]]; big = np.linalg.svd(np.array([run(f, z, T, 2, 1e-10, -T)[-1] for z in np.eye(4)]).T)[1][0]
    fo = lambda t, z: np.r_[z[1] + gf(t) * z[0], -z[0] - gf(t) * z[1]]; tr = np.array([run(fo, z, T, 2, 1e-11, -T)[-1] for z in np.eye(2)]).T; sv = np.linalg.svd(tr)[1]; res.append((v, big, np.exp(np.pi * g0 / 2 / v), sv[0]**2 - 1))
report('ts-6', all(abs(np.log(r[1]) / np.log(r[2]) - 1) < .1 for r in res) and res[-1][1] > 3 and res[3][3] < 1e-3 * res[0][3], 'speeds 1, 1/2, 1/4, 1/8: split interior grows by ' + ', '.join(f'{r[1]:.2f}' for r in res) + ' (estimate ' + ', '.join(f'{r[2]:.2f}' for r in res) + '); one clock: largest gain of energy ' + ', '.join(f'{r[3]:.0e}' for r in res))
# ts-7: V = g(t) yA.yB, rates 1,1 and 1,1.5
rr = []
for k2 in (1., 1.5):
    for v in (.4, .1):
        T = 40 / v; f = lambda t, z: np.r_[z[2:], -z[0] - g0 / (1 + (v * t)**2) * z[1], -k2**2 * z[1] - g0 / (1 + (v * t)**2) * z[0]]; Y = run(f, np.array([1., 0, 0, 0]), T, 2, 1e-10, -T)[-1]; JA = .5 * (Y[2]**2 + Y[0]**2); JB = .5 * (Y[3]**2 / k2 + k2 * Y[1]**2); rr.append((JB / .5, (JA + JB) / .5 - 1, np.sin(np.pi * g0 / 2 / v)**2))
report('ts-7', abs(rr[0][0] - rr[0][2]) < .02 and abs(rr[1][0] - rr[1][2]) < .02 and max(abs(r[1]) for r in rr) < 5e-3 and rr[3][0] < 1e-3, f'equal rates: part of the quanta that goes from A to B {rr[0][0]:.3f}, {rr[1][0]:.3f} (sin^2 law {rr[0][2]:.3f}, {rr[1][2]:.3f}); unequal rates {rr[2][0]:.0e}, {rr[3][0]:.0e}; sum constant to {max(abs(r[1]) for r in rr):.0e}')
# ts-8
q0 = .5; ks = np.array([[i, j, l] for i in range(-2, 3) for j in range(-2, 3) for l in range(-2, 3) if (i, j, l) > (0, 0, 0)]) * q0; wk = np.linalg.norm(ks, axis=1); ff = np.exp(-wk**2 * .15); pol = []
for k in ks: n1 = np.cross(k, [1, .3, .2]); n1 /= np.linalg.norm(n1); pol.append((n1, np.cross(k, n1) / np.linalg.norm(k)))
K = np.repeat(ks, 4, axis=0); Om = np.repeat(wk, 4); F6 = np.repeat(ff, 4); Pol = np.array([v for a, b in pol for v in (a, b, a, b)]); sn = np.tile([0, 0, 1, 1], len(ks)).astype(bool); Mo = len(K); ch = np.array([1.5, -1.5, 1.2, -1.2]); ma = np.array([1., 2., 1.5, 3.]); L4 = np.zeros((4, 4)); L4[:2, :2] = 1.2 * np.array([[1, -1], [-1, 1]]); L4[2:, 2:] = .9 * np.array([[1, -1], [-1, 1]]); gc = .25
def trig(r): ph = r @ K.T; return np.where(sn, np.sin(ph), np.cos(ph)), np.where(sn, np.cos(ph), -np.sin(ph))
def coul(r): ph = r @ ks.T; c, s = np.cos(ph), np.sin(ph); C, S = ch @ c, ch @ s; w = gc**2 * ff**2 / wk**2; return .5 * np.sum(w * (C**2 + S**2)), -(ch[:, None] * (-s * C + c * S) * w) @ ks
def rhs(t, z):
    r, p, q, pi = z[:12].reshape(4, 3), z[12:24].reshape(4, 3), z[24:24 + Mo], z[24 + Mo:]; f0, f1 = trig(r); A = gc * (f0 * q * F6) @ Pol; v = (p - ch[:, None] * A) / ma[:, None]; pv = v @ Pol.T; return np.r_[v.ravel(), (ch[:, None] * gc * ((f1 * q * F6 * pv) @ K) - L4 @ r + coul(r)[1]).ravel(), pi, -Om**2 * q + gc * F6 * (ch @ (f0 * pv))]
def ham(z): r, p, q, pi = z[:12].reshape(4, 3), z[12:24].reshape(4, 3), z[24:24 + Mo], z[24 + Mo:]; A = gc * (trig(r)[0] * q * F6) @ Pol; return np.sum((p - ch[:, None] * A)**2 / 2 / ma[:, None]) + .5 * np.sum(r * (L4 @ r)) + coul(r)[0] + .5 * np.sum(pi**2 + Om**2 * q**2)
r = np.array([[-5, .5, 0], [-5, -.5, 0], [5, .4, .3], [5, -.4, 0]]) + .3 * rng.normal(size=(4, 3)); p = ma[:, None] * np.array([[.5, 0, 0], [.5, 0, 0], [-.4, 0, 0], [-.4, 0, 0]]); Y = run(rhs, np.r_[r.ravel(), p.ravel(), np.zeros(2 * Mo)], 40, 201, 1e-8); Hs = np.array([ham(z) for z in Y[::10]]); dA = np.sum((Y[:, :3] - Y[:, 3:6])**2, 1).max() * 1.2 / 2 / Hs[0]; dB = np.sum((Y[:, 6:9] - Y[:, 9:12])**2, 1).max() * .9 / 2 / Hs[0]; sep = np.linalg.norm((Y[:, :3] + 2 * Y[:, 3:6]) / 3 - (Y[:, 6:9] + 2 * Y[:, 9:12]) / 3, axis=1)
report('ts-8', np.ptp(Hs) / Hs[0] < 1e-5 and max(dA, dB) < 1 and sep.min() < 3, f'two pairs of charges pass each other at the distance {sep.min():.1f} with light and electrostatic force: H constant to {np.ptp(Hs) / Hs[0]:.0e}; lengths squared at most {dA:.2f} and {dB:.2f} of the bounds')
# ts-9: slow systems bound to each other by a smooth attraction between their ends; split interior: ends (x, y), interval |dy|^2 - |dx|^2
mu, cs, a4 = 1., 1.2, 1.
def fpot(s): return -cs * (1 + (s / a4)**2)**-.5
def H1(z): R, q, yA, pA, yB, pB = np.split(z, 6, -1); return dot(q, q) / 2 / mu + .5 * (dot(pA, pA) + dot(yA, yA) + dot(pB, pB) + 1.69 * dot(yB, yB)) + sum(fpot(dot(d := R + i * yA / 2 - j * yB / 2, d)) for i in (1, -1) for j in (1, -1))
def H2(z): R, q, yA, pA, yB, pB, xA, kAx, xB, kBx = np.split(z, 10, -1); return dot(q, q) / 2 / mu - .5 * (dot(pA, pA) + dot(yA, yA) + dot(pB, pB) + 1.69 * dot(yB, yB)) + .5 * (dot(kAx, kAx) + dot(xA, xA) + dot(kBx, kBx) + 1.69 * dot(xB, xB)) + sum(fpot(dot(d := R + i * yA / 2 - j * yB / 2, d) - dot(e := i * xA / 2 - j * xB / 2, e)) for i in (1, -1) for j in (1, -1))
Sn = lambda n: np.kron(np.eye(n), np.block([[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]])); out = []
for sd in range(4):
    rg = np.random.default_rng(sd); z1 = np.r_[[1.2, 0, 0], [0, .9, .2], rg.normal(size=12) * .3]; z2 = np.r_[z1, rg.normal(size=12) * .3]; Y1 = run(lambda t, z: Sn(3) @ grad(H1, z), z1, 250, 251, 1e-7); Y2 = run(lambda t, z: Sn(5) @ grad(H2, z), z2, 250, 251, 1e-7)
    out.append((H1(z1), np.linalg.norm(Y1[:, :3], axis=1).max(), (Y1[:, 6:]**2).sum(1).max() / 2, H1(z1) + 4 * cs, np.linalg.norm(Y2[-1, :3]), (Y2[0, 6:]**2).sum() / 2, (Y2[:, 6:]**2).sum(1).max() / 2, np.ptp(H1(Y1)), np.ptp(H2(Y2))))
o = np.array(out)
report('ts-9', o[:, 0].max() < 0 and o[:, 1].max() < 3 and (o[:, 2] < 1.69 * o[:, 3]).all() and o[:, 4].min() > 10 and (o[:, 6] > 1.5 * o[:, 5]).all() and o[:, 7:].max() < 1e-2, 'two systems attracted to each other, four starts, time 250. One clock: energies ' + ', '.join(f'{x:.2f}' for x in o[:, 0]) + ', largest distances ' + ', '.join(f'{x:.1f}' for x in o[:, 1]) + '. Split interiors: final distances ' + ', '.join(f'{x:.0f}' for x in o[:, 4]) + ', |X|^2 sums ' + ', '.join(f'{x:.1f} -> {y:.1f}' for x, y in o[:, 5:7]) + f'; energies constant to {o[:, 7:].max():.0e}')
print(f'{tot - bad} PASS, {bad} FAIL'); sys.exit(bad > 0)
