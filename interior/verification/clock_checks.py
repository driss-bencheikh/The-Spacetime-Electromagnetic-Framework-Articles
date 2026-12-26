"""Checks of the article: the charge and the interior with one clock. Order (t, 1, 2, 3, a, b): W = (t,1,2,3), Pi = (a,b), eta = diag(1,-1,-1,-1,1,1), charge J = rotation of Pi.
ci-1: charge conservation = connection in so(1,3)+so(2); then a freely falling body keeps E+.   ci-2: charged body: E+ constant for gyromagnetic ratio 2 only.
ci-3: light couples linearly to the three spaces only (jets of vacuum fields up to third order).   ci-4: coupling to light: negative spatial energy grows, positive loses energy.
ci-5: two charged ends in light: |y|^2 <= 2H/(mu kappa^2) at strong coupling.   ci-6: the phase space of y is Part I's R^{3,3}: energy E_6, Lagrangian the split form; rotations of any kind keep it bounded.
ci-7: random couplings of size 0.3: definite energy always bounded, split energy not.   ci-8: tides along an orbit.
"""
import sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm, null_space
rng = np.random.default_rng(11); bad = 0; eta = np.diag([1., -1, -1, -1, 1, 1]); g4 = np.diag([1., -1, -1, -1]); I6 = np.eye(6); J = np.zeros((6, 6)); J[4, 5], J[5, 4] = -1, 1; PP = -J @ J
def report(n, ok, txt):
    global bad; bad += not ok; print(('PASS ' if ok else 'FAIL ') + n + ': ' + txt, flush=True)
def so(s=1.): A = rng.normal(size=(6, 6)) * s; return (A - eta @ A.T @ eta) / 2
def cen(b): return (np.eye(6) - PP) @ b @ (np.eye(6) - PP) + PP @ b @ PP
run = lambda f, z, T, n=200, tol=1e-10: solve_ivp(f, (0, T), z, t_eval=np.linspace(0, T, n), rtol=tol, atol=tol, method='DOP853').y.T
gens = [(lambda A: A - eta @ A.T @ eta)(np.outer(I6[i], I6[j])) for i in range(6) for j in range(i)]
def Eth(z, u, k=1.): th = 2 * PP + 2 * np.outer(u, eta @ u) - I6; g = eta @ th; return .5 * (z[6:12] @ g @ z[6:12] + k * k * z[:6] @ g @ z[:6])
# ci-1
dimc = 15 - np.linalg.matrix_rank(np.array([(b @ J - J @ b).ravel() for b in gens])); u0 = np.r_[np.sqrt(1.25), .3, .4, 0, 0, 0]; out = []
for proj in (cen, lambda b: b):
    b0, b1 = proj(so(.35)), proj(so(.35)); f = lambda t, z: (lambda b: np.r_[z[6:12] - b @ z[:6], -z[:6] - b @ z[6:12], -b @ z[12:]])(b0 * np.cos(.9 * t) + b1 * np.sin(1.7 * t)); Y = run(f, np.r_[rng.normal(size=12), u0], 60); q = np.array([y[6:12] @ eta @ J @ y[:6] for y in Y]); e = np.array([Eth(y, y[12:]) for y in Y]) if proj is cen else np.array([y[:12] @ y[:12] / 2 for y in Y]); out.append((np.ptp(q), e.max() / e.min() - 1))
report('ci-1', dimc == 7 and out[0][0] < 1e-6 and out[0][1] < 1e-6 and out[1][0] > .1, f'centraliser of the charge has dimension {dimc}; random connection in it: charge constant to {out[0][0]:.0e}, E+ in the measure of the falling body to {out[0][1]:.0e}; random connection in so(3,3): charge varies by {out[1][0]:.1e}')
# ci-2: Du = eF u (e/m = 1); interior with b = -(g/2) F
def emb(E, B): F = np.zeros((6, 6)); F[0, 1:4] = E; F[1:4, 0] = E; F[1:4, 1:4] = -np.array([[0, -B[2], B[1]], [B[2], 0, -B[0]], [-B[1], B[0], 0]]); return F
E0, E1, B0, B1 = rng.normal(size=(4, 3)) * .15; Ft = lambda t: emb(E0 + E1 * np.sin(1.3 * t), B0 + B1 * np.cos(.8 * t)); Fc = lambda t: emb([.05, 0, 0], [0, 0, 0]); rows = []
for F, T in ((Ft, 40), (Fc, 80)):
    for gy in (2., 1., 0.):
        f = lambda t, z: (lambda M: np.r_[z[6:12] + gy / 2 * M @ z[:6], -z[:6] + gy / 2 * M @ z[6:12], M @ z[12:]])(F(t)); Y = run(f, np.r_[np.random.default_rng(3).normal(size=12), I6[0]], T); e = np.array([Eth(y, y[12:]) for y in Y]); rows.append((e.max() / e.min() - 1, e[-1] / e[0]))
report('ci-2', rows[0][0] < 1e-6 and rows[3][0] < 1e-6 and rows[5][1] > 100 and rows[4][1] > 5 and max(rows[1][0], rows[2][0]) > .1, f'charged body: with g = 2 E+ constant to {max(rows[0][0], rows[3][0]):.0e} in changing and constant fields; constant field 0.05 for the time 80: grows by {rows[4][1]:.0f} for g = 1 and {rows[5][1]:.0f} for g = 0')
# ci-3
rots = [emb([0, 0, 0], v)[:4, :4] for v in np.eye(3)]; dims = []
for n in range(4):
    V = []
    for _ in range(600):
        k3 = rng.normal(size=3); k = np.r_[rng.choice([-1, 1]) * np.linalg.norm(k3), k3]; a = rng.normal(size=4); a[0] = a[1:] @ k3 / k[0]; F = np.outer(k, a) - np.outer(a, k); T = F  # covectors with lower indices; k.a = 0
        kl = np.r_[k[0], -k3]; al = np.r_[a[0], -a[1:]]; T = np.outer(kl, al) - np.outer(al, kl)
        for _ in range(n): T = np.multiply.outer(kl, T)
        V.append(T.ravel())
    U, s, W = np.linalg.svd(np.array(V), full_matrices=False); W = W[s > 1e-9 * s[0]]; Cas = np.zeros((len(W), len(W)))
    for R in rots:
        L = []
        for w in W:
            T = w.reshape((4,) * (n + 2)); D = sum(np.moveaxis(np.tensordot(R, T, axes=(1, ax)), 0, ax) for ax in range(n + 2)); L.append(W @ D.ravel())
        L = np.array(L); Cas -= L @ L
    ev = np.linalg.eigvals(Cas).real; dims.append((len(W), int((abs(ev) < 1e-8).sum()), int((abs(ev - 2) < 1e-8).sum()) // 3))
report('ci-3', all(d[1] == 0 for d in dims) and dims[0][2] == 2, 'vacuum fields with 0, 1, 2, 3 derivatives: ' + ', '.join(f'{d[0]} components, {d[1]} scalars, {d[2]} vectors' for d in dims) + ': nothing linear for the time component')
# ci-4: oscillator + string modes; sigma = sign of the energy of y
om = np.arange(1, 161) * .05; cg = .05 * om; res = []
for sg in (1., -1.):
    f = lambda t, z: np.r_[sg * z[1], -sg * z[0] - cg @ z[2:162], z[162:], -om**2 * z[2:162] - cg * z[0]]; z = np.zeros(322); z[0] = 1.; Y = run(f, z, 60, 121, 1e-9); H = sg * .5 * (Y[:, 0]**2 + Y[:, 1]**2) + .5 * (Y[:, 162:]**2 + om**2 * Y[:, 2:162]**2).sum(1) + Y[:, 0] * (Y[:, 2:162] @ cg); res.append(((Y[-1, 0]**2 + Y[-1, 1]**2), np.ptp(H)))
pos = 1 - np.sum(cg**2 / om**2)
report('ci-4', res[0][0] < .2 and res[1][0] > 10 and max(r[1] for r in res) < 1e-4, f'oscillator in contact with 160 modes of light, start at |X|^2 = 1, time 60: positive energy: {res[0][0]:.2f}, negative energy: {res[1][0]:.0f}; total energy constant to {max(r[1] for r in res):.0e}; static coupling weaker than the spring: {pos:.2f} > 0')
# ci-5: two ends with charges +-e, transverse modes with a cut-off, full position dependence
ks = np.array([[i, j, l] for i in range(-2, 3) for j in range(-2, 3) for l in range(-2, 3) if (i, j, l) > (0, 0, 0)]) * .7; wk = np.linalg.norm(ks, axis=1); pl = []
for k in ks: n1 = np.cross(k, [1, .3, .2]); n1 /= np.linalg.norm(n1); n2 = np.cross(k, n1) / np.linalg.norm(k); pl.append((n1, n2))
K = np.repeat(ks, 4, axis=0); Om = np.repeat(wk, 4); Pol = np.array([v for a, b in pl for v in (a, b, a, b)]); sn = np.tile([0, 0, 1, 1], len(ks)).astype(bool); M = len(K); ch = np.array([1.5, -1.5]); ma = np.array([1., 2.]); mu = 2 / 3; ka = 1.
def mode(r): ph = K @ r; return np.where(sn, np.sin(ph), np.cos(ph)), np.where(sn, np.cos(ph), -np.sin(ph))
def rhs(t, z):
    r, p, q, pi = z[:6].reshape(2, 3), z[6:12].reshape(2, 3), z[12:12 + M], z[12 + M:]; dq = pi; dpi = -Om**2 * q; v = np.zeros((2, 3)); dp = np.zeros((2, 3)); y = r[0] - r[1]
    for a in range(2): f0, f1 = mode(r[a]); A = .25 * (q * f0) @ Pol; v[a] = (p[a] - ch[a] * A) / ma[a]; pv = Pol @ v[a]; dp[a] = ch[a] * .25 * ((q * f1 * pv) @ K) - (1 - 2 * a) * mu * ka**2 * y; dpi = dpi + ch[a] * .25 * f0 * pv
    return np.r_[v.ravel(), dp.ravel(), dq, dpi]
def ham(z): r, p, q, pi = z[:6].reshape(2, 3), z[6:12].reshape(2, 3), z[12:12 + M], z[12 + M:]; return sum(np.sum((p[a] - ch[a] * .25 * (q * mode(r[a])[0]) @ Pol)**2) / 2 / ma[a] for a in range(2)) + .5 * mu * ka**2 * np.sum((r[0] - r[1])**2) + .5 * np.sum(pi**2 + Om**2 * q**2)
z = np.r_[rng.normal(size=12), .2 * rng.normal(size=2 * M)]; Y = run(rhs, z, 60, 301, 1e-8); H = np.array([ham(y) for y in Y[::20]]); y2 = np.sum((Y[:, :3] - Y[:, 3:6])**2, 1); bd = 2 * H[0] / mu / ka**2
report('ci-5', np.ptp(H) / H[0] < 1e-5 and y2.max() < bd, f'two ends with charges +-1.5 and {M} modes of light, full equations, time 60: H constant to {np.ptp(H) / H[0]:.0e}; largest |y|^2 = {y2.max():.1f} below the bound {bd:.1f}')
# ci-6: X = (x, y), x = -p/(mu kappa), G = i on x + i y
G = np.block([[np.zeros((3, 3)), -np.eye(3)], [np.eye(3), np.zeros((3, 3))]]); et = np.diag([1., 1, 1, -1, -1, -1]); y, p = rng.normal(size=(2, 3)); X = np.r_[-p, y]; Xd = np.r_[y, p]; ok = np.allclose(Xd, -G @ X) and np.isclose(.5 * p @ p + .5 * y @ y, .5 * X @ X) and np.isclose(.5 * p @ p - .5 * y @ y, .5 * X @ et @ X) and np.isclose(Xd @ et @ Xd + X @ et @ X, 0)
hat = lambda v: np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); r1, r2, r3, r4 = rng.normal(size=(4, 3)); b = lambda t: np.block([[hat(r1 + r2 * np.sin(t)), np.zeros((3, 3))], [np.zeros((3, 3)), hat(r3 + r4 * np.cos(1.4 * t))]]); Y = run(lambda t, z: -(b(t) + G) @ z, X, 60); n1 = (Y**2).sum(1)
br = np.block([[hat([0, 0, .5]), np.zeros((3, 3))], [np.zeros((3, 3)), -hat([0, 0, .5])]]); Y2 = run(lambda t, z: np.r_[z[6:] - (br + G) @ z[:6], (-br + G) @ z[6:]], np.r_[X, .05 * rng.normal(size=6)], 200); n2 = np.sqrt((Y2[:, :6]**2).sum(1)); nV = np.sqrt((Y2[:, 6:]**2).sum(1))
report('ci-6', ok and np.ptp(n1) < 1e-6 and np.ptp(nV) < 1e-6 and n2.max() > 2 * n2[0] and n2.max() < n2[0] + 200 * nV[0], f'X\' = -kappa G X, energy = E_6, Lagrangian = split form, split energy = 0; random rotations: |X|^2 constant to {np.ptp(n1):.0e} in the first-order law; in the square with momentum |V| = {nV[0]:.2f} and opposite rotations of the two triples |X| goes from {n2[0]:.1f} to {n2.max():.1f} in the time 200, at most linearly')
# ci-7
S6 = np.block([[np.zeros((6, 6)), np.eye(6)], [-np.eye(6), np.zeros((6, 6))]]); S3 = np.block([[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]]); hd = hs = 0; Hs = np.diag(np.r_[np.diag(et), np.diag(et)])
for _ in range(500): C = rng.normal(size=(12, 12)); C = C + C.T; C *= .3 / np.linalg.norm(C, 2); D = C[:6, :6] * .3 / np.linalg.norm(C[:6, :6], 2); hd += np.linalg.eigvals(S3 @ (np.eye(6) + D)).real.max() > 1e-6; hs += np.linalg.eigvals(S6 @ (Hs + C)).real.max() > 1e-6
report('ci-7', hd == 0 and hs > 400, f'500 random couplings of size 0.3: growing motions for the interior with one clock {hd}, for the split energy {hs}')
# ci-8: circular orbit, tidal tensor (GM/r^3)(1 - 3 n n), n turning with w = 1 = GM/r^3
rows = []
for k in (6.3, 3.7):
    f = lambda t, z: (lambda n: np.r_[z[3:], -k * k * z[:3] - z[:3] + 3 * n * (n @ z[:3])])(np.array([np.cos(t), np.sin(t), 0])); Y = run(f, rng.normal(size=6) * np.r_[np.ones(3) / k, np.ones(3)], 600, 3001); e = .5 * (Y[:, 3:]**2).sum(1) + .5 * k * k * (Y[:, :3]**2).sum(1); rows.append(e.max() / e.min())
report('ci-8', max(rows) < 1.5, f'tides on a circular orbit, 95 turns, kappa = 6.3 and 3.7 times the orbital rate: largest/smallest energy {rows[0]:.2f} and {rows[1]:.2f}')
print(f'{8 - bad} PASS, {bad} FAIL'); sys.exit(bad > 0)
