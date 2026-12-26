"""Checks of the article: the norm field and the field reading.
Frame order (t, 1, 2, 3, u, v), eta = diag(1,-1,-1,-1,1,1); norm field: normal plane Pi = <e_u, e_v>, four-plane E (W in the article); measure theta = 2 P(Pi + u) - 1.
nf-1: norm field (8 parameters) and velocity (3) give the measure (9): g_theta = 2 u u - g~.   nf-2: random Kaluza-Klein metric: D theta = boosts by half the electric fields; identity and bound for E+.
nf-3: three connections on the same orbit: Levi-Civita of g (E+ changes), norm-compatible (constant), Levi-Civita of g~ (constant, also with normal momentum).   nf-4: constant field: growth rate = |E|; wave pulse: bounded.
nf-5: the fermion form does not see the mixed part of the connection.   nf-6: two bodies coupled by the two vectors: E+ grows.   nf-7: field reading with back-reaction: force, conserved quantities, rate 2|a|.
"""
import sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
rng = np.random.default_rng(5); bad = 0; eta = np.diag([1., -1, -1, -1, 1, 1]); PI = np.diag([0., 0, 0, 0, 1, 1])
def report(n, ok, txt):
    global bad; bad += not ok; print(('PASS ' if ok else 'FAIL ') + n + ': ' + txt, flush=True)
rk = lambda L: np.linalg.matrix_rank(np.array([np.ravel(l) for l in L]), tol=1e-9)
gens = [(lambda A: A - eta @ A.T @ eta)(np.outer(np.eye(6)[i], np.eye(6)[j])) for i in range(6) for j in range(i)]
# nf-1
def theta(PP, u, g): return 2 * PP + 2 * np.outer(u, g @ u) - np.eye(6)
u = np.array([np.sqrt(1.29), .2, .3, .4, 0, 0]); th = theta(PI, u, eta); com = lambda b, M: b @ M - M @ b; d8 = rk([com(b, PI) for b in gens]); d9 = rk([com(b, th) for b in gens]); d11 = rk([np.r_[com(b, PI).ravel(), b @ u] for b in gens]); gt = eta - 2 * PI
report('nf-1', (d8, d9, d11) == (8, 9, 11) and np.allclose(th @ th, np.eye(6)) and np.allclose(eta @ th, 2 * np.outer(eta @ u, eta @ u) - gt) and np.linalg.eigvalsh(eta @ th).min() > 0, f'orbits: norm field {d8}, measure {d9}, norm field with velocity {d11}; g_theta = 2uu - g~ is positive')
# Kaluza-Klein metrics, functions of the four coordinates only; g_MN = g4 + h_ab (dy + A)^a (dy + A)^b; analytic, derivatives by complex step
def KK(g4, h, A):
    def f(x, flip=1.):
        a = A(x); H = h(x) * flip; g = np.zeros((6, 6), complex); g[:4, :4] = g4(x) + a.T @ H @ a; g[4:, :4] = H @ a; g[:4, 4:] = (H @ a).T; g[4:, 4:] = H; return g
    return f
def chris(f, x, flip=1.):
    g = f(x, flip).real; d = np.zeros((6, 6, 6))
    for k in range(4): xx = x.astype(complex); xx[k] += 1e-30j; d[k] = f(xx, flip).imag / 1e-30
    low = .5 * (np.einsum('kij->ijk', d) + np.einsum('jik->ijk', d) - d); return g, np.einsum('ai,ijk->ajk', np.linalg.inv(g), low)  # G^a_{jk}
def PPi(g):  # g-orthogonal projector on the fibre
    V = np.eye(6)[:, 4:]; return V @ np.linalg.inv(V.T @ g @ V) @ V.T @ g
c1, c2, c3 = rng.normal(size=(3, 6, 4)) * .35; w = rng.normal(size=(6, 4)) * .8; ph = rng.normal(size=(3, 6))
Sm = [np.diag([1., 0, 0, 0]), np.diag([0, 1., 0, 0]), np.diag([0, 0, 1., 0]), np.diag([0, 0, 0, 1.]), np.eye(4)[[1, 0, 2, 3]] - np.diag([0, 0, 1, 1]), np.eye(4)[[0, 2, 1, 3]] - np.diag([1, 0, 0, 1])]
g4r = lambda x: np.diag([1., -1, -1, -1]) + sum(.08 * np.sin(w[i] @ x[:4] + ph[0, i]) * Sm[i] for i in range(6))
hr = lambda x: np.array([[1 + .15 * np.sin(w[0] @ x[:4]), .1 * np.cos(w[1] @ x[:4])], [.1 * np.cos(w[1] @ x[:4]), 1 - .1 * np.sin(w[2] @ x[:4])]])
Ar = lambda x: np.array([sum(c1[i] * np.sin(w[i] @ x[:4] + ph[1, i]) for i in range(3)), sum(c2[i] * np.cos(w[i] @ x[:4] + ph[2, i]) for i in range(3))])
def Efield(A, x, u4):  # E^a_mu = F^a_{mu nu} u^nu
    d = np.zeros((2, 4, 4))
    for k in range(4): xx = x.astype(complex); xx[k] += 1e-30j; d[:, k] = A(xx).imag / 1e-30
    return np.einsum('amn,n->am', d - np.swapaxes(d, 1, 2), u4)
def orbit(f, mode, T, u0, k=1., n=241, seed=1, fl=1.):
    def Q(g, G, x, u):  # mixed part of the connection along u:  D^C = D - (D P)(2P - 1)
        P = PPi(g); d = np.zeros((6, 6))
        for j in range(4): xx = x.astype(complex); xx[j] += 1e-30j; gg = f(xx); V = np.eye(6)[:, 4:]; d += u[j] * (V @ np.linalg.inv(V.T @ gg @ V) @ V.T @ gg).imag / 1e-30
        W = np.einsum('abc,b->ac', G, u); DP = d + W @ P - P @ W; return W, DP, P
    def rhs(t, z):
        x, u, X, Pm = z[:6], z[6:12], z[12:18], z[18:]; g, G = chris(f, x, fl); W, DP, P = Q(g, G, x, u)
        if mode == 'C': W = W + DP @ (np.eye(6) - 2 * P)
        return np.r_[u, -np.einsum('abc,b,c->a', G, u, u), Pm - W @ X, -k * k * X - W @ Pm]
    r = np.random.default_rng(seed); z = np.r_[np.zeros(6), u0, r.normal(size=12)]; s = solve_ivp(rhs, (0, T), z, t_eval=np.linspace(0, T, n), rtol=1e-11, atol=1e-11, method='DOP853'); return s.t, s.y.T, Q
def energy(f, y, k=1., til=False):
    g = f(y[:6]).real; u = y[6:12]; gt = g - 2 * g @ PPi(g); gg = 2 * np.outer(gt @ u, gt @ u) / (u @ gt @ u) - gt; return .5 * (y[18:] @ gg @ y[18:] + k * k * y[12:18] @ gg @ y[12:18])
f = KK(g4r, hr, Ar); x0 = np.zeros(6); g = f(x0).real
def hor(f, v4):  # horizontal unit lift
    g = f(x0).real; v = np.r_[v4, 0, 0]; v = v - PPi(g) @ v; return v / np.sqrt(v @ g @ v)
u0 = hor(f, np.array([1, .2, -.1, .15])); T = 12.
t, Y, Q = orbit(f, 'LC', T, u0); e = np.array([energy(f, y) for y in Y]); dn = dt = 0; rate = []
for y in Y[::12]:
    x, u, X, P = y[:6], y[6:12], y[12:18], y[18:]; g, G = chris(f, x); W, DP, PP = Q(g, G, x, u); th = theta(PP, u, g); Dth = 2 * DP; dn = max(dn, abs((PP @ u)).max()); gth = g @ th; L = np.linalg.cholesky(gth).T; N = np.linalg.norm(L @ Dth @ np.linalg.inv(L), 2)
    E = Efield(Ar, x, u[:4]); hs = np.linalg.cholesky(hr(x)).T; q = -np.linalg.inv(g4r(x)); Gm = hs @ E @ q @ E.T @ hs.T; dt = max(dt, abs(N - np.sqrt(np.linalg.eigvalsh(Gm).max()))); rate.append((.5 * (P @ g @ Dth @ P + X @ g @ Dth @ X), N))
fd = CubicSpline(t, e)(t[::12], 1); Ns = np.array([r[1] for r in rate]); ident = abs(fd - np.array([r[0] for r in rate]))[1:-1].max() / e.max(); bound = np.exp(np.trapezoid(np.interp(t, t[::12], Ns), t))
report('nf-2', dn < 1e-9 and dt < 1e-9 and ident < 1e-4 and e.max() / e[0] < bound and np.ptp(e) / e[0] > .05, f'random metric with moduli, body with zero normal momentum: norm of D theta = norm of the two electric fields to {dt:.0e} (values {Ns.min():.2f} to {Ns.max():.2f}); dE+/dtau as in the identity ({ident:.0e}); E+/E+(0) between {e.min() / e[0]:.2f} and {e.max() / e[0]:.2f}')
# nf-3
tC, YC, _ = orbit(f, 'C', T, u0); eC = np.array([energy(f, y) for y in YC]); sp = np.array([.5 * (y[18:] @ f(y[:6]).real @ y[18:] + y[12:18] @ f(y[:6]).real @ y[12:18]) for y in YC]); spL = np.array([.5 * (y[18:] @ f(y[:6]).real @ y[18:] + y[12:18] @ f(y[:6]).real @ y[12:18]) for y in Y])
un = u0 + np.r_[np.zeros(4), .5, -.3]; gt = f(x0, -1.).real; un = un / np.sqrt(un @ gt @ un); out = []
for v in (u0, un): tT, YT, _ = orbit(f, 'LC', T, v, fl=-1.); eT = np.array([energy(f, y) for y in YT]); out.append(np.ptp(eT) / eT[0])
sT = np.array([.5 * (y[18:] @ f(y[:6]).real @ y[18:] + y[12:18] @ f(y[:6]).real @ y[12:18]) for y in YT])
report('nf-3', np.ptp(eC) / eC[0] < 1e-8 and np.ptp(sp) < 1e-8 and np.ptp(spL) < 1e-8 and max(out) < 1e-8 and np.ptp(sT) / eT[0] > .01, f'variation of E+: Levi-Civita of g {np.ptp(e) / e[0]:.2f}, norm-compatible {np.ptp(eC) / eC[0]:.0e}, Levi-Civita of g~ {out[0]:.0e}, with normal momentum {out[1]:.0e}; the split energy is constant for the first two ({np.ptp(spL):.0e}, {np.ptp(sp):.0e}), varies by {np.ptp(sT) / eT[0]:.2f} for the third')
# nf-4: flat base, A^1 = -E x dt (constant electric field), body at rest; pulse A^1_y(t - x)
fl4 = lambda x: np.diag([1., -1, -1, -1]) + 0 * x[0]; id2 = lambda x: np.eye(2) + 0 * x[0]; E1, E2 = .06, .08
fe = KK(fl4, id2, lambda x: np.array([[-E1 * x[1], 0, 0, 0], [-E2 * x[1], 0, 0, 0]])); t, Y, _ = orbit(fe, 'LC', 150., np.eye(6)[0], n=301); e = np.array([energy(fe, y) for y in Y]); rt = np.polyfit(t[150:], np.log(e[150:]), 1)[0]
a0, s0 = .8, 1.5; pu = lambda x, c: a0 * np.exp(-(x[0] - x[1] - c)**2 / 2 / s0**2); Aw = lambda x: np.array([[0 * x[0], 0 * x[0], pu(x, 8), pu(x, 9.5)], [0 * x[0]] * 4]); fw = KK(fl4, id2, Aw); tw, Yw, _ = orbit(fw, 'LC', 60., np.eye(6)[0], n=301); ew = np.array([energy(fw, y) for y in Yw])
report('nf-4', abs(rt / .1 - 1) < .02 and np.ptp(ew[150:]) < 1e-7 and ew.max() / ew[0] < np.exp(4 * a0) and abs(ew[-1] / ew[0] - 1) > .01, f'constant fields (0.06, 0.08) in one direction: growth rate {rt:.4f}, predicted 0.1; after a wave pulse E+ is constant again, changed by the factor {ew[-1] / ew[0]:.2f} (bound {np.exp(4 * a0):.0f})')
# nf-5: gamma matrices real 8x8 of signature (3,3), order (t,1,2,3,u,v); C0 = -gamma_t
s1, s3, ep, I2 = np.array([[0, 1.], [1, 0]]), np.diag([1., -1]), np.array([[0, 1.], [-1, 0]]), np.eye(2); kp = lambda a, b, c: np.kron(a, np.kron(b, c))
g_ = [kp(s1, I2, I2), kp(ep, I2, I2), kp(s3, ep, I2), kp(s3, s3, ep), kp(s3, s1, I2), kp(s3, s3, s1)]; cl = max(np.abs(g_[a] @ g_[b] + g_[b] @ g_[a] - 2 * eta[a, b] * np.eye(8)).max() for a in range(6) for b in range(6)); C0 = -g_[0]; asym = lambda M: np.linalg.norm(M - M.T)
F = max(asym(C0 @ g_[a] @ g_[b] @ g_[p]) for a in range(4) for b in range(4) for p in (4, 5) if a != b); H = max(asym(C0 @ (g_[4] @ g_[b] @ g_[5] + g_[5] @ g_[b] @ g_[4])) for b in range(4))
tr = [asym(C0 @ g_[a] @ g_[a] @ g_[4]) for a in range(4)]; F2 = max(asym(C0 @ g_[p] @ g_[a] @ g_[b]) for a in range(4) for b in range(a) for p in (4, 5)); md = max(asym(C0 @ g_[p] @ g_[p] @ g_[b]) for b in range(4) for p in (4, 5))
report('nf-5', cl < 1e-12 and F < 1e-12 and tr[0] > 1 and md < 1e-12 and H < 1e-12 and F2 < 1e-12, f'antisymmetric part of C gamma^a gamma^b gamma^p: {F:.0e} for a != b in E (the field strengths along E), {F2:.0e} with p first, {max(H, md):.0e} for the moduli; {tr[0]:.0f} for a = b (volume of the leaves)')
# nf-6: two bodies at distance r along e_1, dipoles d = K/2, K^i_a = boost charges
def K(X, P): return np.array([[X[i] * P[a] - X[a] * P[i] for a in (4, 5)] for i in (1, 2, 3)])  # eta-lowered below
D3 = np.diag([-2., 1, 1])
def two(lam):
    B = {(i, a): (lambda A: A)(np.outer(np.eye(6)[i], np.eye(6)[a]) + np.outer(np.eye(6)[a], np.eye(6)[i])) for i in (1, 2, 3) for a in (4, 5)}  # boost, eta-antisymmetric
    ch = lambda X, P: np.array([[P @ eta @ B[i, a] @ X for a in (4, 5)] for i in (1, 2, 3)])
    def rhs(t, z):
        X1, P1, X2, P2 = z.reshape(4, 6); c1, c2 = lam * D3 @ ch(X2, P2), lam * D3 @ ch(X1, P1); b1 = sum(c1[i - 1, a - 4] * B[i, a] for i, a in B); b2 = sum(c2[i - 1, a - 4] * B[i, a] for i, a in B); return np.r_[P1 + b1 @ X1, -X1 + b1 @ P1, P2 + b2 @ X2, -X2 + b2 @ P2]
    H = lambda z: (lambda X1, P1, X2, P2: .5 * sum(v @ eta @ v for v in (X1, P1, X2, P2)) + lam * np.sum(ch(X1, P1) * (D3 @ ch(X2, P2))))(*z.reshape(4, 6)); return rhs, H
res = []
for seed in range(4):
    z = np.random.default_rng(seed).normal(size=24); rhs, H = two(.02); ev = lambda t, z: z @ z - 1e4 * (z0 @ z0); z0 = z; ev.terminal = True; s = solve_ivp(rhs, (0, 400), z, events=ev, rtol=1e-10, atol=1e-10, method='DOP853'); E = (s.y**2).sum(0); hh = H(s.y[:, -1]) - H(z); res.append((E.max() / E[0], s.t[-1], abs(hh)))
report('nf-6', all(r[0] > 1e3 for r in res) and max(r[2] for r in res) < 1e-2, 'strength 0.02, four random starts: E+ grows by more than 1e3 at tau = ' + ', '.join(f'{r[1]:.0f}' for r in res) + f'; the total energy is conserved to {max(r[2] for r in res):.0e}')
# nf-7: Schwarzschild M = 1, interior a two-form carried with Levi-Civita, body mass m; M a_mu = <P, R_{nu mu} X> u^nu, M = m + E
def geo(x):
    r, th = x[1], x[2]; F = 1 - 2 / r; s, c = np.sin(th), np.cos(th); g = np.diag([F, -1 / F, -r * r, -r * r * s * s]); C = np.zeros((4, 4, 4)); C[0, 0, 1] = C[0, 1, 0] = 1 / r**2 / F; C[1, 0, 0] = F / r**2; C[1, 1, 1] = -1 / r**2 / F; C[1, 2, 2] = -r * F; C[1, 3, 3] = -r * F * s * s
    C[2, 1, 2] = C[2, 2, 1] = C[3, 1, 3] = C[3, 3, 1] = 1 / r; C[2, 3, 3] = -s * c; C[3, 2, 3] = C[3, 3, 2] = c / s; return g, C
def riem(x):  # R^a_{b mn}
    g, C = geo(x); d = np.zeros((4, 4, 4, 4)); h = 1e-4
    for k in (1, 2): e = np.eye(4)[k] * h; d[k] = (8 * (geo(x + e)[1] - geo(x - e)[1]) - geo(x + 2 * e)[1] + geo(x - 2 * e)[1]) / 12 / h
    return np.einsum('mabn->abmn', np.einsum('manb->mabn', d)) - np.einsum('nabm->abmn', np.einsum('namb->nabm', d)) + np.einsum('amc,cnb->abmn', C, C) - np.einsum('anc,cmb->abmn', C, C)
ip = lambda g, A, B: -.5 * np.einsum('ab,cd,ac,bd', A, B, g, g)  # split form on two-forms, + on electric part
def gu(g, u, F): Fl = g @ F @ g; TT = -F @ g @ F.T + .25 * np.linalg.inv(g) * np.sum(Fl * F); ul = g @ u; return 2 * ul @ TT @ ul
def self_body(m, amp, T, k=.5, seed=2):
    x0 = np.array([0, 8., np.pi / 2, 0]); g, C = geo(x0); v = np.array([0, .02, .008, .045]); u = v.copy(); u[0] = np.sqrt((1 - v[1:] @ g[1:, 1:] @ v[1:]) / g[0, 0]); sc = np.diag(1 / np.sqrt(abs(np.diag(g)))); r = np.random.default_rng(seed); A, B = r.normal(size=(2, 4, 4)) * amp; X = sc @ (A - A.T) @ sc; P = sc @ (B - B.T) @ sc
    ES = .5 * (ip(g, P, P) + k * k * ip(g, X, X)); M = m + ES
    def force(x, u, X, P): g, C = geo(x); R = np.einsum('abnm,n->abm', riem(x), u); f = np.array([ip(g, P, R[:, :, j] @ X + X @ R[:, :, j].T) for j in range(4)]); return np.linalg.inv(g) @ f / M
    def rhs(t, z): x, u = z[:4], z[4:8]; X, P = z[8:24].reshape(4, 4), z[24:].reshape(4, 4); g, C = geo(x); W = np.einsum('abc,b->ac', C, u); a = force(x, u, X, P) if amp else 0; d = lambda F: -(W @ F + F @ W.T); return np.r_[u, a - W @ u, (P + d(X)).ravel(), (-k * k * X + d(P)).ravel()]
    s = solve_ivp(rhs, (0, T), np.r_[x0, u, X.ravel(), P.ravel()], t_eval=np.linspace(0, T, 301), rtol=1e-9, atol=1e-11, method='DOP853'); out = []
    for z in s.y.T:
        x, u = z[:4], z[4:8]; X, P = z[8:24].reshape(4, 4), z[24:].reshape(4, 4); g, C = geo(x); ul = g @ u; L = C[:, 0, :]; a = force(x, u, X, P); pt = -M * ul[0] + ip(g, P, L @ X + X @ L.T); pf = -M * ul[3] + ip(g, P, C[:, 3, :] @ X + X @ C[:, 3, :].T)
        out.append((.5 * (ip(g, P, P) + k * k * ip(g, X, X)), .5 * (gu(g, u, P) + k * k * gu(g, u, X)), pt, pf, np.sqrt(max(-a @ g @ a, 0)), u @ g @ u))
    return s.t, np.array(out)
rows = []
for m in (40., 400.): t, o = self_body(m, .6, 200.); cons = max(np.ptp(o[:, 0]), np.ptp(o[:, 2]) / abs(o[0, 2]), np.ptp(o[:, 3]) / abs(o[0, 3]), np.ptp(o[:, 5])); bnd = np.exp(2 * np.trapezoid(o[:, 4], t)); rows.append((m, cons, np.ptp(o[:, 1]) / o[0, 1], o[:, 1].max() / o[0, 1], bnd, o[:, 4].max()))
report('nf-7', all(r[1] < 1e-6 and r[3] <= bndr for r, bndr in ((r, r[4] * 1.0001) for r in rows)) and 5 < rows[0][2] / rows[1][2] < 20, 'interior acting back on the orbit: split energy, both Killing momenta and u.u constant to ' + f'{max(r[1] for r in rows):.0e}; E+ varies by ' + ', '.join(f'{r[2]:.1e} for m = {r[0]:.0f}' for r in rows) + ' (falls like 1/m), below the bound')
print(f'{7 - bad} PASS, {bad} FAIL'); sys.exit(bad > 0)
