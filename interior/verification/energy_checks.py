"""Checks of the article: positive measures of energy, linear couplings, quanta. eta = diag(1,1,1,-1,-1,-1), X = (B, E), z = B + iE, G = multiplication by i.
pe-1: positive forms eta theta: nine parameters, invariant under all boosts only for eta itself.   pe-2: with duality three parameters, equal to twice the energy density of an observer.
pe-3: the infimum over all measures is |eta(X,X)|, over the measures with duality |q|.   pe-4: K with bounded motion: a commuting theta exists, its energy is conserved and positive.
pe-5: two rates: bounded iff 2 c_max < |a - b|.   pe-6: common rate: an arbitrarily weak mixing coupling makes the motion grow; definite eigenspaces are safe.
pe-7: L = alpha S + beta E0: energy density (alpha + beta S/E0) E6.   pe-8: its waves: determinant (exact).   pe-9: the same from the Hessian in random frames: growth for E0 alone, none for 0 <= beta <= alpha.
pe-10: the mass of a whole field is at least the integral of E0 (random superpositions of plane waves in a box).   pe-11: hidden times: a positive conserved form per wave exactly for real frequency.
pe-12: E0 alone: in every frame some direction has a growing wave.   pe-13: the shifted interior (Part I, Thm 9.12): both signs of energy at every frequency; a small coupling makes it grow.
pe-14: E+/kappa under slow change of the rate and at the parametric resonance.   pe-15: boosts keep the invariants of (X, P) and make E+ large.   pe-16: number of quanta of a wave packet for three observers.
"""
import sys
import numpy as np, sympy as sp
from scipy.linalg import expm, null_space, eig
rng = np.random.default_rng(7); bad = 0; I3 = np.eye(3); Z3 = np.zeros((3, 3)); eta = np.diag([1., 1, 1, -1, -1, -1]); G = np.block([[Z3, -I3], [I3, Z3]])
def report(n, ok, txt):
    global bad; bad += not ok; print(('PASS ' if ok else 'FAIL ') + n + ': ' + txt)
def hat(v): return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
def so33(r):  # random element of the identity component
    A = rng.normal(size=(6, 6)) * r; A = A - eta @ A.T @ eta; return expm(A / 2)
def real(O): return np.block([[O.real, -O.imag], [O.imag, O.real]])
def lor(r): return real(expm(hat(rng.normal(size=3) * r + 1j * rng.normal(size=3) * r)))
def q(X): z = X[:3] + 1j * X[3:]; return z @ z
def theta_of(R): return R @ eta @ np.linalg.inv(R)
# --- measures ---------------------------------------------------------------------------------------------------------------------------------------
basis = []
for i in range(6):
    for j in range(i): A = np.zeros((6, 6)); A[i, j] = 1; basis.append(A - eta @ A.T @ eta)
sym = [np.outer(a, b) + np.outer(b, a) for i, a in enumerate(np.eye(6)) for b in np.eye(6)[:i + 1]]
M = np.array([np.concatenate([(A.T @ S + S @ A).ravel() for A in basis]) for S in sym]).T
ker = null_space(M); S0 = sum(c * S for c, S in zip(ker[:, 0], sym)); tang = np.array([(eta @ (A @ eta - eta @ A)).ravel() for A in basis])
pos = min(np.linalg.eigvalsh((lambda g: (g + g.T) / 2)(eta @ theta_of(so33(.5)))).min() for _ in range(200))
report('pe-1', ker.shape[1] == 1 and np.allclose(S0 / S0[0, 0], eta) and np.linalg.matrix_rank(tang) == 9 and pos > 0, f'invariant forms: dimension {ker.shape[1]} (eta); positive measures: {np.linalg.matrix_rank(tang)} parameters, smallest eigenvalue {pos:.3f} > 0')
lb = [real(hat(e) * c) for e in np.eye(3) for c in (1, 1j)]; tG = np.array([(eta @ (A @ eta - eta @ A)).ravel() for A in lb]); err = 0; ok2 = True
g4 = np.diag([1., -1, -1, -1])
def F4(X):  # F^{mu nu} from (B, E); the sign convention of B only reverses the flux, so both directions t are tried below
    B, E = X[:3], X[3:]; F = np.zeros((4, 4)); F[1:, 0] = E; F[0, 1:] = -E; F[1:, 1:] = -hat(B); return F
def Th(X): F = F4(X); return F @ g4 @ F.T * -1 + .25 * g4 * np.sum((g4 @ F @ g4) * F)  # stress-energy tensor
for _ in range(100):
    X = rng.normal(size=6); T = Th(X)
    ok2 &= abs(T[0, 0] - X @ X / 2) < 1e-10
    v = rng.normal(size=3) * .6; R = real(expm(1j * hat(v))); ga = np.linalg.inv(R).T @ np.linalg.inv(R); n = v / np.linalg.norm(v); c = np.linalg.norm(v)
    best = min(abs(X @ ga @ X - 2 * (t @ g4 @ T @ g4 @ t)) for t in (np.r_[np.cosh(c), np.sinh(c) * n], np.r_[np.cosh(c), -np.sinh(c) * n])); err = max(err, best / (X @ ga @ X), abs(G.T @ ga @ G - ga).max())
report('pe-2', np.linalg.matrix_rank(tG) == 3 and err < 1e-10 and ok2, f'with duality: {np.linalg.matrix_rank(tG)} parameters; g(X,X) = 2 Theta(t,t), relative deviation {err:.1e}')
w1 = w2 = 9; r1 = r2 = 9
for _ in range(300):
    X = rng.normal(size=6)
    for r in (.3, 1.): R = np.linalg.inv(so33(r)); w1 = min(w1, (np.sum((R @ X)**2) - abs(X @ eta @ X))); L = lor(r); w2 = min(w2, np.sum((L @ X)**2) - abs(q(X)))
for _ in range(30):  # attained: boost along the direction that lowers the measure
    X = rng.normal(size=6); b, e = X[:3], X[3:]; nb, ne = np.linalg.norm(b), np.linalg.norm(e); ch = np.arctanh(min(nb, ne) / max(nb, ne)); K = np.block([[Z3, np.outer(b, e) / nb / ne], [np.outer(e, b) / nb / ne, Z3]]); r1 = min(r1, 9) if abs(np.sum((expm(-ch * K) @ X)**2) - abs(X @ eta @ X)) < 1e-9 else -1
    S = np.cross(b, e); u = S / np.linalg.norm(S); ps = .5 * np.arctanh(2 * np.linalg.norm(S) / (X @ X)); val = min(np.sum((real(expm(s * 1j * ps * hat(u))) @ X)**2) for s in (1, -1)); r2 = r2 if abs(val - abs(q(X))) < 1e-9 else -1
report('pe-3', w1 > -1e-9 and w2 > -1e-9 and r1 == 9 and r2 == 9, 'no measure below |eta(X,X)|, none with duality below |q|; both values attained (30 fields)')
# --- coupled oscillators ----------------------------------------------------------------------------------------------------------------------------
def flow(K): return np.block([[np.zeros((6, 6)), np.eye(6)], [-K, np.zeros((6, 6))]])
err = 0; mn = 9
for _ in range(50):
    R = so33(.4); lam = rng.uniform(.5, 4, 6); K = R @ np.diag(lam) @ np.linalg.inv(R); th = theta_of(R); g = eta @ th; g = (g + g.T) / 2
    err = max(err, abs(eta @ K - (eta @ K).T).max(), abs(th @ K - K @ th).max()); En = np.block([[g @ K, np.zeros((6, 6))], [np.zeros((6, 6)), g]]); A = flow(K); err = max(err, abs(A.T @ En + En @ A).max()); mn = min(mn, np.linalg.eigvalsh((En + En.T) / 2).min())
report('pe-4', err < 1e-8 and mn > 0, f'50 random K: theta commutes, energy conserved ({err:.1e}) and positive (smallest eigenvalue {mn:.3f})')
bad5 = 0; tot = 0
for _ in range(600):
    a, b = rng.uniform(.5, 4, 2); C = rng.normal(size=(3, 3)) * rng.uniform(.05, 1); K = np.block([[a * I3, C], [-C.T, b * I3]]); cm = np.linalg.svd(C)[1][0]
    if abs(2 * cm - abs(a - b)) < 1e-3: continue
    tot += 1; bad5 += (np.linalg.eigvals(flow(K)).real.max() < 1e-7) != (2 * cm < abs(a - b))
report('pe-5', bad5 == 0, f'{tot} random couplings of two halves with rates a, b: bounded exactly when 2 c_max < |a - b|')
ok = True; rates = []
for ep in (1e-1, 1e-3, 1e-5):
    C = rng.normal(size=(3, 3)); C /= np.linalg.svd(C)[1][0]; rates.append(np.linalg.eigvals(flow(np.block([[I3, ep * C], [-ep * C.T, I3]]))).real.max() / ep)
D = np.diag([1., 1, 1, 2, 2, 2]); safe = 0
for _ in range(300): S = rng.normal(size=(6, 6)); S = eta @ (S + S.T); S /= np.linalg.norm(S, 2); safe = max(safe, np.linalg.eigvals(flow(D + .1 * S)).real.max())
report('pe-6', max(abs(r - .5) for r in rates) < 2e-3 and safe < 1e-6, 'common rate 1, coupling of size eps = 1e-1, 1e-3, 1e-5: growth rate / eps = ' + ', '.join(f'{r:.4f}' for r in rates) + f'; separated rates: 300 couplings, growth {safe:.0e}')
# --- E0 in the law of the field ---------------------------------------------------------------------------------------------------------------------
al, be = sp.symbols('alpha beta', real=True); e = sp.symbols('e1:4', real=True); b = sp.symbols('b1:4', real=True); ev, bv = sp.Matrix(e), sp.Matrix(b); S = (ev.dot(ev) - bv.dot(bv)) / 2; P = ev.dot(bv); E0 = sp.sqrt(S**2 + P**2); L = al * S + be * E0
H = sum(x * sp.diff(L, x) for x in e) - L; E6 = (ev.dot(ev) + bv.dot(bv)) / 2
report('pe-7', sp.simplify(H - (al + be * S / E0) * E6) == 0, 'symbolic: E.D - L = (alpha + beta S/E0) E6')
w, kp, kt, a = sp.symbols('omega k_par k_perp a', real=True); r = sp.symbols('r', positive=True); s, p = sp.cos(2 * a), sp.sin(2 * a); lS = sp.cos(a) * r * e[0] - sp.sin(a) * r * b[0]; lP = sp.cos(a) * r * b[0] + sp.sin(a) * r * e[0]
L2 = (al + be * s) * S + be * p * P + be / r**2 * (-p * lS + s * lP)**2; A = sp.symbols('A1:4'); k = [kp, kt, 0]
f = [sp.I * w * A[i] for i in range(3)] + [sp.I * (k[1] * A[2] - k[2] * A[1]), sp.I * (k[2] * A[0] - k[0] * A[2]), sp.I * (k[0] * A[1] - k[1] * A[0])]
J = sp.Matrix(f).jacobian(A); Mx = J.H * sp.hessian(L2, list(e) + list(b)) * J; det = sp.simplify(Mx.det() - w**2 * (al + be * s)**2 * (w**2 - kp**2 - kt**2) * ((al + be) * (w**2 - kp**2) - (al - be) * kt**2))
full = sp.hessian(L, list(e) + list(b)); lam = sp.lambdify((e, b, al, be), full, 'numpy'); quad = sp.lambdify((a, r, al, be), sp.hessian(L2, list(e) + list(b)), 'numpy'); d = max(abs(np.array(lam((rr * np.cos(aa), 0, 0), (rr * np.sin(aa), 0, 0), x, y), float) - np.array(quad(aa, rr, x, y), float)).max() for aa, rr, x, y in rng.uniform(.1, 1.4, (20, 4)))
report('pe-8', det == 0 and d < 1e-10, f'symbolic: det = w^2 (alpha + beta cos 2a)^2 (w^2 - k^2)((alpha + beta)(w^2 - k_par^2) - (alpha - beta) k_perp^2); quadratic part agrees with the Hessian ({d:.0e})')
def freq(Hs, n):
    N = hat(n); Aa = Hs[:3, :3]; Cc = Hs[:3, 3:] @ N; Dd = N.T @ Hs[3:, 3:] @ N  # e = i w a, b = i n x a
    ev = eig(np.block([[Z3, I3], [-Dd, -(Cc + Cc.T)]]), np.block([[I3, Z3], [Z3, Aa]]), right=False); return ev[np.isfinite(ev) & (abs(ev) > 1e-5)]
out = {}
for nm, x, y in (('E0 alone', 0, 1), ('beta = alpha/2', 1, .5), ('beta = -alpha/2', 1, -.5), ('beta = 2 alpha', 1, 2)):
    c = v = 0
    for _ in range(300): X = rng.normal(size=6); n = rng.normal(size=3); n /= np.linalg.norm(n); fr = freq(np.array(lam(X[:3], X[3:], x, y), float), n); c += np.any(abs(fr.imag) > 1e-5); v = max(v, abs(fr[abs(fr.imag) < 1e-5].real).max(initial=0))
    out[nm] = (int(c), float(round(v, 4)))
report('pe-9', out['E0 alone'][0] > 0 and out['beta = 2 alpha'][0] > 0 and out['beta = alpha/2'][0] == 0 and out['beta = alpha/2'][1] < 1.0001 and out['beta = -alpha/2'][1] > 1.01, '300 random fields and directions, (cases with growth, largest speed): ' + '; '.join(f'{a_}: {b_}' for a_, b_ in out.items()))
# --- a whole field, hidden times --------------------------------------------------------------------------------------------------------------------
gap = 9
for _ in range(20):
    N = 12; ax = np.arange(N) * 2 * np.pi / N; Xg = np.stack(np.meshgrid(ax, ax, ax, indexing='ij'), -1); Ef = np.zeros((N, N, N, 3)); Bf = Ef.copy()
    for _ in range(4):
        kk = rng.integers(-2, 3, 3)
        if not kk.any(): continue
        nn = kk / np.linalg.norm(kk); pol = np.cross(nn, rng.normal(size=3)); ph = Xg @ kk + rng.uniform(0, 6); Ef += pol * np.cos(ph)[..., None]; Bf += np.cross(nn, pol) * np.cos(ph)[..., None]
    zz = Bf + 1j * Ef; U = .5 * (Ef**2 + Bf**2).sum(); Pm = np.cross(Ef, Bf).sum((0, 1, 2)); m2 = U**2 - Pm @ Pm; gap = min(gap, (np.sqrt(max(m2, 0)) - .5 * abs((zz**2).sum(-1)).sum()) / U)
report('pe-10', gap > -1e-9, f'20 random fields in a box: (M - integral of E0)/U at least {gap:.3f}')
ok = True
for _ in range(200):
    k2, m2, q2 = rng.uniform(0, 3, 3); W2 = k2 + m2 - q2; Af = np.array([[0, 1], [-W2, 0]]); forms = null_space(np.array([(Af.T @ Q + Q @ Af).ravel() for Q in (np.diag([1., 0]), np.diag([0., 1]), np.array([[0, 1.], [1, 0]]))]).T)
    Q = forms[0, 0] * np.diag([1., 0]) + forms[1, 0] * np.diag([0., 1]) + forms[2, 0] * np.array([[0, 1.], [1, 0]]); evq = np.linalg.eigvalsh(Q); ok &= forms.shape[1] == 1 and ((evq[0] * evq[1] > 0) == (W2 > 0))
report('pe-11', bool(ok), '200 waves: the one conserved quadratic form is definite exactly when k^2 + m^2 > q^2')
hit = 0
for _ in range(100):
    X = rng.normal(size=6); Hs = np.array(lam(X[:3], X[3:], 0, 1), float)
    hit += any(np.any(abs(freq(Hs, n).imag) > 1e-3) for n in (lambda N: N / np.linalg.norm(N, axis=1)[:, None])(rng.normal(size=(60, 3))))
report('pe-12', hit == 100, f'E0 alone, 100 random fields in random frames: {hit} have a growing wave among 60 directions')
def gen(b, r):  # z = (X, p): X' = eta p - b G X, p' = b G^T p with an extra force -r C X; |omega| = b; canonical
    J = np.block([[np.zeros((6, 6)), np.eye(6)], [-np.eye(6), np.zeros((6, 6))]]); Hh = np.block([[np.zeros((6, 6)), -b * G.T], [-b * G, eta]]); return J, Hh
J6, Hh = gen(1., 0); A0 = J6 @ Hh; ev, W = np.linalg.eig(A0); osc = abs(ev.real).max(); up = W[:, ev.imag > .5]; U_ = np.linalg.qr(up)[0]; sg = np.linalg.eigvalsh(U_.conj().T @ Hh @ U_); g0 = []
for ep in (1e-2, 1e-4):
    best = 0
    for _ in range(20): Cc = rng.normal(size=(12, 12)); Cc = Cc + Cc.T; Cc /= np.linalg.norm(Cc, 2); best = max(best, np.linalg.eigvals(J6 @ (Hh + ep * Cc)).real.max())
    g0.append(best / ep)
report('pe-13', osc < 1e-6 and np.linalg.matrix_rank(up, tol=1e-6) == 6 and (sg > 1e-6).sum() == 3 and (sg < -1e-6).sum() == 3 and min(g0) > .05, f'energy form at omega = kappa: signature ({(sg > 1e-6).sum()}, {(sg < -1e-6).sum()}); couplings of size 1e-2, 1e-4: growth rate / size = {g0[0]:.2f}, {g0[1]:.2f}')
from scipy.integrate import solve_ivp as ivp
def slow(kf, T, z): y = ivp(lambda t, y: np.r_[y[6:], -kf(t)**2 * y[:6]], (0, T), z, rtol=1e-10, atol=1e-10, method='DOP853').y[:, -1]; Ek = lambda y, k: .5 * (y[6:] @ y[6:] + k * k * y[:6] @ y[:6]); return Ek(y, kf(T)) / Ek(z, kf(0)), Ek(y, kf(T)) / kf(T) / (Ek(z, kf(0)) / kf(0))
z = rng.normal(size=12); out = [slow(lambda t: 2 + np.tanh(6 * t / T - 3) / np.tanh(3), T, z) for T in (4, 12, 50)]; res = slow(lambda t: 1 + .1 * np.sin(2 * t), 40 * np.pi, z)[1]
report('pe-14', abs(out[2][0] - 3) < 1e-2 and abs(out[2][1] - 1) < 1e-3 and abs(out[0][1] - 1) > 10 * abs(out[2][1] - 1) and res > 10, 'rate from 1 to 3 in the times 4, 12, 50: E+/kappa changes by ' + ', '.join(f'{abs(o[1] - 1):.0e}' for o in out) + f', E+ by the factor {out[2][0]:.3f}; rate shaken with frequency 2 kappa: E+/kappa grows by {res:.0f}')
gr = []; dv = 0
for _ in range(100):
    X, P = rng.normal(size=(2, 6)); n1, n2 = X[:3] / np.linalg.norm(X[:3]), X[3:] / np.linalg.norm(X[3:]); r = 5.; q1, q2 = np.r_[n1, 0 * n1], np.r_[0 * n2, n2]; B = np.eye(6) + (np.cosh(r) - 1) * (np.outer(q1, q1) + np.outer(q2, q2)) + np.sinh(r) * (np.outer(q1, q2) + np.outer(q2, q1)); inv = lambda X, P: np.array([X @ eta @ X, P @ eta @ P, X @ eta @ P]); dv = max(dv, abs(inv(B @ X, B @ P) - inv(X, P)).max()); gr.append(np.sum((B @ X)**2 + (B @ P)**2) / np.sum(X**2 + P**2))
report('pe-15', dv < 1e-8 and min(gr) > 100, f'100 random states boosted by the rapidity 5: the invariants of X and P change by less than {dv:.0e}, E+ grows by factors {min(gr):.0f} to {max(gr):.0f}')
kx, kr = np.meshgrid(np.linspace(-14, 24, 1901), np.linspace(1e-6, 9, 900), indexing='ij'); dA = (kx[1, 0] - kx[0, 0]) * (kr[0, 1] - kr[0, 0]) * 2 * np.pi * kr; f0 = lambda kx, kr: np.exp(-(kx - 1)**2 - .8 * (kr - 1.5)**2); rows = []
for v in (0, .6, .9): g = 1 / np.sqrt(1 - v * v); w = np.sqrt(kx**2 + kr**2); f = f0(g * (kx - v * w), kr); rows.append((np.sum(f * dA), np.sum(f * dA / w)))
rows = np.array(rows); report('pe-16', np.ptp(rows[:, 1]) / rows[0, 1] < 1e-3 and rows[2, 0] / rows[0, 0] > 2, f'wave packet seen at the speeds 0, 0.6, 0.9: energy in the ratios 1 : {rows[1, 0] / rows[0, 0]:.2f} : {rows[2, 0] / rows[0, 0]:.2f}, number of quanta equal to {np.ptp(rows[:, 1]) / rows[0, 1]:.0e}')
print(f'{16 - bad} PASS, {bad} FAIL'); sys.exit(bad > 0)
