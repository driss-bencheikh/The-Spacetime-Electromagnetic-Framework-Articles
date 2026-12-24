"""Checks of the article: gravity at one point. Units G = c = 1, charges q = e/4pi (in gc-9 q = e/sqrt(4 pi) and the field times sqrt(4 pi)), metric diag(1,-1,-1,-1). Q = E + iH is the Weyl tensor as a complex symmetric matrix.
gc-1: one point: what the transformations that fix the Weyl tensor fix (types I, D, N).   gc-2: one mass: R from Q and first derivatives, u and m.
gc-3: the field of a charge on the same worldline is an eigenvector of Q; lam^3/mu^2 = q^3/m^2 without derivatives.   gc-4: two masses at rest: principal observer, where it is undefined.
gc-5: two slowly moving masses: the local clock is the mean weighted with the tides.   gc-6: far away its transverse part is the common clock.
gc-7: ranks: how many masses, or charged masses, the derivatives up to order n separate; recovery of P = sum m u.   gc-8: centre of mass and centre of charge.
gc-9: exact: Reissner-Nordstroem and Kerr-Newman: distance, charge and mass from the two fields.   gc-10: the eigenframe is a frame of the arena: eight octants.
gc-11: charge of matter and gravity at one point give the temporal triple.
"""
import sys, itertools
import numpy as np
from scipy.optimize import least_squares
from jets import table, mul
rng = np.random.default_rng(12); eta = np.diag([1., -1, -1, -1]); I4 = np.eye(4); norm = np.linalg.norm; bad = 0
def report(n, ok, txt):
    global bad; bad += not ok; print(('PASS ' if ok else 'FAIL ') + n + ': ' + txt)
eps3 = np.zeros((3, 3, 3)); eps4 = np.zeros((4,) * 4)
for p in itertools.permutations(range(3)): eps3[p] = np.linalg.det(np.eye(3)[list(p)])
for p in itertools.permutations(range(4)): eps4[p] = np.linalg.det(I4[list(p)])
# --- Taylor polynomials in four variables, one row -------------------------------------------------------------------------------------------------
def T(M): n = len(table(M)[0]); X = np.zeros((4, 1, n)); [X.__setitem__((i, 0, table(M)[1][tuple(int(j == i) for j in range(4))]), 1) for i in range(4)]; one = np.zeros((1, n)); one[0, 0] = 1; return X, one
def isq(a, M):                                                           # a^(-1/2)
    b = np.zeros_like(a); b[:, 0] = a[:, 0]**-.5
    for _ in range(4): t = -mul(a, mul(b, b, M), M); t[:, 0] += 3; b = mul(b, t, M) / 2
    return b
def D(M): return table(M)[5]
def pots(P, M):                                                          # rows (q, m, x, v): q u/rho and h = -4 m (u u - eta/2)/rho, uniform motion, position x at time 0; origin = field point
    X, one = T(M); A = 0; h = 0
    for b in np.asarray(P).reshape(-1, 8):
        v = b[5:]; g = (1 - v @ v)**-.5; u = g * np.r_[1, -v]; Y = [X[0] + 0j] + [X[i + 1] - b[2 + i] * one for i in range(3)]; s = sum(u[i] * Y[i] for i in range(4))
        ir = isq(mul(s, s, M) - mul(Y[0], Y[0], M) + sum(mul(Y[i], Y[i], M) for i in (1, 2, 3)), M)[0]; A = A + b[0] * np.multiply.outer(u, ir); h = h - 4 * b[1] * np.multiply.outer(np.outer(u, u) - eta / 2, ir)
    return A, h
def fjet(A, M): d = D(M); return np.array([[A[b] @ d[a].T - A[a] @ d[b].T for b in range(4)] for a in range(4)])
def rjet(h, M):                                                          # linearised curvature
    d = D(M); dd = np.array([[h @ d[a].T @ d[b].T for b in range(4)] for a in range(4)]); return .5 * (np.einsum('nrmsx->mnrsx', dd) + np.einsum('msnrx->mnrsx', dd) - np.einsum('mrnsx->mnrsx', dd) - np.einsum('nsmrx->mnrsx', dd))
def Qof(R): E = -R[0, 1:, 0, 1:]; H = np.einsum('ikl,jkl->ij', eps3, R[0, 1:, 1:, 1:]) / 2; return E + 1j * H
def fof(F): return F[0, 1:] + 1j * np.array([-F[2, 3], F[1, 3], -F[1, 2]])
def fields(P): A, h = pots(P, 2); return fof(fjet(A, 2)[..., 0].real), Qof(rjet(h, 2)[..., 0].real)
def move(P, x): P = np.array(P, float).reshape(-1, 8); P[:, 2:5] += P[:, 5:] * x[0] - x[1:]; return P
def split(f, lam): E, B = f.real, f.imag; u = (E @ E + B @ B) / 2; return (np.cross(E, B) + lam.real * E + lam.imag * B) / (u + abs(lam)**2 / 2)
def single(Q): mu = -np.trace(Q @ Q @ Q) / np.trace(Q @ Q); N = (np.eye(3) - Q / mu) / 3; j = np.argmax(abs(np.diag(N))); return mu, N[:, j] / np.sqrt(N[j, j])            # Q = mu (1 - 3 n n^T)
def grad(g, h=1e-3): return np.array([(-g(2 * h * e) + 8 * g(h * e) - 8 * g(-h * e) + g(-2 * h * e)) / 12 / h for e in I4])
form = lambda f: np.block([[np.zeros((1, 1)), f.real[None]], [-f.real[:, None], -np.einsum('ijk,k->ij', eps3, f.imag)]])
def observer(Q):                                                         # the vector for which all eigenvectors of Q are purely electric
    w, V = np.linalg.eig(Q); V = V / np.sqrt((V * V).sum(0)); _, s, W = np.linalg.svd(np.vstack([form(-1j * V[:, a]) for a in range(3)])); e = W[-1] / W[-1][0]; return e / np.sqrt(e @ eta @ e), s[-1] / s[0], s[-2] / s[0], w
def body(q=1., m=1., x=None, vmax=.6): v = rng.normal(size=3); v *= rng.uniform(.1, vmax) / norm(v); return np.r_[q, m, rng.normal(size=3) * 1.2 if x is None else x, v]

J = [np.array([[0, 0, 0], [0, 0, -1], [0, 1, 0]]) + 0j, np.array([[0, 0, 1], [0, 0, 0], [-1, 0, 0]]) + 0j, np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0]]) + 0j]; so = J + [1j * j for j in J]
vec = []                                                                 # the same generators on four-vectors, from f -> gf: solve X^T F + F X = -form(g f)
prs = [(a, b) for a in range(4) for b in range(a + 1, 4)]; cx = [np.eye(3)[i] * c for c in (1, 1j) for i in range(3)]
lor = [];
for i in range(1, 4): K = np.zeros((4, 4)); K[0, i] = K[i, 0] = 1; lor.append(K)
for i, j in ((1, 2), (2, 3), (3, 1)): K = np.zeros((4, 4)); K[i, j], K[j, i] = -1, 1; lor.append(K)
act = lambda X: np.concatenate([(lambda G: np.array([G[a, b] for a, b in prs]))(-X.T @ form(c) - form(c) @ X) for c in cx]); LA = np.array([act(X) for X in lor]).T
for g in so: c, r, *_ = np.linalg.lstsq(LA, np.concatenate([[form(g @ c)[a, b] for a, b in prs] for c in cx]), rcond=None); vec.append(sum(t * X for t, X in zip(c, lor)))
def stab(Q): A = np.array([np.r_[(g @ Q - Q @ g).real.ravel(), (g @ Q - Q @ g).imag.ravel()] for g in so]).T; _, s, V = np.linalg.svd(A); r = int((s > 1e-9).sum()); return [sum(c * X for c, X in zip(v, vec)) for v in V[r:]]
n = np.array([1, 0, 0]) + 0j; e = np.array([0, 1, 1j]); QN = np.outer(e, e); QD = np.eye(3) - 3 * np.outer(n, n); QI = np.diag([1, .3 + .4j, -1.3 - .4j]); out = []
for Q in (QI, QD, QN): S = stab(Q); out.append((len(S), 4 - int(np.linalg.matrix_rank(np.vstack(S), tol=1e-9) if S else 0)))
SN = stab(QN); kN = np.linalg.svd(np.vstack(SN))[2][-1]; flips = [np.diag([1., *s]) for s in ((1, -1, -1), (-1, 1, -1), (-1, -1, 1))]; fixI = 4 - np.linalg.matrix_rank(np.vstack([F - I4 for F in flips])); C = [np.allclose(F[1:, 1:] @ QI @ F[1:, 1:], QI) for F in flips]
m = 0
for _ in range(50): P = [body(), body()]; Q = fields(P)[1]; m = max(m, abs(np.trace(Q)) / norm(Q), norm(Q - Q.T) / norm(Q))
report('gc-1', out == [(0, 4), (2, 0), (2, 1)] and fixI == 1 and all(C) and abs(kN @ eta @ kN) < 1e-12 and m < 1e-12, f"stabiliser dimension and fixed vectors: I {out[0][0]} (only three half turns, fixing {fixI} vector, the observer), D {out[1]}, N {out[2]}, light-like")

m2 = 0
for _ in range(8):
    b = body(q=.7, m=1.3); v = b[5:]; u = np.r_[1, v] / np.sqrt(1 - v @ v); X = -np.r_[0, b[2:5]]; rho = np.sqrt((u @ eta @ X)**2 - X @ eta @ X); Rs = []
    for sg in (1, -1):
        mu, nn = single(fields(b)[1]); k = np.r_[1, split(nn, sg + 0j)]; G = grad(lambda x: np.log(abs(single(fields(move(b, x))[1])[0]))); Rs.append(-3 * k / (k @ G))
    Rs.sort(key=lambda R: -R[0]); d = Rs[0] - Rs[1]; r = np.sqrt(d @ eta @ d) / 2; ev = -Rs[0]; m2 = max(m2, norm(d / 2 / r - u), abs(r / rho - 1), abs(mu.real * r**3 / 1.3 - 1), abs(mu.imag / mu.real), norm(ev[1:] - b[2:5] - v * ev[0]) / norm(ev), abs(ev @ eta @ ev))
report('gc-2', m2 < 1e-7, f"one moving mass: R = -3k/(k.d log mu), u and rho from the two roots, m = mu rho^3, {m2:.0e}")

m3 = 0
for _ in range(20): b = body(q=.7, m=1.3); f, Q = fields(b); l = np.sqrt(f @ f); mu, nn = single(Q); m3 = max(m3, norm(np.cross(f, Q @ f)) / norm(f) / norm(Q @ f), norm(Q - mu * (np.eye(3) - 3 * np.outer(f, f) / (f @ f))) / norm(Q), abs(abs(l)**3 / mu.real**2 / (.7**3 / 1.3**2) - 1))
dev = lambda f, Q: norm(Q @ f + 2 * single(Q)[0] * f) / norm(Q) / norm(f); m3 = max(m3, max(dev(*fields(body())) for _ in range(20)))
a, b = body(q=1, m=0), body(q=0, m=1); off = dev(*fields([a, b])); fr, Qr = fields([np.r_[1., 0, 1, 0, 0, 0, 0, 0], np.r_[0, 1., 0, 1, 0, 0, 0, 0]]); rt = (norm(np.cross(fr, Qr @ fr)), dev(fr, Qr))
report('gc-3', m3 < 1e-10 and off > 1e-2 and rt[0] < 1e-12 and rt[1] > .1, f"charge and mass on one worldline: Q = mu (1 - 3 f f/(f.f)), lam^3/mu^2 = q^3/m^2, {m3:.0e}; Qf + 2 mu f = 0 on one worldline, {off:.2f} (relative) on two; at a right angle f is an eigenvector but this is {rt[1]:.2f}")

m4 = 0; m1_, m2_ = 1., 2.; c = lambda x: [np.r_[1, m1_, np.zeros(3) - x, 0, 0, 0], np.r_[1, m2_, np.array([2., 0, 0]) - x, 0, 0, 0]]
for _ in range(20): x = rng.normal(size=3) * 2; o, s0, s1, w = observer(fields(c(x))[1]); m4 = max(m4, norm(o - I4[0])); 
rat = (m1_ / m2_)**(1 / 3); r2 = 2 / np.sqrt(1 + rat**2); r1 = rat * r2; xc = r1**2 / 2; yc = np.sqrt(r1**2 - xc**2); w = np.linalg.eigvalsh(fields(c(np.array([xc, yc, 0])))[1].real); wa = np.linalg.eigvalsh(fields(c(np.array([.7, 0, 0])))[1].real); gen = min(np.min(np.diff(np.linalg.eigvalsh(fields(c(np.array([x, y, 0])))[1].real))) for x, y in ((.5, .4), (1, 2), (3, 1), (-1, .5)))
report('gc-4', m4 < 1e-9 and abs(w[1] - w[0]) < 1e-12 and abs(wa[2] - wa[1]) < 1e-12 and gen > 1e-3, "two masses at rest: the principal observer is the rest frame; two eigenvalues agree on the axis and on one circle")

vs = [np.array([.3, -.2, .5]), np.array([-.4, .6, .1])]; x = np.array([.8, 1.1, -.3]); er = []
for t in (1e-2, 5e-3):
    P = c(x); P[0][5:] = t * vs[0]; P[1][5:] = t * vs[1]; o = observer(fields(P)[1])[0]; Es = [fields(p)[1].real for p in c(x)]; w, V = np.linalg.eigh(sum(Es)); cr = lambda v: np.einsum('ikj,k->ij', eps3, v); S = V.T @ sum(cr(v) @ E - E @ cr(v) for v, E in zip(vs, Es)) @ V; s = np.sign(np.linalg.det(V)); loc = s * V @ np.array([S[1, 2] / (w[1] - w[2]), S[2, 0] / (w[2] - w[0]), S[0, 1] / (w[0] - w[1])]); er.append(norm(o[1:] / o[0] / t - loc))
report('gc-5', er[0] < 1e-2 and er[1] < .55 * er[0], f"slow masses: velocity of the principal observer against the tidal mean, relative error {er[0]:.1e}, {er[1]:.1e} at half the speed")

com = (m1_ * vs[0] + m2_ * vs[1]) / 3; dirn = np.array([.48, .6, .64]); res = []
for r in (30., 60., 120.): P = c(r * dirn + np.array([4 / 3, 0, 0])); P[0][5:] = 1e-4 * vs[0]; P[1][5:] = 1e-4 * vs[1]; o = observer(fields(P)[1])[0]; w = o[1:] / o[0] / 1e-4; res.append((r * norm((w - com) - dirn * (dirn @ (w - com))), dirn @ (w - com)))
report('gc-6', max(r[0] for r in res) < 1.5 * min(r[0] for r in res) and max(abs(q[1]) / t for q, t in zip(res, (30, 60, 120))) < 1.2 * min(abs(q[1]) / t for q, t in zip(res, (30, 60, 120))), f"far from two masses: transverse difference to the common clock times r: {res[0][0]:.2f}, {res[1][0]:.2f}, {res[2][0]:.2f}; along the ray it grows like r: {res[0][1]:.1f}, {res[1][1]:.1f}, {res[2][1]:.1f}")

def jetdata(P, n, el): A, h = pots(P, n + 2); keep = lambda a, o: a[..., :sum(sum(q) <= n for q in table(n + 2)[0])].reshape(-1); return np.concatenate([keep(rjet(h, n + 2), 0)] + ([keep(fjet(A, n + 2), 0)] if el else []))
def jacob(P, n, el): P = np.asarray(P, float).ravel(); return np.array([jetdata(P + 1e-30j * e, n, el).imag / 1e-30 for e in np.eye(len(P))]).T
def rank(N, n, el): P = np.array([body(q=rng.uniform(.5, 2), m=rng.uniform(.5, 2)) for _ in range(N)]); J = jacob(P, n, el); J = J if el else np.delete(J, np.arange(0, 8 * N, 8), 1); J = J / norm(J, axis=0); s = np.linalg.svd(J, compute_uv=False); return int((s > 1e-9 * s[0]).sum())
tab = {('mass', n): [rank(N, n, 0) for N in Ns] for n, Ns in ((0, (1, 2, 3)), (1, (1, 2, 3, 4, 5)))}; tab.update({('both', n): [rank(N, n, 1) for N in Ns] for n, Ns in ((0, (1, 2, 3)), (1, (1, 2, 5, 6, 7)))})
P0 = np.array([body(q=0, m=1.), body(q=0, m=.6)]); y = jetdata(P0, 1, 0).real; free = np.r_[1:8, 9:16]; fill = lambda p: (lambda z: (z.__setitem__(free, p), z)[1])(np.zeros(16)); hit = 0; mP = 0; mom = lambda P: sum(b[1] * np.r_[1, b[5:]] / np.sqrt(1 - b[5:] @ b[5:]) for b in P.reshape(-1, 8))
for _ in range(5):
    s = least_squares(lambda p: jetdata(fill(p), 1, 0).real - y, P0.ravel()[free] * (1 + .1 * rng.normal(size=14)), jac=lambda p: jacob(fill(p), 1, 0)[:, free], x_scale='jac', xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=200)
    if norm(s.fun) < 1e-10 * norm(y): hit += 1; mP = max(mP, norm(mom(fill(s.x)) - mom(P0)))
report('gc-7', tab[('mass', 1)][:2] == [7, 14] and hit >= 3 and mP < 1e-7, f"ranks {tab}; P = sum m u of two masses recovered in {hit} of 5 runs, error {mP:.0e}")

ce = lambda x: [np.r_[1., m1_, np.zeros(3) - x, 0, 0, 0], np.r_[.5, m2_, np.array([2., 0, 0]) - x, 0, 0, 0]]; res = []
for r in (20., 40., 80.):
    x0 = np.array([1., 0, 0]) + r * dirn; f, Q = fields(ce(x0)); k = lambda n_: np.r_[1, n_ * np.sign(n_ @ dirn)]; w, V = np.linalg.eigh(Q.real); kg, ke = k(V[:, 0]), k(f.real / norm(f)); lg = lambda x: np.log(-np.linalg.eigvalsh(fields(ce(x0 + x[1:]))[1].real)[0]); le = lambda x: np.log(norm(fields(ce(x0 + x[1:]))[0]))
    Rg, Re = -3 * kg / (kg @ grad(lg, 1e-3 * r)), -2 * ke / (ke @ grad(le, 1e-3 * r)); res.append((r * norm(x0 - Rg[1:] - [4 / 3, 0, 0]), r * norm(x0 - Re[1:] - [2 / 3, 0, 0]), (Rg - Re)[1]))
report('gc-8', all(max(r[i] for r in res) < 1.3 * min(r[i] for r in res) for i in (0, 1)) and abs(res[-1][2] + 2 / 3) < .05, f"far from two bodies: gravity leads to the centre of mass, light to the centre of charge (errors times r: {res[-1][0]:.2f}, {res[-1][1]:.2f}); difference {res[-1][2]:.3f} -> -2/3")

def KN(x, Mm, q, a, M=2):                                                # Kerr-Newman in Kerr-Schild form: g = eta - 2 H k k, A = q r^3/(r^4 + a^2 z^2) k
    X, one = T(M); X = [X[i] + 0j + x[i] * one for i in range(4)]; sq = lambda p: mul(p, p, M); b = sum(sq(X[i]) for i in (1, 2, 3)) - a * a * one; rad = sq(b) + 4 * a * a * sq(X[3]); r2 = (b + mul(rad, isq(rad, M), M)) / 2; ir = isq(r2, M); r = mul(r2, ir, M); iS = isq(sq(sq(r2) + a * a * sq(X[3])), M); ia = isq(sq(r2 + a * a * one), M)
    k = [one, -mul(mul(r, X[1], M) + a * X[2], ia, M), -mul(mul(r, X[2], M) - a * X[1], ia, M), -mul(X[3], ir, M)]; H = mul(Mm * mul(r, r2, M) - q * q / 2 * r2, iS, M); A = q * mul(mul(r, r2, M), iS, M); kk = [[mul(k[i], k[j], M) for j in range(4)] for i in range(4)]
    return np.array([[eta[i, j] * one[0] - 2 * mul(H, kk[i][j], M)[0] for j in range(4)] for i in range(4)]).real, np.array([mul(A, k[i], M)[0] for i in range(4)]).real, np.array([k[i][0, 0] for i in range(4)]).real, r[0, 0].real
def KNfields(x, *p):
    g, A, k, r = KN(x, *p); M = 2; d = D(M); g0 = g[..., 0]; gi = np.linalg.inv(g0); dg = np.array([(g @ d[a].T)[..., 0] for a in range(4)]); Gl = .5 * (np.einsum('bac->abc', dg) + np.einsum('cab->abc', dg) - dg)                          # Gl[a,b,c] = Gamma_{a,bc}
    R = rjet(g, M)[..., 0] + np.einsum('lk,lnr,kms->mnrs', gi, Gl, Gl) - np.einsum('lk,lns,kmr->mnrs', gi, Gl, Gl); Ric = np.einsum('mr,mnrs->ns', gi, R); sc = np.einsum('ns,ns', gi, Ric); W = lambda S: np.einsum('mr,ns->mnrs', g0, S) + np.einsum('ns,mr->mnrs', g0, S) - np.einsum('ms,nr->mnrs', g0, S) - np.einsum('nr,ms->mnrs', g0, S)
    C = R - W(Ric) / 2; F = fjet(A, M)[..., 0]; e0 = np.linalg.inv(g0)[0]; E = []                                                                                                                                                                           # orthonormal frame by Gram-Schmidt
    for v in (gi[0], I4[1], I4[2], I4[3]):
        for w in E: v = v - (v @ g0 @ w) / (w @ g0 @ w) * w
        E.append(v / np.sqrt(abs(v @ g0 @ v)))
    E = np.array(E); return Qof(np.einsum('am,bn,cr,ds,mnrs->abcd', E, E, E, E, C)), fof(E @ F @ E.T), sc, gi @ k, k, F, r, Ric, g0, gi
m9 = 0; Mm, q = 1.3, .9
for a in (0., .7):
    for _ in range(5):
        x = np.r_[0, rng.normal(size=3) * 2 + [2, 0, 1]]; Q, f, sc, ku, kl, F, r, Ric, g0, gi = KNfields(x, Mm, q, a); mu = single(Q)[0]; ct = x[3] / r
        FF = F @ gi @ F.T; st = FF - g0 * np.einsum('ab,ab', F, gi @ F @ gi) / 4; m9 = max(m9, abs(sc), min(norm(Ric - 2 * st), norm(Ric + 2 * st)) / max(norm(Ric), 1e-9), norm(np.cross(f, Q @ f)) / norm(f) / norm(Q @ f))
        lam = lambda t: (lambda z: z if (z * ref.conjugate()).real > 0 else -z)(np.sqrt(complex((lambda w: w @ w)(KNfields(x + t * ku, Mm, q, a)[1])))); ref = np.sqrt(complex(f @ f)); ref = ref if ref.real > 0 else -ref; h = 2e-3 * r
        z = -2 / ((-lam(2 * h) + 8 * lam(h) - 8 * lam(-h) + lam(-2 * h)) / 12 / h / lam(0)) / 1.; z = z * np.sign(z.real); qq = lam(0) * z * z; MM = mu * z**3 + qq**2 / z.conjugate(); m9 = max(m9, abs(z.real - r), abs(abs(z.imag) - abs(a * ct)), abs(abs(qq) - q), abs(MM - Mm))
report('gc-9', m9 < 1e-7, f"charged and rotating body, exact solution: field equations, common light directions; r - i a cos(theta), q and M from the two fields, {m9:.0e}")

m10 = 0; Gdual = np.kron(np.array([[0., 1], [-1, 0]]), np.eye(3))
for _ in range(20):
    Q = fields([body(), body(m=.5)])[1]; w, V = np.linalg.eig(Q); V = V / np.sqrt((V * V).sum(0)); o = observer(Q)[0]
    B = np.array([np.r_[(c * V[:, a]).real, (c * V[:, a]).imag] for c in (1, 1j) for a in range(3)]); gm = np.diag([1., 1, 1, -1, -1, -1]); m10 = max(m10, norm(B @ gm @ B.T - gm) / norm(B)**2)
    for s in itertools.product((1, -1), repeat=3): N = np.array([B[a] + s[a] * B[a + 3] for a in range(3)]); m10 = max(m10, norm(N @ gm @ N.T) / norm(N)**2)
report('gc-10', m10 < 1e-9, f"eigenvectors of Q and i times them: an orthonormal basis of signature (3,3), eight null planes, {m10:.0e}")

e6 = np.diag([1., 1, 1, -1, -1, -1]); m11 = 0
for _ in range(10): o = observer(fields([body(), body(m=.5)])[1])[0]; tr = np.array([np.eye(6)[0], np.eye(6)[1], np.r_[0, 0, o]]); m11 = max(m11, norm(tr @ e6 @ tr.T - np.eye(3)))
report('gc-11', m11 < 1e-9, f"plane of the charge of matter and principal observer: a temporal triple, {m11:.0e}")
print('all checks pass' if not bad else f'{bad} FAIL'); sys.exit(bad > 0)
