"""Checks of the article: the common clock of bound bodies. Units G = c = 1, charges q = e/sqrt(4 pi) with the force q1 q2/d^2, metric diag(1,-1,-1,-1). Slow motion: masses e^2 m, velocities e v, distances of order one.
bc-1: the total momentum with the energy of attraction is conserved to the next order, sum m u is not.   bc-2: the wobble of sum m u for a bound pair.
bc-3: the metric of attracting bodies used here solves Einstein's vacuum equations to the order stated.   bc-4: to first order in the velocities the field is that of free bodies.
bc-5: ranks: places, masses and velocities from the tide and its first derivatives, with attraction.   bc-6: reading a bound pair: with the rule for free bodies, with attraction.
bc-7: far away: the rule for one body gives the clock of the pair; errors with the distance; mean over an orbit.   bc-8: the light of bound charges gives the masses.   bc-9: three bodies with gravity and electric force: one solution.
"""
import sys, itertools, math
import numpy as np
from scipy.optimize import least_squares
from scipy.integrate import solve_ivp
from jets import table, mul
rng = np.random.default_rng(5); eta = np.diag([1., -1, -1, -1]); norm = np.linalg.norm; bad = 0
def report(n, ok, txt):
    global bad; bad += not ok; print(('PASS ' if ok else 'FAIL ') + n + ': ' + txt)
eps3 = np.zeros((3, 3, 3))
for p in itertools.permutations(range(3)): eps3[p] = np.linalg.det(np.eye(3)[list(p)])
# --- two bodies, first post-Newtonian order (harmonic coordinates) ---------------------------------------------------------------------------------
def acc(m, x, v):
    A = []
    for a, b in ((0, 1), (1, 0)):
        d = x[a] - x[b]; r = np.sqrt(d @ d); n = d / r; va, vb = v[a], v[b]; f = m[b] / r**2
        A.append(-f * n * (1 + va @ va + 2 * vb @ vb - 4 * va @ vb - 1.5 * (n @ vb)**2 - 5 * m[a] / r - 4 * m[b] / r) + f * (4 * n @ va - 3 * n @ vb) * (va - vb))
    return np.array(A)
def Pfree(m, x, v): return sum(m[a] * v[a] * (1 + v[a] @ v[a] / 2) for a in range(len(m)))
def Ptot(m, x, v):
    P = Pfree(m, x, v)
    for a in range(len(m)):
        for b in range(len(m)):
            if a != b: d = x[a] - x[b]; r = np.sqrt(d @ d); P = P - m[a] * m[b] / 2 / r * (v[a] + d * (d @ v[a]) / r**2)
    return P
def Mtot(m, x, v): return sum(m[a] * (1 + v[a] @ v[a] / 2) for a in range(len(m))) - sum(m[a] * m[b] / norm(x[a] - x[b]) for a in range(len(m)) for b in range(a))
m0 = np.array([1., .4]); x0 = np.array([[.3, .1, -.2], [-.8, .5, .4]]); v0 = np.array([[.2, -.5, .1], [-.3, .6, .5]]); rate = {}
for e in (.1, .05):
    m, v = e * e * m0, e * v0; A = acc(m, x0, v); h = 1e-30j
    for nm, f in (('tot', Ptot), ('free', Pfree)): rate[nm, e] = norm(f(m, x0 + h * v, v + h * A).imag / 1e-30)
p = {k: math.log2(rate[k, .1] / rate[k, .05]) for k in ('tot', 'free')}
report('bc-1', abs(p['tot'] - 8) < .3 and abs(p['free'] - 6) < .1, f"rate of change goes with the power {p['tot']:.2f} of the speed for the total momentum and {p['free']:.2f} for sum m u")
w = 0
for _ in range(20):
    e = 1e-3; m = e * e * rng.uniform(.3, 2, 2); x = rng.normal(size=(2, 3)); vr = e * rng.normal(size=3); M = m.sum(); v = np.array([m[1] / M * vr, -m[0] / M * vr])
    for _ in range(5): v = v - Ptot(m, x, v) / M                          # go to the frame of zero total momentum
    d = x[0] - x[1]; r = norm(d); n = d / r; vr = v[0] - v[1]; f = m[0] * m[1] / M**2 * (m[1] - m[0]) / M / 2 * M / r * (vr + n * (n @ vr)); w = max(w, norm(Pfree(m, x, v) / M - f) / norm(f))
G, c, Ms, Mj, vj = 6.6743e-11, 299792458., 1.98841e30, 1.89813e27, 13070.; sj = .5 * Ms * Mj / (Ms + Mj)**2 * (Ms - Mj) / (Ms + Mj) * vj**3 / c**2
report('bc-2', w < 1e-3, f"velocity of sum m u in the frame of zero total momentum: formula, relative error {w:.0e}; Sun and Jupiter {sj:.1e} m/s")
# --- jets of tensors -------------------------------------------------------------------------------------------------------------------------------
def jm(spec, a, b, M): _, _, I, J, c, _ = table(M); l, r = spec.split('->'); s, t = l.split(','); return np.add.reduceat(np.einsum(f'{s}z,{t}z->{r}z', a[..., I], b[..., J]), c, axis=-1)
def D(M): return table(M)[5]
def cut(a, m, M): return a[..., :sum(sum(q) <= m for q in table(M)[0])]
def dif(a, M): return np.array([a @ D(M)[i].T for i in range(4)])
def isq(a, M):
    b = np.zeros_like(a); b[0] = a[0]**-.5
    for _ in range(4): t = -jm(',->', a, jm(',->', b, b, M), M); t[0] += 3; b = jm(',->', b, t, M) / 2
    return b
def coords(M): mon, ix = table(M)[:2]; X = np.zeros((4, len(mon))) + 0j; [X.__setitem__((i, ix[tuple(int(j == i) for j in range(4))]), 1) for i in range(4)]; one = np.zeros(len(mon)) + 0j; one[0] = 1; return X, one
def tint(a, M):                                                          # integral over t of a jet
    mon, ix = table(M)[:2]; b = np.zeros_like(a)
    for i, q in enumerate(mon):
        if sum(q) < M: b[..., ix[(q[0] + 1,) + q[1:]]] = a[..., i] / (q[0] + 1)
    return b
def metric(m, x, v, M, attract=True):                                    # jets of order M of g at the origin, time 0
    K = M + 2; X, one = coords(K); N = len(m); traj = [np.outer(x[a], one) + np.outer(v[a], X[0]) for a in range(N)]
    if attract:
        base = traj
        for _ in range(3):
            A = []
            for a in range(N):
                s = 0
                for b in range(N):
                    if b != a: d = traj[b] - traj[a]; q = isq(jm('i,i->', d, d, K), K); s = s + m[b] * jm('i,->i', d, jm(',->', q, jm(',->', q, q, K), K), K)
                A.append(s)
            traj = [base[a] + (tint(tint(A[a], K), K) if N > 1 else 0) for a in range(N)]
    vel = [t @ D(K)[0].T for t in traj]; ir = []; rr = []
    for a in range(N): d = X[1:] - traj[a]; r2 = jm('i,i->', d, d, K); q = isq(r2, K); ir.append(q); rr.append(jm(',->', r2, q, K))
    U = sum(m[a] * ir[a] for a in range(N)); chi = sum(m[a] * rr[a] for a in range(N)); g00 = one - 2 * U - (chi @ D(K)[0].T) @ D(K)[0].T - 3 * sum(m[a] * jm(',->', jm('i,i->', vel[a], vel[a], K), ir[a], K) for a in range(N)) + 2 * jm(',->', U, U, K)
    if attract:
        for a in range(N):
            for b in range(N):
                if b != a: d = traj[a] - traj[b]; g00 = g00 + 2 * m[a] * m[b] * jm(',->', ir[a], isq(jm('i,i->', d, d, K), K), K)
    g = np.zeros((4, 4, len(one))) + 0j; g[0, 0] = g00; W = 4 * sum(m[a] * jm('i,->i', vel[a], ir[a], K) for a in range(N)); g[0, 1:] = g[1:, 0] = W
    for i in range(3): g[i + 1, i + 1] = -one - 2 * U
    return cut(g, M, K)
def curv(g, M):                                                          # Riemann tensor (order M-2 jets), Christoffel symbols and metric at the point
    mon = table(M)[0]; k = M - 2; g0 = g[..., 0]; dg = dif(g, M); dd = dif(dg, M); lin = .5 * (np.einsum('nrmsx->mnrsx', dd) + np.einsum('msnrx->mnrsx', dd) - np.einsum('mrnsx->mnrsx', dd) - np.einsum('nsmrx->mnrsx', dd))
    Gl = .5 * (np.einsum('bacx->abcx', dg) + np.einsum('cabx->abcx', dg) - dg); gi = np.zeros_like(g); gi[..., 0] = np.linalg.inv(g0)
    for _ in range(3): t = -jm('ab,bc->ac', g, gi, M); t[..., 0] += 2 * np.eye(4); gi = jm('ab,bc->ac', gi, t, M)
    Gu = jm('ka,abc->kbc', gi, Gl, M); R = lin + jm('knr,kms->mnrs', Gu, Gl, M) - jm('kns,kmr->mnrs', Gu, Gl, M); return cut(R, k, M), Gu[..., 0], g0, gi[..., 0]
def frame(g0):                                                           # orthonormal frame of the coordinate observer, analytic in the data
    E = []
    for i in range(4):
        v = np.eye(4)[i] + 0j
        for s, w in E: v = v - s * (v @ g0 @ w) * w
        q = v @ g0 @ v; s = 1 if i == 0 else -1; E.append((s, v / np.sqrt(s * q)))
    return np.array([w for _, w in E])
def EH(R): return -R[0, 1:, 0, 1:], np.einsum('ikl,jkl->ij', eps3, R[0, 1:, 1:, 1:]) / 2
def data(g, e, parts=False):                                             # tide and covariant first derivatives in the frame, scaled with powers of the speed
    R, Gu, g0, gi = curv(g, 3); F = frame(g0); R0 = R[..., 0]; dR = np.array([R @ D(1)[i].T for i in range(4)])[..., 0]
    for s in ('lea,lbcd->eabcd', 'leb,alcd->eabcd', 'lec,abld->eabcd', 'led,abcl->eabcd'): dR = dR - np.einsum(s, Gu, R0)
    Rf = np.einsum('ai,bj,ck,dl,ijkl->abcd', F, F, F, F, R0, optimize=True); dF = np.einsum('ez,ai,bj,ck,dl,zijkl->eabcd', F, F, F, F, F, dR, optimize=True); E, H = EH(Rf); L = [EH(dF[i]) for i in range(4)]
    return np.concatenate([E.ravel() / e**2, H.ravel() / e**3] + [q.ravel() / e**(2 + j + (i == 0)) for i in range(4) for j, q in enumerate(L[i])])
def model(z, e, attract=True, dtH=True):                                 # dtH: with the time derivative of the magnetic part (entries 27 to 35)
    z = np.asarray(z).reshape(-1, 7); y = data(metric(e * e * z[:, 0], z[:, 1:4], e * z[:, 4:], 3, attract), e); return y if dtH else np.delete(y, np.arange(27, 36))
def cloud(N):
    Z = []
    while len(Z) < N:
        x = rng.normal(size=3); x *= rng.uniform(1, 2) / norm(x)
        if all(norm(x - z[1:4]) > .9 for z in Z): Z.append(np.r_[rng.uniform(.5, 1.5), x, rng.normal(size=3) * .5])
    return np.array(Z)
Z = cloud(2); ric = {}
for e in (.1, .05):
    for at in (True, False): R, _, g0, gi = curv(metric(e * e * Z[:, 0], Z[:, 1:4], e * Z[:, 4:], 2, at), 2); r = np.einsum('mr,mnrs->ns', gi, R[..., 0]); ric[e, at] = (abs(r[0, 0]), norm(r[0, 1:]), norm(r[1:, 1:]))
pw = [math.log2(ric[.1, True][i] / ric[.05, True][i]) for i in range(3)]; mono = []
for e in (.02, .01):                                                     # circular pair, mean over an orbit far away: g00 = 1 - 2 M/r + 2 M^2/r^2 with M = sum m + kinetic + potential energy
    m = e * e * np.array([1., .5]); M = m.sum(); vr = math.sqrt(M); far = 3000.; S = []
    for ph in np.linspace(0, 2 * math.pi, 12, endpoint=False): n, t = np.array([math.cos(ph), math.sin(ph), 0]), np.array([-math.sin(ph), math.cos(ph), 0]); w = np.array([m[1] / M, -m[0] / M]); S.append(metric(m, np.outer(w, n) + far * np.array([.6, 0, .8]), vr * np.outer(w, t), 2)[0, 0, 0].real)
    g = np.mean(S); T_, W_ = .5 * m[0] * m[1] / M * vr**2, -m[0] * m[1]; Mr = (1 - math.sqrt(2 * g - 1)) / 2 * far; mono.append((Mr - M) / (T_ + W_))
report('bc-3', pw[0] > 5.7 and pw[1] > 4.7 and pw[2] > 3.7 and all(abs(q - 1) < 2e-2 for q in mono), "Ricci tensor 00, 0i, ij goes with the powers " + ', '.join(f'{q:.2f}' for q in pw) + " of the speed (field: 2, 3, 2); far away the mean mass is sum m + kinetic + potential energy: ratio " + ', '.join(f'{q:.4f}' for q in mono))
def split(z): z = np.asarray(z).reshape(-1, 7); return z[:, 0], z[:, 1:4], z[:, 4:]
F = {(e, a): model(Z, e, a) for e in (.1, .05, 1e-4) for a in (True, False)}; keep = np.r_[0:27, 36:90]; nn = lambda q: norm(q) / norm(F[1e-4, True][keep]); dv = [nn((F[e, True] - F[1e-4, False])[keep]) for e in (.1, .05)]; dd = nn((F[1e-4, True] - F[1e-4, False])[keep]); dh = norm((F[1e-4, True] - F[1e-4, False])[27:36]) / norm(F[1e-4, True][27:36])
report('bc-4', 3.3 < dv[0] / dv[1] < 4.7 and dd < 1e-6 and dh > .1, f"tide, magnetic part, their space derivatives and the rate of the tide: leading order that of free bodies ({dd:.0e}), corrections {dv[0]:.1e}, {dv[1]:.1e} at the speeds 0.1, 0.05; the rate of the magnetic part feels the attraction at once ({dh:.2f})")
def jac(z, e, at=True, dtH=True): z = np.asarray(z, float).ravel(); return np.array([model(z + 1e-30j * q, e, at, dtH).imag / 1e-30 for q in np.eye(len(z))]).T
sv = {}
for N in (1, 2, 3, 4, 5):
    z = cloud(N)
    for e, f in ((.1, True), (1e-4, True), (1e-4, False)): J = jac(z, e, True, f); J = J / norm(J, axis=0); sv[N, e, f] = np.linalg.svd(J, compute_uv=False)
rk = {k: [int((sv[(N,) + k] > 1e-7).sum()) for N in (1, 2, 3, 4, 5)] for k in ((.1, True), (1e-4, True), (1e-4, False))}
low = [np.linalg.svd(J / norm(J, axis=0), compute_uv=False)[-1] / e**2 for e, J in ((e, jac(z, e)) for e in (.05, .025, .0125))]           # five bodies: the 35th direction comes from the truncated metric
report('bc-5', all(q[:4] == [7, 14, 21, 28] for q in rk.values()) and max(low) < 1.1 * min(low), f"ranks for 1..5 bodies: with attraction at speed 0.1 {rk[.1, True]}; leading order {rk[1e-4, True]}, without the rate of the magnetic part {rk[1e-4, False]}; smallest singular values for 4 bodies " + ', '.join(f'{sv[(4,) + k][-1]:.1e}' for k in rk) + '; for 5 bodies, over the square of the speeds 0.05, 0.025, 0.0125: ' + ', '.join(f'{q:.2f}' for q in low))
def fit(y, z0, e, at, dtH=True): return least_squares(lambda z: (model(z, e, at, dtH) - y).real, np.ravel(z0), jac=lambda z: jac(z, e, at, dtH), x_scale='jac', xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=60)
def split(z): z = np.asarray(z).reshape(-1, 7); return z[:, 0], z[:, 1:4], z[:, 4:]
def vel(P, z, e): m, x, v = split(z); return P(e * e * m, x, e * v) / Mtot(e * e * m, x, e * v)
def velf(z, e): m, x, v = split(z); return Pfree(e * e * m, x, e * v) / sum(e * e * m * (1 + e * e * (v * v).sum(1) / 2))
Zb = np.array([[1., 1.3, .2, .1, .1, .55, .2], [.6, -.2, 1.1, .4, -.2, -.6, -.1]]); er = []
for e in (.1, .05): y = model(Zb, e, True, False).real; V = vel(Ptot, Zb, e); zf = fit(y, Zb, e, False, False).x; er.append(norm(velf(zf, e) - V) / e)
hit = 0; worst = 0
for _ in range(4):
    y = model(Zb, .1).real; s = fit(y, Zb.ravel() * (1 + .1 * rng.normal(size=14)), .1, True)
    if norm(s.fun) < 1e-10 * norm(y): hit += 1; worst = max(worst, norm(vel(Ptot, s.x, .1) - vel(Ptot, Zb, .1)))
Eb = .5 * sum(q[0] * q[4:] @ q[4:] for q in Zb) - Zb[0, 0] * Zb[1, 0] / norm(Zb[0, 1:4] - Zb[1, 1:4])
report('bc-6', 3 < er[0] / er[1] < 5 and hit >= 3 and worst < 1e-9, f"bound pair: velocity of the clock with the formulas for free bodies wrong by {er[0]:.1e}, {er[1]:.1e} of the speed (0.1, 0.05); with attraction found in {hit} of 4 runs, error {worst:.0e}")
# --- far away: mass, angular momentum and quadrupole of a circular pair of equal masses, linear field with retardation -------------------------------
def farfield(r, dirn, v, t0=0., a=1., avg=False):                        # returns Q and its four derivatives
    M = 5; X, one = coords(M); X = X.copy(); X[0, 0] = t0; X[1:, 0] = r * dirn; Mm = v * v * a; w = v / a; mu = Mm / 4; r2 = jm('i,i->', X[1:], X[1:], M); ir = isq(r2, M); rj = jm(',->', r2, ir, M); ph = 2j * w * (X[0] - rj); c0 = ph[0]; ph = ph.copy(); ph[0] = 0; s = one.copy(); q = one.copy()
    for k in range(1, M + 1): q = jm(',->', q, ph, M) / k; s = s + q
    z = s * np.exp(c0) * (0 if avg else 1); I = np.zeros((3, 3, len(one))); I[0, 0] = (one + z).real; I[1, 1] = (one - z).real; I[0, 1] = I[1, 0] = z.imag; I = I * mu * a * a / 2; dt = D(M)[0]; I1 = I @ dt.T; pol = jm('ij,->ij', I + 0j, ir, M)
    # time derivatives of I at fixed place = derivatives with respect to the retarded time
    I1r = jm('ij,->ij', I1 + 0j, ir, M); I2r = jm('ij,->ij', (I1 @ dt.T) + 0j, ir, M); J = np.array([0, 0, mu * a * a * w]); ir3 = jm(',->', ir, jm(',->', ir, ir, M), M); hb = np.zeros((4, 4, len(one))) + 0j
    hb[0, 0] = -(4 * Mm * ir + 2 * sum(pol[i, j] @ D(M)[i + 1].T @ D(M)[j + 1].T for i in range(3) for j in range(3))); W = -2 * sum(I1r[:, j] @ D(M)[j + 1].T for j in range(3)) + 2 * np.einsum('ijk,j,kx->ix', eps3, J, np.array([jm(',->', X[k + 1], ir3, M) for k in range(3)])); hb[0, 1:] = hb[1:, 0] = W; hb[1:, 1:] = -2 * I2r
    h = hb - .5 * np.einsum('ij,x->ijx', eta, np.einsum('ij,ijx->x', eta, hb)); d2 = dif(dif(h, M), M); R = .5 * (np.einsum('nrmsx->mnrsx', d2) + np.einsum('msnrx->mnrsx', d2) - np.einsum('mrnsx->mnrsx', d2) - np.einsum('nsmrx->mnrsx', d2)); q = lambda T: (lambda e, h_: e + 1j * h_)(*EH(T.real))
    vac = norm(np.einsum('m,mnms->ns', np.diag(eta), R[..., 0].real)) / norm(R[..., 0].real); return q(R[..., 0]), np.array([q((R @ D(M)[i].T)[..., 0]) for i in range(4)]), vac
def light(n, sg): E, B = n.real, n.imag; return np.r_[1, (np.cross(E, B) + sg * E) / ((E @ E + B @ B) / 2 + .5)]
def onebody(Q, dQ, dirn):                                                # rule for one body: velocity and mass
    l, V = np.linalg.eig(Q); i = np.argmax(abs(l)); n = V[:, i] / np.sqrt(V[:, i] @ V[:, i]); n = n * np.sign(n.real @ dirn); g = np.array([(n @ q @ n) / l[i] for q in dQ]).real; R = [-3 * k / (k @ g) for k in (light(n, 1), light(n, -1))]; d = R[0] - R[1]; rho = np.sqrt(d @ eta @ d) / 2; return d[1:] / d[0], (-l[i] / 2 * rho**3).real
dirn = np.array([.6, .0, .8]); v = .01; Mm = v * v; tab = []; vc = 0; ts = np.linspace(0, math.pi / v, 8, endpoint=False)
for r in (10., 30., 100., 300., 1000.):
    E = []
    for t in ts: Q, dQ, vac = farfield(r, dirn, v, t); vc = max(vc, vac); u, mm = onebody(Q, dQ, dirn); E.append((norm(u) / v, abs(mm / Mm - 1)))
    Q, dQ, vac = farfield(r, dirn, v, avg=True); u, mm = onebody(Q, dQ, dirn); tab.append((r, *np.max(E, 0), norm(u) / v, abs(mm / Mm - 1)))
c1 = [t[1] / (1 / t[0] + v * v * t[0]) for t in tab]
report('bc-7', vc < 1e-6 and max(c1) < 5 * min(c1) and tab[2][1] < .1 and tab[-1][3] < 2e-3, "bound pair at speed 0.01, separation 1; distance: error of the clock in units of the speed, error of the mass | mean over an orbit: " + '; '.join(f'{t[0]:.0f}: {t[1]:.1e}, {t[2]:.1e} | {t[3]:.1e}, {t[4]:.1e}' for t in tab))
# --- the light of bound charges ---------------------------------------------------------------------------------------------------------------------
def weigh(e, m, q, kin='both'):                                          # orbit under gravity and electric force, seen from X; masses from place, velocity, acceleration at the retarded times
    m = e * e * np.array(m); q = e * e * np.array(q); X = np.array([1.5, -2., 1.]); A = lambda x: (lambda d: (m[0] * m[1] - q[0] * q[1]) * d / norm(d)**3)(x[3:] - x[:3]); f = lambda t, y: np.r_[y[6:], A(y[:6]) / m[0], -A(y[:6]) / m[1]]; k = math.sqrt((m[0] * m[1] - q[0] * q[1]) * (1 / m[0] + 1 / m[1])); vr = np.array([0, .9 * k, .3 * k]); y0 = np.r_[m[1] / m.sum(), 0, 0, -m[0] / m.sum(), 0, 0, m[1] / m.sum() * vr, -m[0] / m.sum() * vr]
    s = solve_ivp(f, (0, -8), y0, rtol=1e-12, atol=1e-14, dense_output=True).sol; O = []
    for a in (0, 1):
        t = 0.
        for _ in range(60): t = -norm(X - s(t)[3 * a:3 * a + 3])
        y = s(t); O.append((t, y[3 * a:3 * a + 3], y[6 + 3 * a:9 + 3 * a], f(0, y)[6 + 3 * a:9 + 3 * a]))
    (t1, x1, v1, a1), (t2, x2, v2, a2) = O; dt = t1 - t2; d1 = norm(x1 - (x2 + v2 * dt + a2 * dt**2 / 2)); d2 = norm(x2 - (x1 - v1 * dt + a1 * dt**2 / 2)); A1, A2 = norm(a1), norm(a2) * d2**2 / d1**2; w = np.sqrt(d1**4 + 4 * q[0] * q[1] / (A1 * A2) + 0j); S = [(d1**2 + sg * w) / 2 for sg in (1, -1)]; return [max(abs(c * A2 / m[0] - 1), abs(c * A1 / m[1] - 1)) for c in S], [c.real > 0 for c in S], (norm(a1) * d1**2 / m[1] - 1)
L = [weigh(e, (1., .5), (.3, -.2)) for e in (.1, .05)]; g = [abs(weigh(e, (1., .5), (0, 0))[2]) for e in (.1, .05)]; same = weigh(.05, (1., .5), (.3, .2)); at = weigh(.02, (1e-3, 1.), (.1, -.1))
report('bc-8', min(L[1][0]) < 5e-3 and min(L[1][0]) < .3 * min(L[0][0]) and g[1] < .3 * g[0] and L[1][1] == [True, True] and same[1] == [True, False] and same[0][0] < 5e-3 and at[0][1] < 5e-2, f"masses from place, velocity and acceleration of two bound charges: gravity only {g[0]:.1e}, {g[1]:.1e} at the speeds 0.1, 0.05; both forces {min(L[0][0]):.1e}, {min(L[1][0]):.1e}, with a second solution for opposite charges and one solution for equal signs; electric force ten times gravity {at[0][1]:.1e}")
def three(m, q, x, starts=12):                                           # accelerations -> the numbers f[a,b] = (m_a m_b - q_a q_b)/m_a -> all positive masses with these f
    d = lambda a, b: (x[b] - x[a]) / norm(x[b] - x[a])**3; pr = [(a, b) for a in range(3) for b in range(3) if a != b]; f = {}
    for a in range(3): b, c = [i for i in range(3) if i != a]; acc = sum((m[a] * m[k] - q[a] * q[k]) * d(a, k) for k in (b, c)) / m[a]; f[a, b], f[a, c] = np.linalg.lstsq(np.c_[d(a, b), d(a, c)], acc, rcond=None)[0]
    S = [least_squares(lambda p: [p[b] - q[a] * q[b] / p[a] - f[a, b] for a, b in pr], rng.uniform(.05, 4, 3), bounds=(1e-6, 50), xtol=1e-14, ftol=1e-14, gtol=1e-14) for _ in range(starts)]; return [max(abs(s.x - m)) for s in S if max(abs(s.fun)) < 1e-9]
cases = [three(rng.uniform(.3, 2, 3), rng.uniform(.2, 2, 3) * rng.choice([-1, 1], 3), rng.normal(size=(3, 3))) for _ in range(60)]; mz = np.array([1., .5, .8]); qz = np.array([.5, 1., .3]); cases.append(three(mz, qz, rng.normal(size=(3, 3))))   # last case: no force between the first two
report('bc-9', all(c and max(c) < 1e-5 for c in cases), f"three bodies with gravity and electric force, random charges of both signs: {sum(map(len, cases))} searches in {len(cases)} cases, always the true masses, error {max(map(max, cases)):.0e}")
print('all checks pass' if not bad else f'{bad} FAIL'); sys.exit(bad > 0)
