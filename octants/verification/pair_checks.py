"""Checks of the article: general fields as pairs of octants and the field of a moving charge. Units e/4pi = 1 where a charge appears.
oc-1: f = R[eps(e1 + i e2) + lam e3] for both roots lam of lam^2 = f.f: the closed formula for the flow k, uniqueness of the signs, energy and energy flow.
oc-2: the pair of octants: relative rotation about an axis among the hidden times, tan(theta/2) = |lam|/eps, common direction b E - a B.
oc-3: rest observer: boost with speed cos(theta/2) along the bisector removes the energy flow; pair with opposite flows.
oc-4: field of a moving charge: Maxwell's equations; E.n = e/(4 pi rho^2); second flow; cos(theta/2) = |B|/|E|; sign of the charge; angle 1/(r a_T).
oc-5: flux of the clock component through a retarded sphere; tangential zeros and their total index 2.
oc-6: the octant along a ray turns by less than 180 degrees, and not at all if the charge is at rest at the retarded time.
oc-7: transport law of the clock component: the moving charge, and the twisted charge.
oc-8: lift of the rays to R^(3,3): label, V_a R = 0, determinant r^2 (1 - n.v), wave equation in six variables.
oc-9: local rotations of the times do not change theta.
oc-10: second flow of an accelerated charge is not straight; of a uniformly moving one it is.
oc-11: twisted charge: Maxwell, charge and magnetic moment, exchange of the pair after one turn around the ring.
oc-12: rays of the knot of light for size 0 meet one light-like line.
"""
import sys
import numpy as np
from scipy.optimize import brentq, root
rng = np.random.default_rng(20261224); C = np.cross; norm = np.linalg.norm; I = np.eye(3); bad = 0
def report(n, ok, txt):
    global bad; bad += not ok; print(('PASS ' if ok else 'FAIL ') + n + ': ' + txt)
unit = lambda: (lambda v: v / norm(v))(rng.normal(size=3))
def rot(ax, t): ax = ax / norm(ax); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]); return I + np.sin(t) * K + (1 - np.cos(t)) * K @ K
def split(f, lam):
    E, B = f.real, f.imag; u = (E @ E + B @ B) / 2; N = u + abs(lam)**2 / 2
    return (C(E, B) + lam.real * E + lam.imag * B) / N, np.sqrt(max(u - abs(lam)**2 / 2, 0))
def octant(f, lam): k, eps = split(f, lam); g = f - lam * k; return np.array([g.real / eps, g.imag / eps, k]).T, eps
e12 = np.array([1, 1j, 0]); e3 = I[2]; dv = lambda F, x, h: sum((F(x + h * e)[i] - F(x - h * e)[i]) / 2 / h for i, e in enumerate(I))
def curl(F, x, h): J = np.array([(F(x + h * e) - F(x - h * e)) / 2 / h for e in I]).T; return np.array([J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]])

ok1 = ok2 = ok3 = ok9 = True
for _ in range(400):
    f = rng.normal(size=3) + 1j * rng.normal(size=3); E, B = f.real, f.imag; S = C(E, B); u = (f @ f.conj()).real / 2; l0 = np.sqrt(f @ f); Rs = []
    for lam in (l0, -l0):
        R, eps = octant(f, lam); Rs.append(R)
        ok1 &= np.allclose(R.T @ R, I) and norm(R @ (eps * e12 + lam * e3) - f) < 1e-9 and np.linalg.det(R) > 0 and abs(u - eps**2 - abs(lam)**2 / 2) < 1e-9
        for _ in range(3):                                      # no other flow: random unit k with f.k = lam does not occur
            k = unit(); g = f - lam * k; ok1 &= norm(C(k, g) + 1j * g) > 1e-3 * norm(k - R[:, 2])
    lam = l0; th = 2 * np.arctan2(abs(lam), eps); ax = np.array([lam.imag, -lam.real, 0]) / abs(lam)
    ok2 &= norm(Rs[0].T @ Rs[1] - rot(ax, th)) < 1e-8 and norm(C(Rs[0] @ ax, lam.imag * E - lam.real * B)) < 1e-9 and norm(Rs[0] @ ax - Rs[1] @ ax) < 1e-9
    kp, km = Rs[0][:, 2], Rs[1][:, 2]; ok2 &= abs(np.arccos(kp @ km) - th) < 1e-7
    s = S / norm(S); b = np.cos(th / 2); ok3 &= norm((kp + km) / norm(kp + km) - s) < 1e-7 and abs(norm(S) - eps**2 / b) < 1e-9
    g_ = 1 / np.sqrt(1 - b * b); fb = g_ * (f - 1j * b * C(s, f)) + (1 - g_) * s * (s @ f); ok3 &= norm(C(fb.real, fb.imag)) < 1e-8 * g_**2
    f1 = (f + 1j * C(s, f)) / 2; f2 = f - f1; ok3 &= abs(f1 @ f1) + abs(f2 @ f2) < 1e-9 and abs(norm(f1)**2 * norm(f2)**2 / 4 - abs(lam)**4 / 16) < 1e-9
    ok3 &= C(f1.real, f1.imag) @ s > 0 > C(f2.real, f2.imag) @ s and norm(f1 + f2 - f) < 1e-12
    A = rot(unit(), rng.uniform(0, 3)); D = (Rs[0] @ A.T).T @ (Rs[1] @ A.T); ok9 &= abs(np.trace(D) - 1 - 2 * np.cos(th)) < 1e-8
report('oc-1', ok1, "f = R[eps(e1 + i e2) + lam e3] for both roots; k = (S + aE + bB)/N; energy eps^2 + |lam|^2/2 (400 fields)")
report('oc-2', ok2, "R_+^T R_- = rotation about (b, -a, 0) by theta, tan(theta/2) = |lam|/eps; common direction bE - aB")
report('oc-3', ok3, "energy flow along the bisector, eps^2/cos(theta/2); boost with speed cos(theta/2) removes it; opposite pair with 2 eps1 eps2 = |lam|^2/2")

w1, w2 = .7, .4
z = lambda s: np.array([.5 * np.cos(w1 * s), .6 * np.sin(w2 * s), .3 * s + .2 * np.sin(s)]); v = lambda s: np.array([-.5 * w1 * np.sin(w1 * s), .6 * w2 * np.cos(w2 * s), .3 + .2 * np.cos(s)])
a = lambda s: np.array([-.5 * w1**2 * np.cos(w1 * s), -.6 * w2**2 * np.sin(w2 * s), -.2 * np.sin(s)])
def E_of(n, r, V, A): k = 1 - n @ V; return (n - V) * (1 - V @ V) / (k**3 * r * r) + C(n, C(n - V, A)) / (k**3 * r)
def LW(t, x, W=(z, v, a)):
    s = brentq(lambda s: t - s - norm(x - W[0](s)), t - 300, t, xtol=1e-14, rtol=1e-15); d = x - W[0](s); r = norm(d); n = d / r
    E = E_of(n, r, W[1](s), W[2](s)); return E + 1j * C(n, E), n, r, s
ok = True; mx = 0
for _ in range(12):
    t, x = rng.uniform(-3, 3), rng.normal(size=3) * 3; f, n, r, s = LW(t, x); V = v(s); q = (1 - V @ V) / ((1 - n @ V)**2 * r * r); h = 2e-4 * r
    F = lambda y: LW(t, y)[0]; mx = max(mx, abs(dv(F, x, h)) / norm(f), norm((LW(t + h, x)[0] - LW(t - h, x)[0]) / 2 / h + 1j * curl(F, x, h)) / norm(f))
    k, eps = split(f, complex(q)); k2, _ = split(f, complex(-q)); th = np.arccos(np.clip(k @ k2, -1, 1))
    ok &= abs(n @ f - q) < 1e-9 * (1 + q) and norm(k - n) < 1e-7 and abs(np.cos(th / 2) - norm(f.imag) / norm(f.real)) < 1e-7 and abs(np.tan(th / 2) - q / eps) < 1e-6 * (1 + q / eps)
    Rm, _ = octant(-f, complex(-q)); Rp, _ = octant(f, complex(q)); ok &= norm(Rm - Rp @ np.diag([-1, -1, 1])) < 1e-7
    n, A, r = unit(), rng.normal(size=3), rng.uniform(.2, 5); E = E_of(n, r, 0 * n, A); aT = norm(A - n * (n @ A)); ok &= abs((E @ n) / norm(E - n * (n @ E)) - 1 / (r * aT)) < 1e-9 / r
report('oc-4', ok and mx < 1e-5, f"moving charge: Maxwell residual {mx:.1e}; E.n = e/(4 pi rho^2); cos(theta/2) = |B|/|E|; -e: half turn about the clock; at rest tan(theta/2) = 1/(r a_T)")

V, A, r = np.array([.3, -.4, .5]), np.array([.7, 1.1, -.4]), 2.3; xg, wg = np.polynomial.legendre.leggauss(60); ph = np.arange(120) * 2 * np.pi / 120
nn = lambda c, p: np.array([np.sqrt(1 - c * c) * np.cos(p), np.sqrt(1 - c * c) * np.sin(p), c]); flux = sum(w * (E_of(nn(c, p), r, V, A) @ nn(c, p)) * r * r for c, w in zip(xg, wg) for p in ph) * 2 * np.pi / 120
def ET(n): n = n / norm(n); E = E_of(n, r, V, A); return E - n * (n @ E)
zer = []
for _ in range(300):
    sol = root(lambda y: ET(y) + (y @ y - 1) * y, unit(), tol=1e-13)
    if sol.success and norm(sol.x) > .5 and norm(ET(sol.x)) < 1e-10:
        m = sol.x / norm(sol.x)
        if all(norm(m - q_) > 1e-5 for q_ in zer): zer.append(m)
def index(m):
    p1 = C(m, unit()); p1 /= norm(p1); p2 = C(m, p1); ang = [np.arctan2(ET(q_) @ p2, ET(q_) @ p1) for q_ in (m + 1e-4 * (np.cos(t) * p1 + np.sin(t) * p2) for t in np.linspace(0, 2 * np.pi, 200))]
    return round((np.unwrap(ang)[-1] - ang[0]) / 2 / np.pi)
ind = [index(m) for m in zer]; report('oc-5', abs(flux / 4 / np.pi - 1) < 1e-10 and sum(ind) == 2, f"flux of the clock component = e ({flux/4/np.pi:.12f}); E_T = 0 in {len(zer)} directions, indices {ind}")

ok = True; big = 0
for _ in range(200):
    n = unit(); V = unit() * rng.uniform(0, .95); A = rng.normal(size=3); T = lambda r, V: (lambda E: E - n * (n @ E))(E_of(n, r, V, A)); d = [T(r, V) for r in np.geomspace(1e-5, 1e5, 400)]
    an = np.unwrap([np.arctan2(n @ C(d[0], y), d[0] @ y) for y in d]); turn = abs(an[-1] - an[0]); big = max(big, turn); ok &= turn < np.pi and (np.all(np.diff(an) >= -1e-9) or np.all(np.diff(an) <= 1e-9))
    ok &= norm(C(d[0], -(V - n * (n @ V)))) < 1e-3 * norm(d[0]) and norm(C(T(.1, 0 * V), T(50, 0 * V))) < 1e-12
report('oc-6', ok, f"turn about the ray from -v_T to the direction of the acceleration part, largest {np.degrees(big):.2f} deg < 180; none for v = 0")

ok = True; tw = 0; mx = 0; a0 = np.array([0, 0, 1.])
for _ in range(10):
    t, x = rng.uniform(-3, 3), rng.normal(size=3) * 3; h = 1e-4 * LW(t, x)[2]; q = lambda t, y: (lambda F: (F[1] @ F[0]).real)(LW(t, y))
    mx = max(mx, abs((q(t + h, x) - q(t - h, x)) / 2 / h + dv(lambda y: q(t, y) * LW(t, y)[1], x, h)) / q(t, x))
def ring(x, prev=None): c = x - 1j * a0; rc = np.sqrt(c @ c + 0j); rc = rc if (rc.real > 0 if prev is None else abs(rc - prev) < abs(rc + prev)) else -rc; return c / rc**3, 1 / rc**2, rc
for _ in range(10):
    x = rng.normal(size=3) * 2; x += np.sign(x[2]) * .2 * e3; K = lambda y: (lambda F: split(F[0], F[1])[0])(ring(y)); h = 1e-5; k = K(x); cu = curl(K, x, h); l = ring(x)[1]; J = np.array([(K(x + h * e) - K(x - h * e)) / 2 / h for e in I]).T
    ok &= norm(J @ k) < 1e-5 and abs(dv(lambda y: ring(y)[1] * K(y), x, h) + 1j * l * (k @ cu)) < 1e-5 * (1 + abs(l)**2) ; tw = max(tw, abs(k @ cu))
report('oc-7', ok and mx < 1e-5 and tw > .1, f"d_t lam + div(lam k) = -i lam k.curl k: moving charge {mx:.1e}, twisted charge with twist up to {tw:.2f}")

def lift(n): R = np.array([C(n, a0), C(n, C(n, a0)), n]).T; R[:, :2] /= norm(C(n, a0)); R = R @ np.diag([1, 1, 1]); return -(R if np.linalg.det(R) > 0 else R @ np.diag([-1, 1, 1]))
def solve(t3, x, g):  # event s and direction n with t + R'^T (x - z(s)) = s e3
    G = lambda p: (lambda n: t3 + lift(n).T @ (x - z(p[0])) - p[0] * e3)(par(p)); return root(G, g, tol=1e-13).x
par = lambda p: np.array([np.sin(p[1]) * np.cos(p[2]), np.sin(p[1]) * np.sin(p[2]), np.cos(p[1])])
ok = True; m1 = m2 = 0
Fn = lambda p: np.exp(-p[0]**2 / 9) * (2 + par(p)[0])
for _ in range(6):
    s0, n = rng.uniform(-1, 1), par([0, rng.uniform(.6, 2.4), rng.uniform(-2.5, 2.5)]); r = rng.uniform(1, 3); g0 = np.array([s0, np.arccos(n[2]), np.arctan2(n[1], n[0])]); X0 = np.r_[0, 0, s0 + r, z(s0) + r * n]
    P = lambda X, g=g0: solve(X[:3], X[3:], g); ok &= norm(P(X0) - g0) < 1e-9
    def dens(X):
        p = P(X); G = lambda p: X[:3] + lift(par(p)).T @ (X[3:] - z(p[0])) - p[0] * e3; h = 1e-5; J = np.array([(G(p + h * e) - G(p - h * e)) / 2 / h for e in I]).T; return Fn(p) * np.sin(p[1]) / abs(np.linalg.det(J))
    m1 = max(m1, abs(dens(X0) / (Fn(g0) / (r * r * (1 - n @ v(s0)))) - 1)); h = 1e-4; R0 = lift(n)
    for b_ in range(3): d = np.r_[I[b_], -R0[:, b_]]; m1 = max(m1, norm(lift(par(P(X0 + h * d))) - lift(par(P(X0 - h * d)))) / 2 / h)
    h = 3e-2; d2 = lambda i: (lambda e: (-dens(X0 + 2 * h * e) + 16 * dens(X0 + h * e) - 30 * dens(X0) + 16 * dens(X0 - h * e) - dens(X0 - 2 * h * e)) / 12 / h / h)(np.eye(6)[i])
    D = [d2(i) for i in range(6)]; m2 = max(m2, abs(sum(D[:3]) - sum(D[3:])) / sum(map(abs, D)))
report('oc-8', ok and m1 < 1e-6 and m2 < 1e-3, f"rays of the charge as an integrable octant field in six dimensions: V_a R = 0 and density {m1:.1e}, wave equation {m2:.1e} relative")
report('oc-9', ok9, "R_+ and R_- turned by the same local rotation of the times: the angle theta is unchanged")

def second(W, t, x): F = lambda t, x: (lambda q: split(q[0], -np.sqrt(q[0] @ q[0]))[0])(LW(t, x, W)); k = F(t, x); h = 1e-4; return norm((F(t + h, x + h * k) - F(t - h, x - h * k)) / 2 / h)
u0 = np.array([.3, .1, -.5]); uni = (lambda s: u0 * s, lambda s: u0, lambda s: 0 * u0); pts = [(rng.uniform(-2, 2), rng.normal(size=3) * 3) for _ in range(8)]
s1, s2 = max(second(uni, *p) for p in pts), min(second((z, v, a), *p) for p in pts); report('oc-10', s1 < 1e-6 and s2 > 1e-3, f"change of the second flow along itself: uniform motion {s1:.1e}, accelerated {s2:.1e} at least")

x = np.array([.4, -1.3, .8]); F = lambda y: ring(y)[0]; ok = abs(dv(F, x, 1e-4)) + norm(curl(F, x, 1e-4)) < 1e-6; y = unit() * 1e3; ok &= abs((F(y) @ y / norm(y)) * 1e6 - (1 + 2j * a0 @ y / norm(y) * 1e-3)) < 1e-5
prev = None; path = [np.array([1 + .5 * np.cos(t), 0, .5 * np.sin(t)]) for t in np.linspace(0, 2 * np.pi, 400)]; ks = []; fs = []; ls = []
for p in path: fr, l, prev = ring(p, prev); fs.append(fr); ls.append(l); ks.append(split(fr, l)[0])
step = max(norm(ks[i + 1] - ks[i]) for i in range(399)); ok &= norm(fs[-1] + fs[0]) < 1e-9 and abs(ls[-1] - ls[0]) < 1e-9 and step < .2 and norm(ks[-1] - split(fs[0], -ls[0])[0]) < 1e-9
report('oc-11', ok, "twisted charge: static Maxwell, charge e and moment e a; after one turn around the ring f -> -f and the two flows are exchanged")

ok = True
for _ in range(100):
    y = rng.normal(size=3); d = y / norm(y); m = 2 * d * d[2] - e3; t = -norm(y) / (2 * d[2]); ok &= norm(y + t * m + t * e3) < 1e-9 * (1 + abs(t))
    l = 1e-7; Y = l * l + y @ y; G3 = ((l * l - y @ y) * e3 + 2 * y * y[2] - 2 * l * C(y, e3)) / Y; ok &= norm(G3 - m) < 1e-5 / norm(y)
report('oc-12', ok, "rays of the knot at size 0: all meet the light-like line x = -t e3")
print('all checks pass' if not bad else f'{bad} FAIL'); sys.exit(bad > 0)
