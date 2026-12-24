"""Checks of the article: charges and masses in uniform motion, seen from one point. Metric diag(1,-1,-1,-1), e/4pi = 1.
tc-13: the closed form e N(xi) q(t)^(-3/2) of the field along complex light directions gives the same linear relations as the exact Taylor series.
tc-14: at special positions four worldlines are separated by third derivatives always, by second derivatives except when all lie in one plane with the point and meet in one event or are parallel.
tc-15: the coefficients in the plane; a sum of K terms vanishes to order 2K-2 at most (linear numerators: K pairs, 2K-1), exact.   tc-16: near an exception there are no others; motion along the line with arbitrary acceleration.
tc-17: along the worldline tv of an observer the magnetic field of a moving charge has a constant numerator over q^(3/2) (boosted Coulomb field), the magnetic tide of a moving mass (boosted static Weyl tensor) a linear one over q^(5/2).
tc-20: two worldlines of one charge with the same magnetic field at all times for one observer, but not for another; charges on a ray: the numbers up to order 2N-2 have rank 2N-1, exact."""
import os; os.environ['OPENBLAS_NUM_THREADS'] = '1'
import sys, random, itertools
import numpy as np, sympy as sp
from jets import jetF, jac
rng = np.random.default_rng(77); G = np.diag([1., -1, -1, -1]); bad = 0
def report(n, ok, txt):
    global bad; bad += not ok; print('PASS' if ok else 'FAIL', f'{n}: {txt}', flush=True)
unit = lambda J: J / np.linalg.norm(J, axis=1)[:, None]
pauli = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
def plane(k):                                  # two null vectors n = xi eta, n' = xi eta' that span a totally null plane
    c = lambda: (lambda x: x / np.linalg.norm(x, axis=1)[:, None])(rng.normal(size=(k, 2)) + 1j * rng.normal(size=(k, 2))); xi, et = c(), c(); ep = np.c_[-et[:, 1].conj(), et[:, 0].conj()]
    return [np.array([[np.trace(np.outer(x, y) @ s) / 2 for s in pauli] for x, y in zip(xi, e)]) for e in (et, ep)]
n1, n2 = plane(40)
def closed(d, w, m, spin=1):                   # d: from the retarded place to the point; w = gamma v. spin 1: field of a charge, 2: tide of a mass
    u = np.c_[np.sqrt(1 + (w**2).sum(1)), w]; R = np.c_[np.linalg.norm(d, axis=1), d]; dot = lambda a, b: a @ G @ b.T; rho = np.einsum('ki,ij,kj->k', R, G, u)[:, None]; p = spin + .5
    N = (dot(R, n1) * dot(u, n2) - dot(R, n2) * dot(u, n1))**spin / rho**(2 * p); b = (rho * dot(u, n1) - dot(R, n1)) / rho**2; c = (dot(u, n1) / rho)**2; C = [np.ones_like(b), -2 * p * b]
    for l in range(2, m + 1): C.append((-2 * (l + p - 1) * b * C[l - 1] - (l + 2 * p - 2) * c * C[l - 2]) / l)
    o = np.concatenate([N * x for x in C[:m + 1]], axis=1); return np.c_[o.real, o.imag]
def exact(d, w, m): P = np.zeros((len(d), 4 + 3 * (m + 2))); P[:, 0] = 1; P[:, 1:4] = d; P[:, 4:7] = w / np.sqrt(1 + (w**2).sum(1))[:, None]; return jetF(P, m, m + 2)

err = 0; rk = []
for m in range(4):
    d, w = rng.normal(size=(260, 3)), rng.normal(size=(260, 3)) * .5; a, b = exact(d, w, m), closed(d, w, m); X, Y = np.linalg.lstsq(a, b, rcond=1e-11)[0], np.linalg.lstsq(b, a, rcond=1e-11)[0]; rk.append(int(np.linalg.matrix_rank(a, tol=1e-7)))
    d, w = rng.normal(size=(50, 3)), rng.normal(size=(50, 3)) * .5; a, b = exact(d, w, m), closed(d, w, m); err = max(err, abs(a @ X - b).max() / abs(b).max(), abs(b @ Y - a).max() / abs(a).max())
report('tc-13', err < 1e-9 and rk == [6, 22, 52, 100], f"closed form and exact series determine each other up to order 3, error {err:.0e}, numbers {rk}")

def exception(d, w):                           # all in one plane with the point, and the dual points (al, be) of the worldlines al X+ + be X- = 1 on one line
    M = np.r_[d, w]
    if np.linalg.matrix_rank(M, tol=1e-9) > 1: return False
    e = M[np.argmax(np.linalg.norm(M, axis=1))]; e = e / np.linalg.norm(e); z = -(d @ e); t = -np.linalg.norm(d, axis=1); g = np.sqrt(1 + (w**2).sum(1)); s = w @ e; D = (t + z) * (g - s) - (t - z) * (g + s)
    return np.linalg.matrix_rank(np.c_[(g - s) / D, -(g + s) / D, np.ones(len(d))], tol=1e-8) < 3
def concurrent(T, Z, vs, e):                   # worldlines through the event (T, Z) on the line e, with velocities vs; retarded places seen from 0
    D, W = [], []
    for v in vs:
        for s in (1, -1):
            z = (Z - v * T) / (1 + v * s)
            if z * s > 1e-9: D.append(-z * e); W.append(v / np.sqrt(1 - v * v) * e)
    return np.array(D), np.array(W)
cnt = {}; ok = True; low = [9., 9.]; e1 = np.eye(3)[0]
while sum(cnt.values()) < 6000:
    D = rng.integers(-2, 3, size=(4, 3)).astype(float); W = rng.integers(-1, 2, size=(4, 3)) * .75; r = rng.random()
    if r < .35: ax = np.r_[1, rng.integers(0, 2, size=2)]; D = np.outer(rng.integers(-3, 4, size=4), ax).astype(float); W = np.outer(rng.integers(-1, 2, size=4) * .75, ax)
    if r < .12: D, W = concurrent(*rng.uniform(-3, 3, size=2), rng.choice([-.75, -.5, -.25, 0, .25, .5, .75], 4, replace=False), e1)
    if len(D) != 4 or min(np.linalg.norm(D, axis=1)) == 0 or len({tuple(np.round(np.r_[a, b], 9)) for a, b in zip(D, W)}) < 4: continue
    x = bool(exception(D, W)); cl = tuple(sorted(map(int, np.unique(np.round(W, 9), axis=0, return_counts=True)[1]), reverse=True)); cnt[cl, x] = cnt.get((cl, x), 0) + 1
    for sp_ in (1, 2):
        s3, s2 = (np.linalg.svd(unit(closed(D, W, m, sp_)), compute_uv=False)[-1] for m in (3, 2)); ok &= s3 > 1e-7 and (s2 < 1e-11) == x; low[sp_ - 1] = min(low[sp_ - 1], s3)
report('tc-14', ok and len({c for c, _ in cnt}) == 5, "four worldlines, charges and masses: third derivatives separate all, smallest singular value %.0e and %.0e; second derivatives fail exactly at the exception; (equal velocities, exception): number " % tuple(low) + ', '.join(f"{k}: {v}" for k, v in sorted(cnt.items())))

a, b, t = sp.symbols('a b t'); f = sp.factorial; ser = lambda p: sp.series((1 - 2 * t * (a + b) + t**2 * (a - b)**2)**(-p), t, 0, 5).removeO()
ok = sp.expand(ser(sp.Rational(3, 2)) - sum(f(i + k + 1) * f(i + k + 2) / (2 * f(i) * f(i + 1) * f(k) * f(k + 1)) * a**i * b**k * t**(i + k) for i in range(5) for k in range(5 - i))) == 0
ok &= all(c > 0 for c in sp.Poly(sp.expand(ser(sp.Rational(5, 2))), a, b, t).coeffs()); random.seed(3); full = sharp = True; num = 0
def tay(X, Y, p, n):                           # Taylor coefficients of (1 + 2 X t + Y t^2)^(-p)
    C = [sp.Integer(1), -2 * p * X]
    for l in range(2, n): C.append((-2 * (l + p - 1) * X * C[l - 1] - (l + 2 * p - 2) * Y * C[l - 2]) / l)
    return C[:n]
for K in (2, 3, 4, 5):
    for trial in range(36):
        pts = set()
        while len(pts) < K: X = sp.Rational(random.randint(-2, 2), random.choice([1, 2])) * int(trial % 3 > 0); pts.add((X, X * X + sp.Rational(random.randint(1, 6), 2)))
        for p in (sp.Rational(3, 2), sp.Rational(5, 2)):
            A = sp.Matrix([tay(X, Y, p, 2 * K - 1) for X, Y in pts]); full &= A.rank() == K; num += 1
            if trial % 3 == 0: sharp &= A[:, :2 * K - 2].rank() == K - 1
            full &= sp.Matrix([w for X, Y in pts for c in [tay(X, Y, p, 2 * K)] for w in (c, [0] + c[:-1])]).det() != 0
report('tc-15', bool(ok and full and sharp), f"expansion in the plane has positive coefficients; order of vanishing at most 2K-2, reached, and 2K-1 with linear numerators: {num} sets with K = 2 to 5, half-integer powers -3/2 and -5/2")

ax = np.array([.48, .6, .64]); D, W = concurrent(1.3, 1.1, (-.5, -.2, .1, .45), ax); q = np.c_[D, W]; fn = lambda q: closed(q[:, :3], q[:, 3:], 2); J = fn(q); s, V = np.linalg.svd(J.T)[1:]; c = V[-1]; h = 1e-5; col = list(J)
for i in range(4):
    for k in range(6): u, v = q.copy(), q.copy(); u[i, k] += h; v[i, k] -= h; col.append(c @ (fn(u) - fn(v)) / (2 * h))
ker = int((np.linalg.svd(unit(np.array(col)), compute_uv=False) < 1e-8).sum()); ln = {}
for side in (1, -1):                           # two charges that move along one line through the point, on the same or on opposite sides: only motions along the line are varied
    for m in (1, 2, 3, 4):
        kin = m + 2; w = 4 + 3 * kin; P = np.zeros((2, w)); P[:, 0] = [1, .7]; P[:, 3] = [1, 1.8 * side]; P[:, 6::3] = np.c_[[.2, -.3], rng.normal(size=(2, kin - 1)) * .3]; keep = np.r_[0, 3, 6:w - 3:3]   # the last derivative has no effect
        A = jac(P, m, kin)[:, np.r_[keep, keep + w]]; A = A / np.linalg.norm(A, axis=0); S, V = np.linalg.svd(A)[1:]; r = int((S > 1e-10 * S[0]).sum()); K = V[r:].reshape(len(V) - r, 2, len(keep)); ln[side, m] = r, len(V), bool(len(K) == 0 or abs(K[:, :, :-1]).max() < 1e-9)
want = {(1, 1): (3, 8, False), (1, 2): (6, 10, False), (1, 3): (10, 12, False), (1, 4): (13, 14, True), (-1, 1): (3, 8, False), (-1, 2): (6, 10, False), (-1, 3): (10, 12, False), (-1, 4): (14, 14, True)}
report('tc-16', s[-1] < 1e-12 and s[-2] > 1e-3 and ker == 11 and ln == want, f"solutions near an exception: dimension {ker} = 4 (plane) + 2 (event) + 4 (velocities) + 1 (scale); arbitrary motion along a line, (side, order): (rank, unknowns, all but the highest derivatives fixed) {ln}")
eps4, eps3 = (np.zeros((n,) * n) for n in (4, 3))
for e in (eps4, eps3):
    for p in itertools.permutations(range(e.ndim)): e[p] = round(np.linalg.det(np.eye(e.ndim)[list(p)]))
def boost(w): g = np.sqrt(1 + w @ w); L = np.eye(4); L[0, 0] = g; L[0, 1:] = L[1:, 0] = w; L[1:, 1:] += np.outer(w, w) / (1 + g); return L
def faraday(X, w): L = boost(w); x = np.linalg.solve(L, X)[1:]; F = np.zeros((4, 4)); F[0, 1:] = x / np.linalg.norm(x)**3; F[1:, 0] = -F[0, 1:]; M = G @ L @ G; return M @ F @ M.T   # field of a moving charge, by a boost of the Coulomb field
def weyl(X, w):                                # Weyl tensor of a moving mass, by a boost of E = (1 - 3 n n)/r^3
    L = boost(w); x = np.linalg.solve(L, X)[1:]; d = np.linalg.norm(x); E = np.eye(3) / d**3 - 3 * np.outer(x, x) / d**5; C = np.zeros((4,) * 4); C[0, 1:, 0, 1:] = C[1:, 0, 1:, 0] = E; C[0, 1:, 1:, 0] = C[1:, 0, 0, 1:] = -E; C[1:, 1:, 1:, 1:] = -np.einsum('abm,cdn,mn->abcd', eps3, eps3, E)
    M = G @ L @ G; return np.einsum('abcd,ea,fb,gc,hd->efgh', C, M, M, M, M)
dev = [0, 0]; slope = []
for _ in range(20):
    d, w = rng.normal(size=3), rng.normal(size=3) * .6; R = np.r_[np.linalg.norm(d), d]; v = boost(rng.normal(size=3) * .5)[0]; u = boost(w)[0]; B, H = [], []
    for x in np.linspace(-1, 1, 7):
        X = R + x * v; q = (X @ G @ u)**2 - X @ G @ X; B.append(np.einsum('abcd,ae,bf,ef,c->d', eps4, G, G, faraday(X, w), v) * q**1.5); H.append(np.einsum('abef,ei,fj,ijcd,a,c->bd', eps4, G, G, weyl(X, w), v, v) * q**2.5)
    dev = max(dev[0], abs(np.diff(B, axis=0)).max() / abs(np.array(B)).max()), max(dev[1], abs(np.diff(H, 2, axis=0)).max() / abs(np.array(H)).max()); slope.append(abs(np.diff(H, axis=0)).max() / abs(np.array(H)).max())
report('tc-17', max(dev) < 1e-10 and min(slope) > 1e-3, f"magnetic field: numerator constant, error {dev[0]:.0e}; magnetic tide: numerator linear, second differences {dev[1]:.0e}")
def seen(x0, v, w, t):                                                   # electric and magnetic field at the origin of the frame, for the observer with velocity w, on whose worldline the time coordinate is t
    r = w * t - x0 - v * t; g2 = 1 - v @ v; E = g2 * r / (g2 * (r @ r) + (r @ v)**2)**1.5; B = np.cross(v, E); g = 1 / np.sqrt(1 - w @ w)
    f = lambda A, C: g * (A + np.cross(w, C)) - (g - 1) * w * (A @ w) / max(w @ w, 1e-300); return f(E, B), f(B, -E)
same = other = 0; turn = 9
for _ in range(20):
    v, b = rng.uniform(.05, .95), rng.uniform(.3, 2); A = (np.array([0, b, 0]), np.array([v, 0, 0])); C = (np.array([-b, 0, 0]), np.array([0, v, 0])); w = rng.normal(size=3) * .2
    for t in np.linspace(-4, 4, 17): (e1, b1), (e2, b2) = seen(*A, np.zeros(3), t), seen(*C, np.zeros(3), t); same = max(same, abs(b1 - b2).max(), abs(b1 + np.array([0, 0, (1 - v * v) * b * v / (v * v * t * t + (1 - v * v) * b * b)**1.5])).max())
    (e1, b1), (e2, b2) = seen(*A, np.zeros(3), 0), seen(*C, np.zeros(3), 0); turn = min(turn, np.linalg.norm(e1 - e2) / np.linalg.norm(e1)); (e1, b1), (e2, b2) = seen(*A, w, 0), seen(*C, w, 0); other += np.linalg.norm(b1 - b2) > 1e-6 * np.linalg.norm(b1)
rk = []
for N in range(1, 6): s = [sp.Rational(k, 7) for k in random.Random(N).sample(range(1, 40), N)]; a = [sp.Rational(k, 5) for k in random.Random(9 * N).sample([-9, -4, -3, 2, 5, 7], N)]; rk.append(sp.Matrix(2 * N - 1, 2 * N, lambda k, j: s[j]**k if j < N else (a[j - N] * k * s[j - N]**(k - 1) if k else 0)).rank())
report('tc-20', same < 1e-9 and turn > 1 and other == 20 and rk == [1, 3, 5, 7, 9], f"two worldlines of one charge: same magnetic field at all times for one observer, difference {same:.0e}, different for another in {other} of 20 cases; charges on a ray, ranks up to order 2N-2 for N = 1 to 5: {rk}")
print('all checks pass' if not bad else f'{bad} FAIL'); sys.exit(bad > 0)
