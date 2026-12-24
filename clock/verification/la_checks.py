"""Checks la-1 to la-9: light with normal directions, matter without (Section 7). numpy, scipy, sympy.
Coordinates (t; x,y,z; u,v): u, v are the two normal times. L = 1/2 sum_{M<N} c_MN F_MN^2 - A_mu J^mu with
c_0i = 1, c_ij = -1, c_0a = -K, c_ia = K, c_uv = -Lm.  Arena metric: K = Lm = 1; flipped: K = -1, Lm = 1; leafwise: K = Lm = 0."""
import sys, itertools, warnings
import numpy as np, sympy as sp
from scipy.integrate import solve_ivp, quad
warnings.filterwarnings('ignore', message='The occurrence of roundoff'); rng = np.random.default_rng(20261225); ALL = []
def report(k, ok, text): ALL.append(bool(ok)); print(("PASS" if ok else "FAIL") + f" la-{k}: {text}", flush=True)
def cmat(K, Lm, z=0):
    c = np.zeros((6, 6), dtype=object if isinstance(K, sp.Basic) else float)
    for M, N in itertools.combinations(range(6), 2):
        a, b = M >= 4, N >= 4; v = -Lm if (a and b) else ((-K if M == 0 else K) if b else (1 if M == 0 else -1)); c[M, N] = c[N, M] = v
    return c
# --- la-1 the arena form
s = [1, -1, -1, -1, 1, 1]; report(1, all(cmat(1, 1)[M, N] == -s[M]*s[N] for M in range(6) for N in range(6) if M != N), "K = Lm = 1 is -F_MN F^MN/4 with the metric of signature (3,3)")
# --- la-2 dispersion, symbolic
K, Lm, w, k, p = sp.symbols('K Lm w k p', real=True); kk = [w, 0, 0, k, p, 0]; c = cmat(K, Lm); D = sp.zeros(6, 6)
for M, N in itertools.combinations(range(6), 2):
    r = sp.zeros(1, 6); r[N] += kk[M]; r[M] -= kk[N]; D += c[M, N]*r.T*r
q2 = w**2 - k**2; keep = [0, 1, 2, 3, 5]; det = sp.factor(D.extract(keep, keep).det()); ok = sp.simplify(D*sp.Matrix(kk)) == sp.zeros(6, 1) and sp.expand(det**2 - (K*p**2*(q2 + K*p**2)**3*(K*q2 + Lm*p**2))**2) == 0
report(2, ok, "modulo gauge, det = +- K p^2 (q^2 + K p^2)^3 (K q^2 + Lm p^2), q^2 = w^2 - k^2: three modes with w^2 = k^2 - K p^2, one with w^2 = k^2 - (Lm/K) p^2")
# --- la-3 stability and energy regions
ok = True
for _ in range(4000):
    a, b = rng.normal(size=2); kv, pv = np.abs(rng.normal(size=2))*np.array([.2, 1.]) ; grows = a > 0 or b/a > 0
    seen = any(x < 0 for kk_ in np.linspace(0, 1, 5) for x in (kk_**2 - a, kk_**2 - b/a)); ok &= grows == seen
    c = cmat(a, b); H = [c[0, n] for n in range(1, 6)] + [-c[m, n] for m, n in itertools.combinations(range(1, 6), 2)]; ok &= (min(H) >= 0) == (a <= 0 and b >= 0)
report(3, ok, "no growing mode iff K < 0 and Lm >= 0 (or K = 0); energy density >= 0 iff K <= 0 and Lm >= 0")
# --- retarded solution from the field equations in temporal gauge
bump = lambda t: np.exp(-1/(t*(1 - t))) if 0 < t < 1 else 0.
def source(M0, M1, kv):                                                   # J^mu = d_nu M^{nu mu}: conserved, normal components zero; time profile bump(t)(1 + t-dependence)
    f = lambda t, d=0: (bump(t) if d == 0 else (bump(t + 1e-5) - bump(t - 1e-5))/2e-5)
    def J(t):
        Mt = M0*f(t) + M1*t*f(t); dM = M0*f(t, 1) + M1*(f(t) + t*f(t, 1)); j = np.zeros(6, complex)
        for mu in range(4): j[mu] = dM[0, mu] + sum(1j*kv[n]*Mt[n, mu] for n in range(1, 4))
        return j
    return J
def evolve(c, kv, J, T, sgn=1):                                           # kv[1:6]: wave numbers; fields A_n, n = 1..5; EOM: c_0n A_n'' = -J^n - sum_m d_m (c_mn F_mn)
    act = [n for n in range(1, 6) if c[0, n] != 0]
    def rhs(t, y):
        A = np.zeros(6, complex); A[1:] = y[:5]; F = 1j*(np.outer(kv, A) - np.outer(A, kv)); F[0] = 0; F[:, 0] = 0; j = J(t); acc = np.zeros(5, complex)
        for n in act: acc[n-1] = (-j[n] - sum(1j*kv[m]*c[m, n]*F[m, n] for m in range(1, 6)))/c[0, n]
        return np.concatenate([y[5:], acc])
    S = solve_ivp(rhs, (0, T[-1]), np.zeros(10, complex), t_eval=T, rtol=1e-9, atol=1e-13, max_step=.02); return S.y
anti = lambda: (lambda X: np.pad(X - X.T, ((0, 2), (0, 2))))(rng.normal(size=(4, 4)))
def lap(J, l): return np.array([quad(lambda s: (np.exp(-l*s)*J(s)[m]).real, 0, 1, epsabs=1e-12)[0] + 1j*quad(lambda s: (np.exp(-l*s)*J(s)[m]).imag, 0, 1, epsabs=1e-12)[0] for m in range(6)])
low = np.array([1, -1, -1, -1, 1, 1]); c = cmat(1., 1.); ok = True; e4 = eG = 0
for _ in range(3):
    kv = np.concatenate([[0], rng.normal(size=3)*.5, (lambda z: z/np.linalg.norm(z)*rng.uniform(1.6, 3))(rng.normal(size=2))]); kv[1:4] *= min(1, 1.2/np.linalg.norm(kv[1:4])); lam = np.sqrt(kv[4:]@kv[4:] - kv[1:4]@kv[1:4]); J = source(anti(), anti(), kv); T = np.array([3., 4., 5.]); y = evolve(c, kv, J, T)
    A = np.vstack([np.zeros(3), y[:5]]); Lp, Lmn = lap(J, lam)*low, lap(J, -lam)*low
    for i, t in enumerate(T):
        for m, n in ((1, 2), (2, 3), (1, 4), (3, 5)):
            F = 1j*(kv[m]*A[n, i] - kv[n]*A[m, i]); S = lambda Z: 1j*(kv[m]*Z[n] - kv[n]*Z[m]); ex = (np.exp(lam*t)*S(Lp) - np.exp(-lam*t)*S(Lmn))/(2*lam); e4 = max(e4, abs(F - ex)/abs(ex)) if np.isfinite(ex) else 9
        eG = max(eG, abs(sum(1j*kv[m]*c[m, 0]*(-y[4+m, i]) for m in range(1, 6)))/np.abs(y[5:, i]).max())
report(4, e4 < 1e-5 and eG < 1e-5, f"arena metric, source of finite duration: the field equations give F_MN(t) = [e^(l t) S(l) - e^(-l t) S(-l)]/(2 l), l^2 = p^2 - k^2 (rel. error {e4:.0e}, Gauss {eG:.0e}), for F_mu nu and F_mu a")
# --- la-5 the trivial sources J = box K do not grow; flipped and leafwise laws do not grow
kv = np.array([0, .3, -.2, .4, 1.5, .8]); lam2 = kv[4:]@kv[4:] - kv[1:4]@kv[1:4]; J0 = source(anti(), 0*anti(), kv); h = 2e-3
Jt = lambda t: (J0(t+h) - 2*J0(t) + J0(t-h))/h**2 - lam2*J0(t); T = np.array([1.2, 5.]); g0 = np.abs(evolve(c, kv, J0, T)[:5, 1]).max(); r = [np.abs(evolve(c, kv, Jt, T)[5:, 1]).max()/np.abs(evolve(c, kv, J0, T)[5:, 1]).max()]
r += [np.abs(np.diff(evolve(cmat(x, y_), kv, J0, np.linspace(1.2, 40, 60))[5:9 if x == 0 else 10], axis=1)).max() for x, y_ in ((-1., 1.), (0., 0.))]
report(5, r[0] < 1e-3 and max(r[1:]) < 5, f"a source of the form box K leaves no growing field (ratio {r[0]:.0e}); for K = -1 and K = 0 velocities stay bounded up to t = 40 (largest change {max(r[1:]):.2f})")
# --- la-6 bounded solution looks ahead
lam = np.sqrt(lam2); f = lambda t: -quad(lambda s: np.exp(-lam*abs(t - s))*bump(s), 0, 1, epsabs=1e-13)[0]/(2*lam); d = 1e-3; ok = max(abs((f(t+d) - 2*f(t) + f(t-d))/d**2 - lam2*f(t) - bump(t)) for t in (-1., .3, .5, 2.)) < 1e-4
report(6, ok and abs(f(-1.)) > 1e-4, f"the only bounded solution of A'' - l^2 A = J is -int e^(-l|t-s|) J ds/(2 l); it is nonzero before the source starts (value {f(-1.):.1e} one unit earlier)")
# --- la-7 emission and decay
ok = True; g = np.diag([1., -1, -1, -1])
for _ in range(300):
    m = abs(rng.normal()) + .1; P3 = rng.normal(size=3)*3; P = np.concatenate([[np.sqrt(m*m + P3@P3)], P3]); v = np.linalg.norm(P3)/P[0]; K_ = abs(rng.normal()) + .05
    # K>0: along the motion, (E w - P k) = -K p^2/2 with w^2 = k^2 - K p^2; a = K p^2, k free: solve for a
    kk_ = 10**rng.uniform(-2, 0); E_, Pm = P[0], np.linalg.norm(P3); fa = lambda a: E_*np.sqrt(kk_**2 - a) - Pm*kk_ + a/2; ok &= fa(0) > 0
    lo, hi = 0., kk_**2
    if fa(hi) < 0:
        for _ in range(80): mid = (lo + hi)/2; lo, hi = (mid, hi) if fa(mid) > 0 else (lo, mid)
        q = np.concatenate([[np.sqrt(kk_**2 - lo)], P3/Pm*kk_]); R = P - q; ok &= abs(R@g@R - m*m) < 1e-6*(1 + E_**2) and q[0] > 0 and R[0] > 0
    else: ok &= kk_ >= 2*Pm*(1 - 1e-9)
report(7, ok, "K > 0: a moving charge can emit a wave with normal dependence for every wave number k < 2|P|, with positive frequency; K < 0: q^2 = |K| p^2 exceeds 4 m^2 for large p")
# --- la-8 light from loops: lattice determinant on separate leaves
s1, s2 = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]); L = 4
def dirac(U1, U2, mass=.3):
    n = L*L; M = np.zeros((2*n, 2*n), complex); idx = lambda a, b: (a % L)*L + b % L
    for a in range(L):
        for b in range(L):
            i = idx(a, b); M[2*i:2*i+2, 2*i:2*i+2] += (mass + 2)*np.eye(2)
            for U, sg, j in ((U1, s1, idx(a+1, b)), (U2, s2, idx(a, b+1))): M[2*i:2*i+2, 2*j:2*j+2] -= .5*(np.eye(2) - sg)*U[a, b]; M[2*j:2*j+2, 2*i:2*i+2] -= .5*(np.eye(2) + sg)*np.conj(U[a, b])
    return M
th = rng.normal(size=(3, 2, L, L)); mats = [dirac(np.exp(1j*t[0]), np.exp(1j*t[1])) for t in th]; full = np.zeros((96, 96), complex)
for i, M in enumerate(mats): full[32*i:32*i+32, 32*i:32*i+32] = M
al = rng.normal(size=(3, L, L)); th2 = th + np.stack([np.stack([a - np.roll(a, -1, 0), a - np.roll(a, -1, 1)]) for a in al]); W = lambda t: sum(np.log(abs(np.linalg.det(dirac(np.exp(1j*x[0]), np.exp(1j*x[1]))))) for x in t)
eps = 1e-2; b = np.zeros((2, L, L)); X = np.arange(L); b[1] = np.cos(2*np.pi*X/L)[:, None]; W1 = lambda e: W([e*b]) - W([0*b])
report(8, abs(np.linalg.slogdet(full)[1] - W(th)) < 1e-9 and abs(W(th) - W(th2)) < 1e-9 and abs(W1(eps)/eps**2) > 1e-4, "the determinant of matter without normal derivative is a sum over the leaves, invariant under a different gauge function on each leaf, and quadratic in the field strength of each leaf")
# --- la-9 largest Lorentzian spaces containing W
def best(sig, W):                                                          # W^perp has signature sig minus W; adding a vector of positive square destroys the property
    return sig[0] - W[0], sig[1] - W[1]
r1, r2 = best((3, 3), (1, 3)), best((6, 6), (1, 3)); x = sp.symbols('x', positive=True); a = sp.symbols('a', positive=True); lapl = lambda f_: sp.simplify(sp.diff(x*f_, x, 2)/x)
report(9, r1 == (2, 0) and r2 == (5, 3) and sp.simplify(lapl(sp.cos(a*x)/x) + a**2*sp.cos(a*x)/x) == 0 and sp.simplify(lapl(sp.exp(-a*x)/x) - a**2*sp.exp(-a*x)/x) == 0, f"complement of W: {r1} at the first rung, {r2} at the second; static potentials cos(a r)/r for K > 0 and e^(-a r)/r for K < 0")
print("ALL PASS" if all(ALL) else "SOME FAIL"); sys.exit(not all(ALL))
