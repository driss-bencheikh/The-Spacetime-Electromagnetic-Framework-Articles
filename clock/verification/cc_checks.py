"""Checks cc-1 to cc-10: one causal order for matter and light (Sections 3 and 6). numpy, scipy."""
import itertools, sys
import numpy as np
from scipy.linalg import null_space, expm
rng = np.random.default_rng(20261222); ALL = []
def report(k, ok, text): ALL.append(bool(ok)); print(("PASS" if ok else "FAIL") + f" cc-{k}: {text}")
ev = np.linalg.eigvalsh; pos = lambda M: ev((M + M.conj().T)/2)[0] > 1e-9
# --- Cl(3,3) on S = R^8, e1..e3 symmetric (+1), e4..e6 antisymmetric (-1)
I2, sx, sz, ep = np.eye(2), np.array([[0,1.],[1,0]]), np.diag([1.,-1]), np.array([[0,1.],[-1,0]])
k3 = lambda a, b, c: np.kron(a, np.kron(b, c))
e = [k3(sx,I2,I2), k3(sz,sx,I2), k3(sz,sz,sx), k3(ep,I2,I2), k3(sz,ep,I2), k3(sz,sz,ep)]; eta = np.diag([1.,1,1,-1,-1,-1])
cl = all(np.allclose(e[i]@e[j] + e[j]@e[i], 2*eta[i,j]*np.eye(8)) for i in range(6) for j in range(6))
wT, wS = e[0]@e[1]@e[2], e[3]@e[4]@e[5]; s = lambda v: sum(x*g for x, g in zip(v, e))
ok = cl
for _ in range(300):
    n = rng.normal(size=6); a, b = rng.normal(size=2); A = 1j*(a*wT + b*wS)@s(n); w = ev(A)
    ok &= np.allclose(A, A.conj().T) and np.allclose(w, -w[::-1])
X = [e[i]@e[j] for i in range(6) for j in range(i)]; ok &= all(np.allclose(x.T@w0 + w0@x, 0) for x in X for w0 in (wT, wS))
report(1, ok, "arena: the invariant densities i(a wT + b wS)n on covectors have a spectrum symmetric about 0: no n gives a positive density")
# --- densities on three-covectors
def tri(V):                                                                # slash of v1^v2^v3 (antisymmetrised)
    P = np.zeros((8,8))
    for p in itertools.permutations(range(3)): P += np.linalg.det(np.eye(3)[list(p)])*s(V[p[0]])@s(V[p[1]])@s(V[p[2]])
    return P/6
PT = lambda V, a=1., b=0.: -a*wT@tri(V) + b*wS@tri(V)
ok = np.allclose(PT(np.eye(6)[:3]), np.eye(8)) and np.allclose(wS@tri(np.eye(6)[3:]), np.eye(8)); cnt = {}
for a, b in ((1., 0.), (1., .6), (.6, 1.), (0., 1.)):
    for _ in range(700):
        V = rng.normal(size=(3,6))*np.where(rng.random() < .5, np.r_[1,1,1,.4,.4,.4], np.r_[.4,.4,.4,1,1,1]); g = ev(V@eta@V.T); M = PT(V, a, b); ok &= np.allclose(M, M.T)
        sig = int((g > 0).sum()); orient = np.linalg.det(V[:,:3]) if a > b else np.linalg.det(V[:,3:])
        want = (sig == 3 if a > b else sig == 0) and orient > 0; ok &= pos(M) == want; cnt[(a > b, sig)] = cnt.get((a > b, sig), 0) + pos(M)
for _ in range(200): ok &= not pos(PT(rng.normal(size=(3,6)), 1., 1.))
report(2, ok, f"arena: a density on three-covectors is positive exactly on the oriented positive-definite triples (|a|>|b|) or the negative-definite ones (|b|>|a|), never if a = b; positive cases by signature {cnt}")
# --- half-spinor: triple <-> Euclidean form on M, triple <-> majorant of eta
Gam = wT@wS; w, U = np.linalg.eigh(Gam); Mp = U[:, w > 0]; ok = np.allclose(sorted(w), [-1]*4 + [1]*4)
bi = [(i,j) for i in range(6) for j in range(i)]
def so33(): return expm(sum(.4*rng.normal()*(np.outer(np.eye(6)[i], eta[j]) - np.outer(np.eye(6)[j], eta[i])) for i, j in bi))
for _ in range(40):
    V = (so33()@np.eye(6)[:, :3]).T; E = Mp.T@PT(V)@Mp; ok &= pos(E) and np.isclose(np.linalg.det(E), 1)
    Q = 2*sum(np.outer(eta@v, eta@v) for v in V) - eta; ok &= pos(Q) and np.allclose((np.linalg.inv(eta)@Q)@(np.linalg.inv(eta)@Q), np.eye(6))
report(3, ok, "a triple gives a Euclidean form of determinant 1 on the half-spinor space M, and a positive form H on R^(3,3) with (eta^-1 H)^2 = 1")
# --- energy forms in the field reading; coordinates (E, B), eta = -E.B
ETA = -np.block([[np.zeros((3,3)), np.eye(3)], [np.eye(3), np.zeros((3,3))]])/2
isM = lambda H: (lambda J: np.allclose(J@J, J[0]@J[:,0]*np.eye(6)))(np.linalg.solve(ETA, H))
ok = True
for _ in range(200):
    x = np.exp(rng.normal(size=3)); ok &= not isM(np.diag([*x, *x])/2); ok &= isM(np.diag([x[0]]*6)/2)
report(4, ok, "field reading: the energy form of light with positive weights is a multiple of such a form H iff the three weights are equal")
# --- matter laws A: M* -> Herm(m)
herm = lambda m: (lambda a: a + a.conj().T)(rng.normal(size=(m,m)) + 1j*rng.normal(size=(m,m)))/2
def matter(m): A = [.35*herm(m) for _ in range(4)]; A[0] = A[0] + 1.5*np.eye(m); return A
val = lambda A, n: sum(x*a for x, a in zip(n, A)); ok = True; c = [0, 0]
for _ in range(25):
    m = int(rng.integers(2, 5)); A = matter(m)
    if not pos(A[0]): continue
    for _ in range(40):
        n = np.r_[1, 1.6*rng.normal(size=3)]; w, v = np.linalg.eigh(val(A, n)); cur = np.array([(v[:,0].conj()@a@v[:,0]).real for a in A])
        ok &= np.isclose(cur@n, w[0]); c[int(w[0] > 0)] += 1
        for _ in range(5): p = rng.normal(size=m) + 1j*rng.normal(size=m); j = np.array([(p.conj()@a@p).real for a in A]); ok &= w[0] <= 0 or j@n > 0
report(5, ok, f"matter: n(j) = psi* A(n) psi, so A(n) > 0 iff n > 0 on all currents ({c[1]} positive, {c[0]} not): the space cone and the current cone are dual")
ok = True
for _ in range(200):
    A = [herm(2) for _ in range(4)]; pts = [np.eye(4)[i] + np.eye(4)[j] for i in range(4) for j in range(4)]; d = lambda n: np.linalg.det(val(A, n)).real
    g = np.array([[(d(np.eye(4)[i] + np.eye(4)[j]) - d(np.eye(4)[i]) - d(np.eye(4)[j]))/2 for j in range(4)] for i in range(4)]); ok &= (ev(g) > 0).sum() == 1 and (ev(g) < 0).sum() == 3
    for _ in range(10): n = rng.normal(size=4); w = ev(val(A, n)); ok &= (n@g@n > 0) == (w[0]*w[1] > 0); p = rng.normal(size=2) + 1j*rng.normal(size=2); j = np.array([(p.conj()@a@p).real for a in A]); ok &= abs(j@np.linalg.solve(g, j)) < 1e-7*(j@j)*np.abs(np.linalg.inv(g)).max()
report(6, ok, "two components: det A(n) is a quadratic form of signature (1,3), its cone is the space cone, and all currents are null")
s3 = [np.eye(2), sx, sz]; ort = [np.diag(np.eye(4)[i]) for i in range(4)]; mix = [np.block([[s3[i] if i < 3 else 0*I2, np.zeros((2,1))], [np.zeros((1,2)), np.array([[1. if i == 3 else 0.]])]]) for i in range(4)]; ok = True
for _ in range(100):
    n, t = rng.normal(size=4), np.exp(rng.normal(size=4)); D = np.diag(np.sqrt(t)); ok &= np.allclose(D@val(ort, n)@D, val(ort, t*n)) and pos(val(ort, n)) == (n.min() > 0)
    ok &= pos(val(mix, n)) == (n[0] > np.hypot(n[1], n[2]) and n[3] > 0)
report(7, ok, "matter laws with transitive symmetry and other cones exist: the quadrant cone (4 components) and Lorentz_3 x R_+ (3 components)")
# --- light laws, quadratic form G on two-forms
Ix = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]; w2 = lambda a, b: np.array([a[i]*b[j] - a[j]*b[i] for i, j in Ix])
def res(G, V): V = np.array(V); return V@G@V.T
Nm = lambda G, n: res(G, [w2(n, a) for a in null_space(n[None]).T])
Um = lambda G, u: (lambda A: res(G, [w2(A[i], A[j]) for i, j in ((0,1),(0,2),(1,2))]))(null_space(u[None]).T)
inN = lambda G, n: ev(Nm(G, n))[0] > 0
inU = lambda G, u: ev(Um(G, u))[-1] < 0
def maxw(q): return np.array([[-(q[a,c]*q[b,d] - q[a,d]*q[b,c]) for c, d in Ix] for a, b in Ix])/1.   # q inverse metric (+,-,-,-)
clock = lambda x: np.diag([x[0], x[1], x[2], -x[2], -x[1], -x[0]]).astype(float)
def light_law(sp=1.):
    def pd(): q = np.linalg.qr(rng.normal(size=(3,3)))[0]; return q@np.diag(np.exp(rng.uniform(-sp, sp, 3)))@q.T
    C = .3*sp*rng.normal(size=(3,3)); return np.block([[pd(), C], [C.T, -pd()]])
h = np.diag([1.,-1,-1,-1]); e0 = np.array([1.,0,0,0])
def met(): A = np.eye(4) + .25*rng.normal(size=(4,4)); A[0,1:] = .1*A[0,1:]; c = np.exp(.5*rng.normal()); return A@np.diag([1, -c, -c, -c])@A.T       # inverse metric of the matter
def exitpt(f, a, d):                                                      # last point of a + s d inside the convex set f
    lo, hi = 0., 1.
    while f(a + hi*d): hi *= 2
    for _ in range(70): mid = (lo + hi)/2; lo, hi = (mid, hi) if f(a + mid*d) else (lo, mid)
    return lo
def radiated(G, u):                                                       # light covector k > 0 on U_+, k(u) < 0, from the exit point of e0 -> u
    s0 = exitpt(lambda x: inU(G, x), e0, u - e0); ub = e0 + s0*(u - e0); A = null_space(ub[None]).T; W, v = np.linalg.eigh(Um(G, ub))
    b = sum(c0*w2(A[i], A[j]) for c0, (i, j) in zip(v[:,-1], ((0,1),(0,2),(1,2)))); F = np.zeros((4,4))
    for c0, (i, j) in zip(b, Ix): F[i,j] = c0; F[j,i] = -c0
    U = np.linalg.svd(F)[0][:, :2]; f = [b@G@w2(U[:,i], e0) for i in (0, 1)]; k = f[1]*U[:,0] - f[0]*U[:,1]; return k*np.sign(k@e0)
ok = True; c = [0, 0]
for _ in range(60):
    G, q = light_law(), met(); g = np.linalg.inv(q)
    if not (q[0,0] > 0 and g[0,0] > 0): continue
    for _ in range(6):
        u = np.r_[1, .5*rng.normal(size=3)]
        if u@g@u <= 1e-3: continue
        p = g@u/np.sqrt(u@g@u)
        if inU(G, u):
            c[0] += 1                                                     # inside: no light covector gives a solution
            for _ in range(6):
                d = np.r_[0, rng.normal(size=3)]; k = e0 + exitpt(lambda x: inN(G, x), e0, d)*d; ok &= k@u > 0; lam = 2*(p@q@k)/(k@q@k); p2 = p - lam*k; ok &= lam < 0 or p2@q@p < 0
        else:
            c[1] += 1; k = radiated(G, u); lam = 2*(p@q@k)/(k@q@k); p2 = p - lam*k
            ok &= abs(ev(Nm(G, k))).min() < 1e-6*np.abs(Nm(G, k)).max() and k@u < 1e-9 and k@q@k < 0 and lam > 0 and np.isclose(p2@q@p2, 1, atol=1e-5) and p2@q@p > 0
report(8, ok and min(c) > 30, f"kinematics: a massive charge with motion u can emit a light quantum iff u is outside U ({c[1]} emitting with exact recoil, {c[0]} not)")
ok = True; c = dict(cherenkov=0, decay=0, both=0, none=0)
def test(G, q, N=250):
    g = np.linalg.inv(q); L = np.linalg.cholesky(-q[1:,1:] + np.outer(q[0,1:], q[0,1:])/q[0,0]); C1 = C2 = True
    for _ in range(N):
        d = rng.normal(size=3); d /= np.linalg.norm(d); v = np.r_[0, L@d]; f = lambda x: x@g@x > 0; u0 = q[0]/q[0,0]; u = u0 + (1 - 1e-7)*exitpt(f, u0, v)*v; C1 &= inU(G, u)
        k = e0 + (1 + 1e-9)*exitpt(lambda x: inN(G, x), e0, np.r_[0, d])*np.r_[0, d]; C2 &= not (k@q@k > 1e-6*(k@k))
    return C1, C2
for _ in range(60):
    G, q = light_law(rng.choice([.05, .3, 1.])), met(); t = test(G, q, 60); c["none" if all(t) else "both" if not any(t) else "decay" if t[0] else "cherenkov"] += 1
same = [test(maxw(q)*1.7, q) for q in (met() for _ in range(12)) if inN(maxw(q), e0) and inU(maxw(q), e0)]
report(9, c["none"] == 0 and len(same) > 5 and all(all(t) for t in same), f"stability: {c} for 60 pairs of different light and matter laws; with the same metric neither process occurs ({len(same)} cases)")
ok = True
for _ in range(60):
    x = np.exp(rng.normal(size=3)); G = clock(x); r = np.sqrt(min(x[0]/x[1], x[1]/x[0])); cD = np.exp(rng.normal())
    u = np.array([1, 0, 0, cD*(1 - 1e-9)]); ok &= inU(G, u) == (cD <= r); kf = np.array([1, 0, 0, r]); ok &= abs(np.linalg.det(Nm(G, kf))) < 1e-9 and ((1 - cD**2*r**2 > 0) == (cD < 1/r))
report(10, ok, "weights, and charges with limit speed cD on an axis: no Cherenkov radiation iff cD <= r, no decay of the fast light iff cD >= 1/r")
print("ALL PASS" if all(ALL) else "SOME FAIL"); sys.exit(not all(ALL))
