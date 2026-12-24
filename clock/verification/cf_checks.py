"""Checks cf-1 to cf-19: light alone and the weights as fields (Section 5, Appendix A). numpy, scipy, sympy; a few seconds.
z = B + iE (f in the paper), weights X complex symmetric 3x3, L = -Re(z^T X z)/2, S = (E^2-B^2)/2, P = E.B, q = z.z = -2S + 2iP."""
import itertools, sys
import numpy as np, sympy as sp
from scipy.linalg import null_space, expm
rng = np.random.default_rng(7); ok_all = True
def report(n, ok, msg):
    global ok_all; ok_all &= bool(ok); print(f"{'PASS' if ok else 'FAIL'} cf-{n}: {msg}")
G3 = [np.array(m, float) for m in ([[0,0,0],[0,0,-1],[0,1,0]], [[0,0,1],[0,0,0],[-1,0,0]], [[0,-1,0],[1,0,0],[0,0,0]])]
def rot(c): return expm(sum(ci * g for ci, g in zip(c, G3)))              # SO(3,C)
def csym(): a = rng.normal(size=(3,3)) + 1j * rng.normal(size=(3,3)); return (a + a.T) / 2
def cher(): a = rng.normal(size=(3,3)) + 1j * rng.normal(size=(3,3)); return (a + a.conj().T) / 2
cvec = lambda: rng.normal(size=3) + 1j * rng.normal(size=3)

# 1 ---- Lagrangian, energy, parameter count, covariance
ok = True
for _ in range(20):
    X, K = csym(), cher(); A, C, Kr, Ki = X.real, X.imag, K.real, K.imag
    Lag = lambda E, B: -.5 * ((B+1j*E) @ X @ (B+1j*E)).real - .5 * ((B-1j*E) @ K @ (B+1j*E)).real
    E, B = rng.normal(size=(2,3)); I = np.eye(3)
    D = np.array([(Lag(E + 1e-3*I[i], B) - Lag(E - 1e-3*I[i], B)) / 2e-3 for i in range(3)])
    ok &= np.isclose(E @ D - Lag(E, B), .5 * E @ (A-Kr) @ E + .5 * B @ (A+Kr) @ B, atol=1e-7)
    O = rot(cvec()); z = O @ (B + 1j*E); X2, K2 = O @ X @ O.T, O.conj() @ K @ O.T
    ok &= np.isclose(-.5*(z @ X2 @ z).real - .5*(z.conj() @ K2 @ z).real, Lag(E, B)) and np.allclose(O @ O.T, I)
rows = []
bas = [np.eye(9)[i].reshape(3,3) for i in range(9)]
Xb = [f * (m + m.T) for m in bas for f in (1, 1j)]; Kb = [m + m.T for m in bas] + [1j * (m - m.T) for m in bas]
def form(X, K): Q = lambda E, B: -.5*((B+1j*E) @ X @ (B+1j*E)).real - .5*((B-1j*E) @ K @ (B+1j*E)).real; return [Q(*np.split(p, 2)) for p in PT]
PT = rng.normal(size=(40, 6)); Z = np.zeros((3,3)); rk = np.linalg.matrix_rank([form(m, Z) for m in Xb] + [form(Z, m) for m in Kb])
report(1, ok and rk == 21, f"energy density = E(A-Kr)E/2 + B(A+Kr)B/2; covariance under SO(3,C); X and K span all {rk} quadratic forms")

# 2 ---- forms vanishing on the null cone
nulls = [rot(cvec()) @ np.array([1, 1j, 0]) for _ in range(40)]
Xs = null_space(np.array([[f(n @ m @ n) for m in Xb] for n in nulls for f in (np.real, np.imag)]))
Ks = null_space(np.array([[(n.conj() @ m @ n).real for m in Kb] for n in nulls]))
dX = np.linalg.matrix_rank([np.concatenate([(M := sum(c * m for c, m in zip(v, Xb))).real.ravel(), M.imag.ravel()]) for v in Xs.T], tol=1e-8)
dK = np.linalg.matrix_rank([np.concatenate([(M := sum(c * m for c, m in zip(v, Kb))).real.ravel(), M.imag.ravel()]) for v in Ks.T], tol=1e-8)
report(2, (dX, dK) == (2, 0), f"n.Xn = 0 on all null n: {dX} real dimensions (complex multiples of 1); n*Kn = 0 on all null n: {dK}")

# 3 ---- every law except Maxwell's has negative energy for some observer
def minE(X, K, O): Xo, Ko = O @ X @ O.T, O.conj() @ K @ O.T; return min(np.linalg.eigvalsh(Xo.real - Ko.real)[0], np.linalg.eigvalsh(Xo.real + Ko.real)[0])
boosts = [rot(1j * eta * d) for eta in (1, 2, 3, 4, 5) for d in (v / np.linalg.norm(v) for v in rng.normal(size=(120, 3)))]
neg = sum(min(minE(np.eye(3) + .02 * csym(), .02 * cher(), O) for O in boosts) < 0 for _ in range(60))
mx = min(minE((1 + .7j) * np.eye(3), Z, O) for O in boosts)
report(3, neg == 60 and mx > .99, f"60 random laws within 2 per cent of Maxwell: {neg} have negative energy for some observer; Maxwell with an axion constant: least eigenvalue {mx:.3f}")

# 4 ---- critical speed of the observer = slowest light
x1, x2, x3 = sp.symbols('x1:4', positive=True); eta = sp.symbols('eta', real=True)
O = sp.Matrix([[sp.cosh(eta), sp.I*sp.sinh(eta), 0], [-sp.I*sp.sinh(eta), sp.cosh(eta), 0], [0, 0, 1]])
M = (O * sp.diag(x1, x2, x3) * O.T).applyfunc(sp.expand)
want = sp.diag(x1*sp.cosh(eta)**2 - x2*sp.sinh(eta)**2, x2*sp.cosh(eta)**2 - x1*sp.sinh(eta)**2, x3)
ok = sp.simplify(O * O.T - sp.eye(3)) == sp.zeros(3) and sp.simplify(M.applyfunc(sp.re) - want) == sp.zeros(3)
report(4, ok, "observer moving along axis 3: Re X' = diag(x1 ch^2 - x2 sh^2, x2 ch^2 - x1 sh^2, x3), positive iff v^2 < min(x1/x2, x2/x1)")

# 5 ---- invariant potentials: signature (5,5), flat null directions
T = [np.diag([1,-1,0]), np.diag([1,1,-2])/3**.5] + [m + m.T for m in (np.outer(np.eye(3)[i], np.eye(3)[j]) for i, j in ((0,1),(0,2),(1,2)))]
Yb = [f * t for t in T for f in (1, 1j)]; sg = []
for mu in (1, 1j, .3 - 2j): w = np.linalg.eigvalsh([[(mu * np.trace(a @ b)).real for b in Yb] for a in Yb]); sg.append((int((w > 1e-9).sum()), int((w < -1e-9).sum())))
def act(g, rep): return np.array([rep(g, b) for b in Yb])
Yv = np.array([np.concatenate([b.real.ravel(), b.imag.ravel()]) for b in Yb])
def matY(g): im = [g @ b - b @ g for b in Yb]; return np.linalg.lstsq(Yv.T, np.array([np.concatenate([m.real.ravel(), m.imag.ravel()]) for m in im]).T, rcond=None)[0]
gens = [matY(g) for g in G3] + [matY(1j * g) for g in G3]
I10 = np.eye(10); sym = null_space(np.vstack([np.kron(g.T, I10) + np.kron(I10, g.T) for g in gens] + [np.eye(100) - np.eye(100)[[10*j+i for i in range(10) for j in range(10)]]]))
n = np.array([1, 1j, 0]); Y = np.outer(n, n); sizes = [np.abs(rot([0, 0, 1j * s * e]) @ Y @ rot([0, 0, 1j * s * e]).T).max() for s in (1, -1) for e in (3,)]
report(5, set(sg) == {(5, 5)} and sym.shape[1] == 2 and min(sizes) < 3e-3, f"invariant quadratic forms on Y: {sym.shape[1]} (Re, Im of tr Y^2), signature {sg[0]}; a boost shrinks a null Y to {min(sizes):.1e}")

# 6 ---- which clocks come from a metric
pairs = [(0,1),(0,2),(0,3),(2,3),(3,1),(1,2)]
def qmet(g, E, B):                                              # F_{mu nu}F^{mu nu}/2 for the metric g
    F = np.zeros((4,4)); F[0,1:] = E; F[1:,0] = -E; F[1,2], F[2,3], F[3,1] = -B[2], -B[0], -B[1]; F[2,1], F[3,2], F[1,3] = B[2], B[0], B[1]
    gi = np.linalg.inv(g); return .5 * np.sum(F * (gi @ F @ gi.T))
h = np.diag([1., -1, -1, -1])
# exact family: g = -h on the timelike plane of (t, m), +h on its complement, moved by a Lorentz transformation
def lor(a, b):                                                  # vector and SO(3,C) images of the same element
    K4 = np.zeros((4,4)); K4[0,1:] = b; K4[1:,0] = b
    for c, g in zip(a, G3): K4[1:,1:] += c * g
    return expm(K4)
ok = True
for _ in range(20):
    a, b = rng.normal(size=(2,3)); Lm = lor(a, b); g0 = np.diag([-1., 1, -1, -1]); Li = np.linalg.inv(Lm); g = Li.T @ g0 @ Li
    for s in (1, -1):
        Oc = rot(a + s * 1j * b); X = Oc @ np.diag([1., -1, -1]) @ Oc.T
        E, B = rng.normal(size=(2,3)); r = abs(((B+1j*E) @ X @ (B+1j*E)).real - qmet(g, E, B))
        if r < 1e-6 * (1 + abs(qmet(g, E, B))): break
    else: ok = False
    ok &= np.allclose(X @ X, np.eye(3))
report(6, ok, "X with X^2 = 1, det X = 1, X != 1: q_X is F^2/2 of the metric that exchanges time with a length in a plane (20 random positions)")

# 7 ---- eliminating the heavy clock, second order in the field strengths squared
Sg, Pg, a_, b_ = sp.symbols('S P a b', real=True); z = sp.Matrix(sp.symbols('z1:4')); mu = sp.symbols('mu')
q = (z.T * z)[0]; Tt = z * z.T - q / 3 * sp.eye(3); Ys = -Tt / (2 * mu)
val = -(z.T * Ys * z)[0] / 2 - mu * (Ys * Ys).trace() / 2            # L = Re(val)
ok = sp.simplify(val - q**2 / (12 * mu)) == 0
qSP = -2*Sg + 2*sp.I*Pg; quad = sp.expand(sp.re(sp.expand((a_ + sp.I*b_) * qSP**2 / 12)))
R = sp.Matrix([[a_, b_], [b_, -a_]]); v = sp.Matrix([Sg, Pg]); ok &= sp.simplify(quad - (v.T * R * v)[0] / 3) == 0
report(7, ok, "the traceless part of the weights leaves Re(q^2/mu)/12 = (1/2)(S,P)(2/3)R(S,P)^T with R = [[a,b],[b,-a]], 1/mu = a+ib, trace zero")

# 8, 10 ---- light on a constant background of L(S,P)
def modes(L1, L2, E0, B0, k):                                   # speeds of plane waves; L1 = (L_S, L_P), L2 = Hessian
    k = k / np.linalg.norm(k); kx = np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]]); I = np.eye(3)
    # e = w a, b = k x a (phases dropped, sign convention b = k x e / w)
    Fe = L1[0]*I + L2[0][0]*np.outer(E0,E0) + L2[0][1]*(np.outer(E0,B0)+np.outer(B0,E0)) + L2[1][1]*np.outer(B0,B0)
    Fb = -L1[0]*I + L2[0][0]*np.outer(B0,B0) - L2[0][1]*(np.outer(E0,B0)+np.outer(B0,E0)) + L2[1][1]*np.outer(E0,E0)
    Fx = L1[1]*I + L2[0][0]*np.outer(E0,-B0) + L2[0][1]*(np.outer(E0,E0)-np.outer(B0,B0)) + L2[1][1]*np.outer(B0,E0)
    M2, M1, M0 = Fe, Fx @ kx + (Fx @ kx).T, kx.T @ Fb @ kx
    ws = np.linspace(-1.9, 1.9, 7); c = np.polyfit(ws, [np.linalg.det(w*w*M2 + w*M1 + M0) for w in ws], 6)
    return np.sort_complex(np.roots(c[:5]))                     # w^2 times a quartic
def derivs(L, S, P, d=1e-4):
    f = L; g = (f(S+d,P)-f(S-d,P))/(2*d), (f(S,P+d)-f(S,P-d))/(2*d)
    return g, [[(f(S+d,P)-2*f(S,P)+f(S-d,P))/d**2, (f(S+d,P+d)-f(S+d,P-d)-f(S-d,P+d)+f(S-d,P-d))/(4*d*d)]]*1 + [[(f(S+d,P+d)-f(S+d,P-d)-f(S-d,P+d)+f(S-d,P-d))/(4*d*d), (f(S,P+d)-2*f(S,P)+f(S,P-d))/d**2]]
ok = True; sup = 0
for _ in range(20):
    m = rng.normal(size=(2,2)); N = (m + m.T)/2; B0 = np.array([.02, 0, 0]); s0 = np.array([-.5*B0@B0, 0])
    r = modes(np.array([1, 0]) + N @ s0, N, np.zeros(3), B0, np.array([0,0,1.])); vpos = np.sort(r.real[r.real > 0]); lam = np.linalg.eigvalsh(N)[::-1]
    ok &= np.allclose((1 - vpos) / (B0 @ B0), lam / 2, atol=3e-3)
for _ in range(20):
    a, b = rng.normal(size=2); lam = np.linalg.eigvalsh(np.array([[a, b], [b, -a]]) * 2/3); sup += lam[0] < 0 < lam[1] and np.isclose(lam[1], 2/3*np.hypot(a, b))
report(8, ok and sup == 20, "across a weak B the two indices are n - 1 = lambda B^2/2 with lambda the eigenvalues of N; the frozen common weight always gives one mode faster than light")

# 9 ---- Born-Infeld, duality and ModMax as statements about the common weight
s, p, xr, xi, g = sp.symbols('s p x_r x_i gamma', real=True); Dl = sp.symbols('Delta', positive=True)
sD = (1 - p**2 - Dl**2) / 2; W = sD/Dl + p*p/Dl - (1 - Dl)
ok = sp.simplify(W - (((1/Dl - 1)**2 + (p/Dl)**2) / (2/Dl))) == 0
LBI = 1 - sp.sqrt(1 - 2*s - p**2); ok &= sp.simplify(sp.diff(LBI, s) - 1/sp.sqrt(1-2*s-p**2)) == 0 and sp.simplify(sp.diff(LBI, p) - p/sp.sqrt(1-2*s-p**2)) == 0
x = xr + sp.I*xi; kill = sp.expand(sp.I*(x**2 - 1)); chd = 1 + ((xr-1)**2 + xi**2)/(2*xr)
ok &= sp.simplify(sp.re(kill)*sp.diff(chd, xr) + sp.im(kill)*sp.diff(chd, xi)) == 0
Ev, Bv = sp.Matrix(sp.symbols('E1:4', real=True)), sp.Matrix(sp.symbols('B1:4', real=True))
D, H = xr*Ev + xi*Bv, xr*Bv - xi*Ev; Sx, Px = (Ev.dot(Ev)-Bv.dot(Bv))/2, Ev.dot(Bv)
ok &= sp.expand(D.dot(H) - Px - ((xr**2 - xi**2 - 1)*Px - 2*xr*xi*Sx)) == 0 and sp.expand(sp.re(kill) + 2*xr*xi) == 0 and sp.expand(sp.im(kill) - (xr**2 - xi**2 - 1)) == 0
th = sp.symbols('theta', real=True); r1, r2 = sp.cosh(g) + sp.sinh(g)*sp.cos(th), sp.sinh(g)*sp.sin(th)
ok &= sp.simplify((chd.subs({xr: r1, xi: r2}) - sp.cosh(g)).rewrite(sp.exp)) == 0
report(9, ok, "Born-Infeld: W = b^2 (cosh d(x,1) - 1); D.H = E.B iff W is constant on hyperbolic circles about 1; ModMax: d(x,1) = gamma")

# 10 ---- splitting of light: Born-Infeld none, ModMax one mode at c, Euler-Heisenberg both slower
ok = True; worst = 0; mm = 0; split = 9
for _ in range(12):
    E0, B0 = rng.normal(size=(2,3)) * .25; k = rng.normal(size=3); S0, P0 = (E0@E0 - B0@B0)/2, E0@B0
    r = modes(*derivs(lambda S, P: 1 - np.sqrt(1 - 2*S - P*P), S0, P0), E0, B0, k); r = np.sort(r.real); worst = max(worst, abs(r[1]-r[0]), abs(r[3]-r[2])); ok &= np.abs(r).max() <= 1 + 1e-4
    c, sh = np.cosh(.5), np.sinh(.5); r = modes(*derivs(lambda S, P: c*S + sh*np.hypot(S, P), S0, P0, 1e-5), E0, B0, k); mm = max(mm, np.abs(r - 1).min()); u = np.sort(r.real); split = min(split, max(u[1]-u[0], u[3]-u[2]))
report(10, ok and worst < 2e-2 and mm < 1e-3 and split > 1e-3, f"random strong backgrounds: Born-Infeld splitting below {worst:.0e} (double roots, numerical), never above c; ModMax has one mode at c (to {mm:.0e}) and splits")

# 11 ---- two-derivative terms for the traceless clock
boost4 = [np.zeros((4,4)) for _ in range(3)]
for i in range(3): boost4[i][0,i+1] = boost4[i][i+1,0] = 1
rot4 = [np.block([[np.zeros((1,1)), np.zeros((1,3))], [np.zeros((3,1)), g_]]) for g_ in G3]
best = None
for sign in (1, -1):
    v4 = rot4 + [sign * m for m in boost4]
    ij = [(i, j) for i in range(10) for j in range(i, 10)]; mn = [(i, j) for i in range(4) for j in range(i, 4)]
    def symrep(g, ix, d):
        out = np.zeros((len(ix), len(ix))); pos = {t: n_ for n_, t in enumerate(ix)}
        for c_, (i, j) in enumerate(ix):
            S_ = np.zeros((d, d)); S_[i, j] += .5; S_[j, i] += .5; R_ = -(g.T @ S_ + S_ @ g)
            for t, n_ in pos.items(): out[n_, c_] = R_[t] * (1 if t[0] == t[1] else 2)
        return out
    ops = [np.kron(symrep(a, ij, 10), np.eye(10)) + np.kron(np.eye(55), symrep(b, mn, 4)) for a, b in zip(gens, v4)]
    w = np.linalg.eigvalsh(sum(o.T @ o for o in ops)); best = int((w < 1e-9).sum()) if best is None else (best, int((w < 1e-9).sum()))
report(11, best == (2, 2), f"Lorentz-invariant two-derivative terms (dY dY): {best} for the two orientations, only Re(nu dY.dY), so five components of ten have the wrong sign")

# 12 ---- the Weyl tensor as a clock
eps = np.zeros((3,3,3))
for i, j, k in itertools.permutations(range(3)): eps[i,j,k] = np.linalg.det(np.eye(3)[[i,j,k]])
def weyl(Es, Bs):                                               # signature (+,-,-,-), all indices down
    C = np.zeros((4,)*4); r = range(3)
    for i, j in itertools.product(r, r): C[0,i+1,0,j+1] = C[i+1,0,j+1,0] = Es[i,j]; C[0,i+1,j+1,0] = C[i+1,0,0,j+1] = -Es[i,j]
    C[1:,1:,1:,1:] = -np.einsum('ijm,kln,mn->ijkl', eps, eps, Es)
    m = np.einsum('jkm,im->ijk', eps, Bs); C[0,1:,1:,1:] = m; C[1:,0,1:,1:] = -m; C[1:,1:,0,1:] = m.transpose(1,2,0); C[1:,1:,1:,0] = -m.transpose(1,2,0); return C
ok = True; signs = set()
for _ in range(10):
    Es, Bs = [(lambda a: (a + a.T)/2 - np.trace(a)/3*np.eye(3))(rng.normal(size=(3,3))) for _ in range(2)]; C = weyl(Es, Bs)
    ok &= np.allclose(np.einsum('abcd,ac->bd', C, h), 0) and np.allclose(C + C.transpose(0,2,3,1) + C.transpose(0,3,1,2), 0) and np.allclose(C, C.transpose(2,3,0,1))
    E, B = rng.normal(size=(2,3)); F = np.zeros((4,4)); F[0,1:] = E; F[1:,0] = -E; F[1:,1:] = -np.einsum('ijk,k->ij', eps, B); Fu = h @ F @ h
    val = np.einsum('abcd,ab,cd', C, Fu, Fu); z = B + 1j*E; signs |= {s for s in (1, -1) if np.isclose(val, -4 * (z @ (Es + s*1j*Bs) @ z).real)}
ok &= len(signs) == 1
lam, u = sp.symbols('lambda u', positive=True); xs = [1 + 8*lam*e*u for e in (-2, 1, 1)]
rad = xs[1]/xs[2]; tan = sp.series(sp.sqrt(xs[0]/xs[2]), u, 0, 2).removeO()
ok &= rad == 1 and sp.simplify(tan - (1 - 12*lam*u)) == 0 and sp.Rational(2, 720) * 12 == sp.Rational(1, 30)
report(12, ok, f"C F F = -4 Re(z^T Q z), Q = electric {'+' if 1 in signs else '-'} i magnetic part; Schwarzschild: no splitting along the radius, speed shifts -+12 lambda GM/r^3 across it; with the QED coefficient alpha/(30 pi)")

# 13 --- isotropic law: slow and fast light both fail; every k_F direction fails
ok = True
for al, be in ((1, .6), (1, 1.7), (.8, 1.1), (2, .5)):
    vc = np.sqrt(min(al/be, be/al)); X, K = (al+be)/2*np.eye(3), (be-al)/2*np.eye(3)
    for v, pos in ((vc - 1e-4, True), (vc + 1e-4, False)):
        O = rot(1j*np.arctanh(v)*np.array([.6, 0, .8])); ok &= (minE(X, K, O) > 0) == pos
neg = sum(min(minE(np.eye(3) + 1e-3*(Y - np.trace(Y)/3*np.eye(3)), 1e-3*Kq, O) for O in boosts) < 0 for Y, Kq in ((csym(), cher()) for _ in range(40)))
report(13, ok and neg == 40, f"isotropic law with light speed c': positive iff v^2 < min(c'^2, 1/c'^2); {neg} of 40 random k_F of size 1e-3 fail for some observer")

# 14-17 - no given observers: a law is a quadratic form G on two-forms; n = conormal of space, u = worldline direction
def EB(F): return np.array([F[0,1], F[0,2], F[0,3], -F[2,3], -F[3,1], -F[1,2]])
wedge = lambda a, b: np.outer(a, b) - np.outer(b, a)
def comp(v): return null_space(np.asarray(v, float)[None])                 # basis of the annihilator / of a complement of v
def alpha(n): return np.array([EB(wedge(n, a)) for a in comp(n).T])        # n ^ M*: comp(n) is a complement of n
def beta(u): c3 = comp(u); return np.array([EB(wedge(c3[:,i], c3[:,j])) for i, j in ((0,1),(1,2),(2,0))])
MG = lambda G, n: (lambda V: V @ G @ V.T)(alpha(n / np.linalg.norm(n)))
BG = lambda G, u: (lambda V: V @ G @ V.T)(beta(u / np.linalg.norm(u)))
inN = lambda G, n: np.linalg.eigvalsh(MG(G, n))[0] > 0
inU = lambda G, u: np.linalg.eigvalsh(BG(G, u))[-1] < 0
fres = lambda G, n: np.linalg.det(MG(G, n))
S0 = np.diag([1., 1, 1, -1, -1, -1]) / 2; AX = np.block([[Z, np.eye(3)], [np.eye(3), Z]]) / 2
def two(A):                                                                # action F -> A^T F A on (E, B)
    out = []
    for i in range(6):
        e = np.zeros(6); e[i] = 1; F = np.zeros((4,4)); F[0,1:] = e[:3]; F[1,2], F[2,3], F[3,1] = -e[5], -e[3], -e[4]; F = F - np.tril(F, -1)
        F = np.triu(F, 1) + np.zeros((4,4)); F[1,3] = e[4]; F = F - F.T; out.append(EB(A.T @ F @ A))
    return np.array(out).T
def law(eps): m = rng.normal(size=(6,6)); A = np.eye(4) + .35*rng.normal(size=(4,4)); T2 = two(A); return T2.T @ (S0 + .3*AX + eps*(m + m.T)/2) @ T2, A
def rich(eps):                                                             # reject laws whose cones are too narrow to sample
    while True:
        G, A = law(eps); v = rng.normal(size=(400,4))
        if sum(inN(G, n) for n in v) > 25 and sum(inU(G, u) for u in v) > 25: return G, A
laws = [rich(.12) for _ in range(12)]; ok = True; cnt = [0, 0]; rho = True
for G, A in laws:
    ns, us = rng.normal(size=(400,4)), rng.normal(size=(400,4)); Ns = [n for n in ns if inN(G, n)]; Us = [u for u in us if inU(G, u)]; cnt[0] += len(Ns); cnt[1] += len(Us)
    n0 = Ns[0] * 1.; sgn = [u * np.sign(u @ n0) for u in Us]; Np = [n * np.sign(n @ sgn[0]) for n in Ns]
    ok &= all(n @ u > 0 for n in Np for u in sgn)
    for _ in range(60): t = rng.random(); i, j = rng.integers(len(Np), size=2); k_, l_ = rng.integers(len(sgn), size=2); ok &= inN(G, t*Np[i] + (1-t)*Np[j]) and inU(G, t*sgn[k_] + (1-t)*sgn[l_])
    n, u = Np[1], sgn[1]; n = n/(n @ u); Pn = np.outer(u, n); F = wedge(*rng.normal(size=(2,4))) + wedge(*rng.normal(size=(2,4))); el = wedge(n, F.T @ u); el = el if np.allclose((F - el).T @ u, 0) else -el
    rho &= np.allclose((F - el) @ u, 0) and EB(el) @ G @ EB(el) - EB(F - el) @ G @ EB(F - el) > 0
report(14, ok and rho, f"12 random laws, no metric used: positive on n^M* ({cnt[0]} conormals), negative on L^2(ann u) ({cnt[1]} directions); both sets are +-convex cones and n(u) > 0 throughout")

def away(inside):                                                          # a direction outside the closed cone, so the line leaves it
    while True:
        d = rng.normal(size=4)
        if not inside(d): return d
ok = True; cor = 0
for G, A in laws:
    us = [u for u in rng.normal(size=(400,4)) if inU(G, u)]; ns = [n for n in rng.normal(size=(400,4)) if inN(G, n)]
    for _ in range(6):
        a, d = us[rng.integers(len(us))], away(lambda t: inU(G, t)); lo, hi = 0., 1.
        while inU(G, a + hi*d): hi *= 2
        for _ in range(60): mid = (lo+hi)/2; lo, hi = (mid, hi) if inU(G, a + mid*d) else (lo, mid)
        u = a + lo*d; u /= np.linalg.norm(u); V = beta(u); w, v = np.linalg.eigh(V @ G @ V.T); c3 = comp(u); Fk = sum(c*wedge(c3[:,i], c3[:,j]) for c, (i, j) in zip(v[:,-1], ((0,1),(1,2),(2,0))))
        U_, s_, _ = np.linalg.svd(Fk); p, q_ = U_[:,0], U_[:,1]; b0 = u
        f1, f2 = (EB(Fk) @ G @ EB(wedge(k, b0)) for k in (p, q_)); k = f2*p - f1*q_; ok &= abs(k @ u) < 1e-9 and abs(fres(G, k)) < 1e-6
        a, d = ns[rng.integers(len(ns))], away(lambda t: inN(G, t)); lo, hi = 0., 1.
        while inN(G, a + hi*d): hi *= 2
        for _ in range(60): mid = (lo+hi)/2; lo, hi = (mid, hi) if inN(G, a + mid*d) else (lo, mid)
        n = a + lo*d; w = np.linalg.eigvalsh(MG(G, n)); ok &= abs(w[0]) < 1e-9; cor += w[1] > 1e-3
report(15, ok and cor > 60, f"boundary of the worldline cone: each u meets a light covector k with k(u) = 0; boundary of the space cone: light covectors, not degenerate in {cor} of 72 cases")

ok = True
for _ in range(10):
    G, A = law(0.); gi = np.linalg.inv(np.linalg.inv(A) @ h @ np.linalg.inv(A).T); ginv_opts = [A @ h @ A.T, A.T @ h @ A, np.linalg.inv(A) @ h @ np.linalg.inv(A).T, np.linalg.inv(A).T @ h @ np.linalg.inv(A)]
    ns = rng.normal(size=(300,4)); hit = [all(inN(G, n) == (n @ q0 @ n > 0) for n in ns) for q0 in ginv_opts]; ok &= any(hit); q0 = ginv_opts[hit.index(True)] if any(hit) else h
    g0 = np.linalg.inv(q0); ok &= all(inU(G, u) == (u @ g0 @ u > 0) for u in rng.normal(size=(300,4)))
def onaxis(x, comp_): G = np.diag([*x, *[-t for t in x]])/2; f = (lambda s: inU(G, np.array([1,0,0,s]))) if comp_ == 'u' else (lambda s: inN(G, np.array([1,0,0,-s]))); g_ = np.linspace(0, 1, 100001); lo, hi = 0., 1.
for x in ((1, .5, 2), (3, 1, .7), (.4, 1.1, 5)):
    G = np.diag([*x, *[-t for t in x]])/2; r = min(x[0]/x[1], x[1]/x[0])**.5
    ok &= inU(G, np.array([1,0,0,r-1e-6])) and not inU(G, np.array([1,0,0,r+1e-6])) and inN(G, np.array([1,0,0,r-1e-6])) and not inN(G, np.array([1,0,0,r+1e-6]))
    us = rng.normal(size=(60000,4)); us[:,0] = 1; us[:,1:] *= .5; V = [u[3] for u in us[:6000] if inU(G, u)]; ok &= max(V) <= r + 1e-9
report(16, ok, "metric laws: the two cones are the timelike vectors and covectors, exactly dual; weights: along an axis v < r and slowness < r, while the dual cone allows slowness < 1/r")

ok = True; pat = {}
for sg_ in itertools.product((1, -1), repeat=3):
    x = np.array(sg_) * np.array([1.3, .8, 1.1]); G = np.diag([*x, *(-x)])/2
    axes = [mu for mu in range(4) if inN(G, np.eye(4)[mu]) and inU(G, np.eye(4)[mu])]; pat[sg_] = axes
    anyN = any(inN(G, n) for n in rng.normal(size=(1500,4))); ok &= (len(axes) == 1) == (np.prod(sg_) > 0) and anyN == (np.prod(sg_) > 0)
report(17, ok and sorted(a[0] for a in pat.values() if a) == [0, 1, 2, 3], f"signs of the weights: a positive frame exists iff x1 x2 x3 > 0; time axis {({''.join('+' if t > 0 else '-' for t in k): v[0] for k, v in pat.items() if v})}")

# 18 --- light never stands still for a positive worldline; the gap between the cones is birefringence
ok = True; gap = 0; dbl = 0
for G, A in laws + [rich(0.) for _ in range(6)]:
    us = [u for u in rng.normal(size=(400,4)) if inU(G, u)]; ns = [n for n in rng.normal(size=(400,4)) if inN(G, n)]
    for u in us[:20]:
        for _ in range(10): k = comp(u) @ rng.normal(size=3); w = np.linalg.eigvalsh(MG(G, k)); ok &= w[1] < 0 < w[2]      # signature (1,2), so k is not light
    split = []
    for _ in range(10):                                                  # n + s k, k(u) = 0: two crossings on each side
        n, u = ns[rng.integers(len(ns))], us[rng.integers(len(us))]; k = comp(u) @ rng.normal(size=3); k /= np.linalg.norm(k); n = n/np.linalg.norm(n)
        s_ = np.linspace(-3, 3, 5); V = np.array([[np.linalg.det((lambda W: W @ G @ W.T)(np.array([EB(wedge(n + s*k, a)) for a in [k, *q3]]))) for s in s_] for q3 in [[x_ for x_ in (np.linalg.svd(np.array([n, k]))[2][2:])]]])[0]
        ro = np.roots(np.polyfit(s_, V, 4)); pos_, neg_ = sorted(ro.real[ro.real > 0]), sorted(ro.real[ro.real < 0]); ok &= np.abs(ro.imag).max() < 2e-4 and len(pos_) == 2 == len(neg_); split.append((pos_[1] - pos_[0]) / pos_[1])
    if max(split) > 1e-2: gap += 1
    if max(split) < 1e-3: dbl += 1
report(18, ok and gap == 12 and dbl == 6, f"for u in U and k(u) = 0 the form on k^M* has signature (1,2), so k is not light; 2 + 2 real crossings on every line; {gap} generic laws split, {dbl} metric laws have double roots")

# 19 --- semi-invariants of the triangular group A N of the Lorentz cone on the 21 coefficients
gen = lambda i, j: sum(s*np.outer(np.eye(4)[a], np.eye(4)[b]) for s, a, b in ((1, i, j), (1 if i == 0 else -1, j, i)))
Aa, N1, N2 = gen(0,3), gen(0,1) + gen(1,3), gen(0,2) + gen(2,3)
if np.abs(N1 @ N1 @ N1).max() > 1e-12: N1, N2 = gen(0,1) - gen(1,3), gen(0,2) - gen(2,3)
def two1(a): return np.array([EB(a.T @ F + F @ a) for F in Fb]).T
Fb = []
for e in np.eye(6):
    F = np.zeros((4,4)); F[0,1:] = e[:3]; F[1,2], F[2,3], F[3,1] = -e[5], -e[3], -e[4]; Fb.append(F - F.T)
sb = [(lambda E: E + E.T)(np.outer(np.eye(6)[i], np.eye(6)[j])) for i in range(6) for j in range(i, 6)]
def rep(a): R = two1(a); return np.array([(R.T @ S + S @ R)[np.triu_indices(6)] for S in sb]).T
BB = np.array([S[np.triu_indices(6)] for S in sb]).T; Rn = [np.linalg.solve(BB, rep(a)) for a in (N1, N2)]; Ra = np.linalg.solve(BB, rep(Aa))
inv = null_space(np.vstack(Rn)); wt = np.linalg.lstsq(inv, Ra @ inv, rcond=None)[0]; ev, ec = np.linalg.eig(wt); wts = np.round(ev.real, 6)
top = [sum(c*S for c, S in zip(inv @ ec[:,i].real, sb)) for i in range(len(ev)) if abs(ev[i]) > .5]
rk = max(np.linalg.matrix_rank(sum(rng.normal()*T_ for T_ in top), tol=1e-8) for _ in range(20))
z0 = [sum(c*S for c, S in zip(inv @ ec[:,i].real, sb)) for i in range(len(ev)) if abs(ev[i]) < .5]
isM = np.linalg.matrix_rank(np.array([z.ravel() for z in z0] + [S0.ravel(), AX.ravel()]), tol=1e-8)
report(19, np.abs(N1 @ N1 @ N1).max() < 1e-12 and inv.shape[1] == 5 and sorted(np.abs(wts)) == [0, 0, 2, 2, 2] and rk == 2 and isM == 2, f"N-invariant laws: {inv.shape[1]}, boost weights {sorted(np.abs(wts).tolist())}; weight 0 is Maxwell and axion, weight 2 has rank {rk} < 6")

aQED = 1.32e-24; k = 1.0  # T^-2, Delta n = 3 A_e B^2
print(f"numbers: PVLAS |Delta n| < {12+2*17}e-23 at 2.5 T, so |a| < {1.5*46e-23/6.25:.2e} T^-2 and |a|^(-1/2) > {(1.5*46e-23/6.25)**-.5:.1e} T; QED Delta n/B^2 = {3*aQED:.2e} T^-2")
print("ALL PASS" if ok_all else "SOME FAIL"); sys.exit(not ok_all)
