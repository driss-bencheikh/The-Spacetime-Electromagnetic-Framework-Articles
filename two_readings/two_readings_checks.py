#!/usr/bin/env python3
"""Independent checks for "Displacements and Electromagnetic Fields in Signature (3,3)".

The statements are proved in the paper; this script tests them in explicit matrices without using the proofs.
S = M + M* has the basis (b_0..b_3, c^0..c^3).  Prints one PASS/FAIL line per check; exit status 0 only if all pass.
    python3 two_readings_checks.py        (Python 3, numpy, scipy, sympy, mpmath)

 1  classification: types, commutants, invariant planes, signatures, determinants of the normalisers
 2  equivariant maps V_D -> V_F on Sym^1, Sym^2, Lambda^2; polynomial maps V_F -> U of degree 1 to 4; V_D -> M_F
 3  stabilisers of non-null and null fields; the map k_F
 4  Clifford action: F^2 = -(E.B), relations, equivariance under sl(4,R)
 5  Lorentz force
 6  octants: sign triples, planes, metrics; hyperplane formula
 7  clocks: J_x^2, the time axis of every sign pattern, speeds
 8  the two actions on S: representations, boosts, modules, common form
 9  exchange identities on arbitrary functions, rho' = 0 and rho' = r
10  potential, field, current
11  loop and light-like limits with rates
12  moving charge: F = R^w, eigen-relation, invariants, far field
13  duality rotation
14  maps V_F -> V_D: Sym^2 V_F -> V_D, invariance of q, the section s; stabilisers of single displacements
15  eight restrictions: only the terms E_i B_i are missing; closure of the completed operator J
16  the force map on the places of Section 5, its equivariance, and the failure of the direct Clifford product
17  composition of the operators, pure gauge, complex structure for rho' = 0, module decompositions
"""
import sys, itertools as it
import numpy as np, sympy as sp, mpmath as mp
from scipy.linalg import expm

FAILED = []
def report(n, ok, text):
    print(f"{'PASS' if ok else 'FAIL'} {n:>2}: {text}", flush=True)
    if not ok: FAILED.append(n)

CYC = [(1, 2, 3), (2, 3, 1), (3, 1, 2)]
eps = lambda *a: int(sp.LeviCivita(*a))
rng = np.random.default_rng(7)

# ---------- numerical representation theory ----------
def U(i, j, n=4): m = np.zeros((n, n)); m[i, j] = 1.; return m
pau = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]).astype(complex)]
real = lambda A: np.block([[A.real, -A.imag], [A.imag, A.real]])
spin = [real(-.5j * p) for p in pau] + [real(.5 * p) for p in pau]                      # rotations, boosts on C^2 = R^4
vect = [U(3, 2) - U(2, 3), U(1, 3) - U(3, 1), U(2, 1) - U(1, 2)] + [U(0, k) + U(k, 0) for k in (1, 2, 3)]
def isrep(R):
    L, K = R[:3], R[3:]; br = lambda a, b: a @ b - b @ a
    return all(np.allclose(br(L[i], L[j]), L[k]) and np.allclose(br(L[i], K[j]), K[k]) and np.allclose(br(K[i], K[j]), -L[k]) for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)))
pairs = list(it.combinations(range(4), 2))
def lam2dual(A):
    M = np.zeros((6, 6))
    for b, (i, j) in enumerate(pairs):
        W = U(i, j) - U(j, i); X = -(A.T @ W + W @ A)
        for a, (k, l) in enumerate(pairs): M[a, b] = X[k, l]
    return M
eta = np.zeros((6, 6))
for a, p in enumerate(pairs):
    for b, q in enumerate(pairs):
        if len(set(p + q)) == 4: eta[a, b] = np.linalg.det(np.eye(4)[list(p + q)])
def null(M):
    u, s, v = np.linalg.svd(M); return v[np.sum(s > 1e-9):]
def hom(A, B):                                      # dim {T : T a = b T}
    n, m = A[0].shape[0], B[0].shape[0]
    return n * m - np.linalg.matrix_rank(np.vstack([np.kron(np.eye(n), b) - np.kron(a.T, np.eye(m)) for a, b in zip(A, B)]), tol=1e-9)
VD, VF = [lam2dual(A) for A in spin], [lam2dual(A) for A in vect]
sig = lambda G: (int(np.sum(np.linalg.eigvalsh(G) > 1e-9)), int(np.sum(np.linalg.eigvalsh(G) < -1e-9)))

ok = isrep(spin) and isrep(vect) and all(np.allclose(X.T @ eta + eta @ X, 0) for X in VD + VF) and sig(eta) == (3, 3)
P = null(np.vstack(VD)); Ep = null(P @ eta)
ok &= len(P) == 2 and len(null(np.vstack(VF))) == 0 and hom(VF, VF) == 2 and hom(spin, spin) == 2 and hom(vect, vect) == 1
s1 = (sig(P @ eta @ P.T), sig(Ep @ eta @ Ep.T)); ok &= s1 in (((2, 0), (1, 3)), ((0, 2), (3, 1)))
g = np.diag([-1., 1, 1, 1]); D2 = [lam2dual(g @ A @ np.linalg.inv(g)) for A in spin]       # conjugate by det -1
P2 = null(np.vstack(D2)); E2 = null(P2 @ eta); s2 = (sig(P2 @ eta @ P2.T), sig(E2 @ eta @ E2.T))
ok &= s2 == tuple(x[::-1] for x in s1)
def solve_auto(R, S):                               # T R = S T, one-parameter families
    N = null(np.vstack([np.kron(np.eye(4), b) - np.kron(a.T, np.eye(4)) for a, b in zip(R, S)])); return [v.reshape(4, 4).T for v in N]
flip = [1, 1, 1, -1, -1, -1]
lin = solve_auto(spin, spin); par = solve_auto(spin, [f * x for f, x in zip(flip, spin)])
C = np.diag([1., 1, -1, -1]); conj = [C @ x @ C for x in spin]; anti = solve_auto(spin, conj)
dets = [np.linalg.det(sum(c * T for c, T in zip(rng.normal(size=len(F)), F))) for F in (lin, par, anti) for _ in range(20)]
span = np.array([x.ravel() for x in spin]); ok &= np.linalg.matrix_rank(np.vstack([span] + [c.ravel() for c in conj]), tol=1e-9) == 6
ok &= min(dets) > 0 and len(lin) == len(par) == len(anti) == 2   # complex linear and antilinear maps
R_ = np.diag([1., -1, -1, -1]); ok &= all(np.linalg.matrix_rank(np.vstack([[x.ravel() for x in vect], (R_ @ y @ R_).ravel()]), tol=1e-9) == 6 for y in vect)
cen = lambda V: sum(1 for _ in null(np.vstack([np.array([(X @ Z - Z @ X).ravel() for Z in SO]).T for X in V])))
SO = [lam2dual(X) for X in ([U(i, j) for i in range(4) for j in range(4) if i != j] + [np.diag(d) for d in ([1., -1, 0, 0], [0, 1., -1, 0], [0, 0, 1., -1])])]
ok &= cen(VD) == 1 and cen(VF) == 0
report(1, ok, f"M spinor: V = U + P with (sig P, sig U) = {s1}, after det -1 {s2}; M vector: V irreducible, commutant C; normaliser determinants; centralisers so(2) and 0")

def sympow(A, d):
    n = A.shape[0]; mon = list(it.combinations_with_replacement(range(n), d)); ix = {m: i for i, m in enumerate(mon)}; M = np.zeros((len(mon),) * 2)
    for c, m in enumerate(mon):                     # derivation on the symmetric algebra
        for p in range(d):
            for r in range(n):
                if A[r, m[p]]: M[ix[tuple(sorted(m[:p] + (r,) + m[p + 1:]))], c] += A[r, m[p]]
    return M
def ext2(A):
    n = A.shape[0]; pr = list(it.combinations(range(n), 2)); ix = {m: i for i, m in enumerate(pr)}; M = np.zeros((len(pr),) * 2)
    for c, (i, j) in enumerate(pr):
        for r in range(n):
            for a, b, w in ((r, j, A[r, i]), (i, r, A[r, j])):
                if w and a != b: M[ix[(min(a, b), max(a, b))], c] += w * (1 if a < b else -1)
    return M
d1 = (hom(VD, VF), hom([sympow(A, 2) for A in VD], VF), hom([ext2(A) for A in VD], VF), hom(VD, vect), hom(vect, spin))
def hom_sparse(A, B):                               # weight-free check by the normal equations
    n, m = A[0].shape[0], B[0].shape[0]; N = np.zeros((n * m,) * 2)
    for a, b in zip(A, B): Q = np.kron(np.eye(n), b) - np.kron(a.T, np.eye(m)); N += Q.T @ Q
    return int(np.sum(np.linalg.eigvalsh(N) < 1e-8))
back = tuple(hom_sparse([sympow(A, d) for A in VF], vect) for d in (1, 2, 3, 4))
report(2, d1 == (0, 0, 2, 1, 0) and back == (0, 0, 0, 0), f"dim Hom(V_D,V_F), (Sym^2 V_D,V_F), (Lambda^2 V_D,V_F), (V_D,M_F), (M_F,M_D) = {tuple(map(int, d1))}; V_F -> U in degrees 1..4: {back}")

def two(E, B):                                      # component vector of F in the basis `pairs`
    F = np.zeros((4, 4))
    for k in range(3):
        F[0, k + 1] = E[k]; F[k + 1, 0] = -E[k]
        for j in range(3): F[j + 1, k + 1] = -sum(eps(j, k, i) * B[i] for i in range(3))
    return np.array([F[p] for p in pairs])
def fixedvec(E, B):
    f = two(E, B); st = null(np.array([X @ f for X in VF]).T); return len(st), null(np.vstack([sum(c * X for c, X in zip(w, vect)) for w in st]))
kF = lambda E, B: np.concatenate([[np.linalg.norm(E)], np.cross(E, B) / np.linalg.norm(E)])
ok = True
for _ in range(5): n, fv = fixedvec(rng.normal(size=3), rng.normal(size=3)); ok &= n == 2 and len(fv) == 0
n, fv = fixedvec([1., 0, 0], [0, 1., 0]); ok &= n == 2 and len(fv) == 1 and np.allclose(fv[0] / fv[0][0], kF([1., 0, 0], [0, 1., 0]))
def EB(f): F = dict(zip(pairs, f)); return np.array([F[0, 1], F[0, 2], F[0, 3]]), -np.array([F[2, 3], -F[1, 3], F[1, 2]])
for _ in range(5):
    w = rng.normal(size=6); La = expm(sum(c * X for c, X in zip(w, vect))); Lf = expm(sum(c * X for c, X in zip(w, VF)))
    E_, B_ = EB(Lf @ two([1., 0, 0], [0, 1., 0])); ok &= np.allclose(La @ [1, 0, 0, 1], kF(E_, B_)) and abs(E_ @ B_) < 1e-9
report(3, ok, "generic field: 2-dim stabiliser without fixed vectors; null field: 2-dim stabiliser fixing the line of k_F; k_F equivariant under random Lorentz maps")

# ---------- exact 8x8 realisation ----------
B = sp.symbols('B1:4', real=True); E = sp.symbols('E1:4', real=True); z8 = sp.zeros(8, 1); Z8 = sp.zeros(8); I8 = sp.eye(8); h = sp.diag(1, -1, -1, -1)
def Fm(E, B):
    F = sp.zeros(4)
    for k in range(3):
        F[0, k + 1] = E[k]; F[k + 1, 0] = -E[k]
        for j in range(3): F[j + 1, k + 1] = -sum(eps(j, k, i) * B[i] for i in range(3))
    return F
def Fd(E, B):                                       # epsilon^{nu mu a b} F_ab / 2 with F~^{0k} = B_k
    F = Fm(E, B); return sp.Matrix(4, 4, lambda n, m: -sum(eps(n, m, a, b) * F[a, b] for a in range(4) for b in range(4)) / 2)
def hat(E, B): return sp.Matrix(sp.BlockMatrix([[sp.zeros(4), Fd(E, B).T], [Fm(E, B).T, sp.zeros(4)]]))
bas = [sp.Matrix([int(i == j) for i in range(8)]) for j in range(8)]; b, c = bas[:4], bas[4:]
zero = lambda M: all(sp.simplify(v) == 0 for v in M)
unit = lambda k: [int(i == k) for i in range(3)]; O = [0, 0, 0]
ap = [None] + [hat(unit(k), O) for k in range(3)]; am = [None] + [-hat(O, unit(k)) for k in range(3)]
e = [None] + [ap[k] + am[k] for k in (1, 2, 3)] + [ap[k] - am[k] for k in (1, 2, 3)]
X = hat(E, B); EdB = sum(E[i] * B[i] for i in range(3))
ok = Fd(E, B)[0, 1:] == sp.Matrix([B]) and all(Fd(E, B)[j, k] == -sum(eps(j, k, i) * E[i - 1] for i in (1, 2, 3)) for j in (1, 2, 3) for k in (1, 2, 3)) and zero(X * X + EdB * I8)
ok &= all(e[p] * e[q] + e[q] * e[p] == (2 * (1 if p <= 3 else -1) if p == q else 0) * I8 for p in range(1, 7) for q in range(1, 7))
for i in range(4):
    for j in range(4):
        A = sp.zeros(4); A[i, j] = 1
        if i == j: A[0, 0] -= 1
        if i == j == 0: continue
        S = sp.diag(A, -A.T); G = -(A.T * Fm(E, B) + Fm(E, B) * A)
        ok &= zero(S * X - X * S - hat([G[0, k] for k in (1, 2, 3)], [-G[2, 3], -G[3, 1], -G[1, 2]]))
report(4, ok, "F^2 = -(E.B) 1; e_1..e_6 generate Cl(3,3); equivariance under all 15 generators of sl(4,R)")

u = sp.symbols('u0:4', real=True); Xu = X * sum((u[m] * b[m] for m in range(4)), z8)
low = -h * sp.Matrix(Xu[4:]); Ev, Bv, v = sp.Matrix(E), sp.Matrix(B), sp.Matrix(u[1:])
ok = zero(low - sp.Matrix([Ev.dot(v)] + list(u[0] * Ev + v.cross(Bv)))) and zero(X * b[0] - sum((E[k] * c[k + 1] for k in range(3)), z8)) and zero(X * c[0] - sum((B[k] * b[k + 1] for k in range(3)), z8))
report(5, ok, "-h^(-1)(F u) = (E.u, u0 E + u x B); F b_0 = E.c, F c^0 = B.b")

pole = [None] + [e[i] * e[i + 3] for i in (1, 2, 3)]; ok = all(p.is_diagonal() for p in pole[1:])
trip = [tuple(pole[i][m, m] for i in (1, 2, 3)) for m in range(8)]
want = [(1, 1, 1)] + [tuple(1 if i == k else -1 for i in range(3)) for k in range(3)]; ok &= trip == want + [tuple(-t for t in w) for w in want]
q0 = sum(x**2 for x in B) - sum(x**2 for x in E)
for m in range(8):
    sol = sp.solve(list(X * bas[m]), list(B) + list(E), dict=True)[0]
    ok &= set(sol) == {E[i] if trip[m][i] == 1 else B[i] for i in range(3)} and sp.expand(q0.subs(sol) - sum(trip[m][i] * (B[i] if trip[m][i] == 1 else E[i])**2 for i in range(3))) == 0
y = sp.symbols('y0:4', real=True); w = sp.symbols('w0:4', real=True); yl, wl = h * sp.Matrix(y), h * sp.Matrix(w)
dot = lambda p, r: p[0] * r[0] - sum(p[i] * r[i] for i in (1, 2, 3))
W = yl * wl.T - wl * yl.T; We, Wb = [W[0, k] for k in (1, 2, 3)], [-W[2, 3], -W[3, 1], -W[1, 2]]
gram = dot(y, y) * dot(w, w) - dot(y, w)**2; qf = lambda e_, b_: sum(x**2 for x in b_) - sum(x**2 for x in e_)
yv, yc = sum((y[m] * b[m] for m in range(4)), z8), sum((yl[m] * c[m] for m in range(4)), z8)
sE, sB = [-x for x in Wb], We
ok &= sp.expand(qf(We, Wb) - gram) == 0 and zero(hat(We, Wb) * yc) and zero(hat(sE, sB) * yv) and sp.expand(qf(sE, sB) + gram) == 0
report(6, ok, "triples of b_mu and c^mu; octant planes; metric diag(sigma); (1/2)F^2 = +-(a^2 w^2 - (a.w)^2) on N_psi")

x = sp.symbols('x1:4', real=True); vF = sp.Matrix(list(E) + list(B)); qx = sum(x[i] * (B[i]**2 - E[i]**2) for i in range(3))
Eta = -sp.Matrix(sp.BlockMatrix([[sp.zeros(3), sp.eye(3)], [sp.eye(3), sp.zeros(3)]])) / 2; J = Eta.inv() * sp.diag(*[-t for t in x], *x)
ok = sp.expand((vF.T * Eta * vF)[0] + EdB) == 0 and zero(J * J + 4 * sp.diag(*[t**2 for t in list(x) * 2]))
for s in it.product((1, -1), repeat=3):
    pr = s[0] * s[1] * s[2]; a = trip.index(tuple(pr * t for t in s)); H = sp.diag(*[1 if m == a else -1 for m in range(4)]); F = Fm(E, B); ok &= a < 4
    ok &= sp.expand(pr * sum(F[m, n]**2 * H[m, m] * H[n, n] for m in range(4) for n in range(m + 1, 4)) - sum(s[i] * (B[i]**2 - E[i]**2) for i in range(3))) == 0
kk, om = sp.symbols('k omega', positive=True)
for i, j, l in CYC:
    n = sp.zeros(3, 1); n[i - 1] = kk; Kx = sp.Matrix([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]]); A = sp.diag(*x)
    ok &= sp.expand((om**2 * A + Kx * A * Kx).det() - om**2 * x[i - 1] * (om**2 * x[j - 1] - kk**2 * x[l - 1]) * (om**2 * x[l - 1] - kk**2 * x[j - 1])) == 0
report(7, ok, "J_x^2 proportional to -diag(x_i^2); time axis of all eight sign patterns; speeds^2 x_l/x_j and x_j/x_l")

w6 = e[1] * e[2] * e[3] * e[4] * e[5] * e[6]; br = lambda p, q: p * q - q * p
lL = [None] + [-e[i] * e[j] / 2 for k, i, j in CYC]; lK = [None] + [-e[k] / 2 for k in (1, 2, 3)]
rL = [None] + [e[i + 3] * e[j + 3] / 2 for k, i, j in CYC]; rK = [None] + [-e[k + 3] * w6 / 2 for k in (1, 2, 3)]
def rep(L, K): return all(br(L[i], L[j]) == L[k] and br(L[i], K[j]) == K[k] and br(K[i], K[j]) == -L[k] and br(L[i], K[i]) == Z8 for i, j, k in CYC)
ok = rep(lL, lK) and rep(rL, rK) and all(br(p, q) == Z8 for p in lL[1:] + lK[1:] for q in rL[1:] + rK[1:])
L = [None] + [lL[k] + rL[k] for k in (1, 2, 3)]; Pk = [None] + [rK[k] - lK[k] for k in (1, 2, 3)]; Qk = [None] + [rK[k] + lK[k] for k in (1, 2, 3)]
ok &= rep(L, Pk) and rep(L, Qk) and all(Pk[k] == e[k] * (I8 + pole[i] * pole[j]) / 2 and Qk[k] == -e[k] * (I8 - pole[i] * pole[j]) / 2 for k, i, j in CYC)
place = lambda E, B: sum((E[k] * c[k + 1] - B[k] * b[k + 1] for k in range(3)), z8)
for k in (1, 2, 3):
    ok &= Pk[k] * b[0] == c[k] and Pk[k] * c[k] == b[0] and Pk[k] * c[0] == -b[k] and Pk[k] * b[k] == -c[0] and all(Pk[k] * p[l] == z8 for p in (b, c) for l in (1, 2, 3) if l != k)
    n = sp.Matrix(unit(k - 1)); ok &= Qk[k] * b[0] == z8 and Qk[k] * c[0] == z8 and zero(Qk[k] * place(E, B) - place(n.cross(Bv), -n.cross(Ev))) and zero(L[k] * place(E, B) - place(n.cross(Ev), n.cross(Bv)))
Pi = sp.diag(1, 1, 1, 1, -1, -1, -1, -1); ok &= all((R.T * Pi + Pi * R) == Z8 for R in L[1:] + Pk[1:] + Qk[1:])
ok &= sp.expand((place(E, B).T * Pi * place(E, B))[0] - q0) == 0
report(8, ok, "lambda, r commute; boosts e_k(1 +- omega_i omega_j)/2; two four-vectors, field module with dE = n x B, dB = -n x E; Pi invariant under both")

t, x1, x2, x3 = sp.symbols('t x1:4', real=True); xx = [None, x1, x2, x3]
psi = sp.Matrix([sp.Function(f'p{i}')(t, x1, x2, x3) for i in range(8)])
Dop = lambda p: sum((e[i] * p.diff(xx[i]) for i in (1, 2, 3)), z8); op = lambda p, s: p.diff(t) + s * Dop(p)
Mk = lambda p, k: t * p.diff(xx[k]) + xx[k] * p.diff(t); z = lambda M: M.applyfunc(sp.expand) == z8; ok = True
Nk = lambda p, k: xx[CYC[k - 1][2]] * p.diff(xx[CYC[k - 1][1]]) - xx[CYC[k - 1][1]] * p.diff(xx[CYC[k - 1][2]])
for k in (1, 2, 3):
    for RK, RL in ((Z8, Z8), (rK[k], rL[k])):
        ok &= z(op(Mk(psi, k) + (RK - lK[k]) * psi, -1) - Mk(op(psi, -1), k) - (RK + lK[k]) * op(psi, -1))
        ok &= z(op(Mk(psi, k) + (RK + lK[k]) * psi, 1) - Mk(op(psi, 1), k) - (RK - lK[k]) * op(psi, 1))
        ok &= all(z(op(Nk(psi, k) + (lL[k] + RL) * psi, s) - Nk(op(psi, s), k) - (lL[k] + RL) * op(psi, s)) for s in (1, -1))
report(9, ok, "(d_t - D) displacement -> field and (d_t + D) field -> displacement on arbitrary functions; massless Dirac case")

fn = lambda n: sp.Function(n)(t, x1, x2, x3); ph, A = fn('phi'), [fn(f'A{i}') for i in (1, 2, 3)]; Ef, Bf = [fn(f'e{i}') for i in (1, 2, 3)], [fn(f'm{i}') for i in (1, 2, 3)]
curl = lambda V: [V[(i + 2) % 3].diff(xx[(i + 1) % 3 + 1]) - V[(i + 1) % 3].diff(xx[(i + 2) % 3 + 1]) for i in range(3)]; div = lambda V: sum(V[i].diff(xx[i + 1]) for i in range(3))
pot = ph * b[0] - sum((A[i] * c[i + 1] for i in range(3)), z8)
ok = z(op(pot, -1) - (ph.diff(t) + div(A)) * b[0] - place([-A[i].diff(t) - ph.diff(xx[i + 1]) for i in range(3)], curl(A)))
rhs = div(Ef) * b[0] + div(Bf) * c[0] - sum(((curl(Bf)[i] - Ef[i].diff(t)) * c[i + 1] + (Bf[i].diff(t) + curl(Ef)[i]) * b[i + 1] for i in range(3)), z8)
ok &= z(op(place(Ef, Bf), 1) - rhs)
report(10, ok, "(d_t - D)(phi b_0 - A.c) = Lorenz + field; (d_t + D) field = rho b_0 - J.c with the homogeneous equations")

# ---------- limits ----------
ok = True; Af = lambda p: np.array([np.sin(p[1] + 2 * p[2]), p[0] * p[3], np.cos(p[0]) * p[1], p[1] * p[2]**2 + p[0]**2])
p0 = np.array([.3, -.2, .5, .1]); y1, y2 = rng.normal(size=4), rng.normal(size=4); gl = np.polynomial.legendre.leggauss(20)
seg = lambda p, d: sum(w_ / 2 * Af(p + (t_ + 1) / 2 * d) @ d for t_, w_ in zip(*gl))
loop = lambda s: (seg(p0, s * y1) + seg(p0 + s * y1, s * y2) - seg(p0 + s * y2, s * y1) - seg(p0, s * y2)) / s**2
dA = np.array([(Af(p0 + 1e-6 * d) - Af(p0 - 1e-6 * d)) / 2e-6 for d in np.eye(4)]); val = y1 @ (dA - dA.T) @ y2
er = [abs(loop(s) - val) for s in (1e-2, 5e-3)]; ok &= abs(er[0] / er[1] - 2) < .1
E0, B0 = rng.normal(size=3), rng.normal(size=3); f0 = two(E0, B0); k4 = np.array([1., 0, 0, 1]); err = []
for s in (6., 8., 14.):
    Y = np.exp(-s) * expm(s * vect[5]) @ y1; Ff = np.exp(-s) * expm(s * VF[5]) @ f0; err.append((np.linalg.norm(Y - (y1[0] + y1[3]) / 2 * k4), Ff))
ok &= abs(np.log(err[0][0] / err[1][0]) / 2 - 1) < 1e-2
lim = err[2][1]; ok &= abs(np.log(np.linalg.norm(err[0][1] - lim) / np.linalg.norm(err[1][1] - lim)) / 2 - 1) < 1e-2
El, Bl = EB(lim); kl = kF(El, Bl); ok &= abs(El @ Bl) < 1e-10 and abs(El @ El - Bl @ Bl) < 1e-10 and np.allclose(kl / kl[0], k4, atol=1e-5)
report(11, ok, "loop error O(eps); light-like limits O(e^-s) for both readings, limit field null with k_F along k")

mp.mp.dps = 40
traj = lambda s: [mp.mpf('0.3') * mp.sin(s), mp.mpf('0.2') * mp.cos(2 * s), mp.mpf('0.1') * s + mp.mpf('0.05') * mp.sin(3 * s)]
def kin(s):
    ve = [mp.diff(lambda r: traj(r)[i], s) for i in range(3)]; ga = 1 / mp.sqrt(1 - sum(p**2 for p in ve)); return [ga] + [ga * p for p in ve]
lw = lambda p: [p[0], -p[1], -p[2], -p[3]]; fac = 1 / (4 * mp.pi)
def data(Q):
    s = mp.findroot(lambda s: Q[0] - s - mp.sqrt(sum((Q[i + 1] - traj(s)[i])**2 for i in range(3))), Q[0] - mp.sqrt(sum(p**2 for p in Q[1:])))
    uu = kin(s); ac = [uu[0] * mp.diff(lambda r: kin(r)[m], s) for m in range(4)]; R = [Q[0] - s] + [Q[i + 1] - traj(s)[i] for i in range(3)]
    rho = dot(uu, R); return R, [fac / rho**2 * (ac[m] - uu[m] * (dot(ac, R) - 1) / rho) for m in range(4)], rho, uu
def potl(Q): R, _, rho, uu = data(Q); return [fac * p / rho for p in lw(uu)]
Q0 = [mp.mpf('0.7'), mp.mpf(2), mp.mpf('-1.5'), mp.mpf('1.2')]; hh = mp.mpf(10)**-8
def dpot(m): p, r = list(Q0), list(Q0); p[m] += hh; r[m] -= hh; return [(a - d) / (2 * hh) for a, d in zip(potl(p), potl(r))]
gr = [dpot(m) for m in range(4)]; wedge = lambda R, W: [[lw(R)[m] * lw(W)[n] - lw(R)[n] * lw(W)[m] for n in range(4)] for m in range(4)]
R, Wv, rho, uu = data(Q0); Fw = wedge(R, Wv); eb = lambda F: ([F[0][k] for k in (1, 2, 3)], [-F[2][3], -F[3][1], -F[1][2]])
ok = max(abs(gr[m][n] - gr[n][m] - Fw[m][n]) for m in range(4) for n in range(4)) < 1e-12
ok &= max(abs(sum(R[n] * Fw[n][m] for n in range(4)) + fac / rho**2 * lw(R)[m]) for m in range(4)) < 1e-30
En, Bn = eb(Fw); sq = lambda p: sum(a**2 for a in p); ok &= abs(sum(a * d for a, d in zip(En, Bn))) < 1e-30 and abs(sq(En) - sq(Bn) - (fac / rho**2)**2) < 1e-30
Rh = hat([sp.Float(str(a), 40) for a in En], [sp.Float(str(a), 40) for a in Bn]) * sp.Matrix([0] * 4 + [sp.Float(str(a), 40) for a in lw(R)]); ok &= max(abs(a) for a in Rh) < 1e-30
def far(r):
    s0 = mp.mpf('0.4'); nn = [mp.mpf(2) / 3, mp.mpf(1) / 3, mp.mpf(2) / 3]; p = traj(s0); R, W, _, _ = data([s0 + r] + [p[i] + r * nn[i] for i in range(3)]); a, d = eb(wedge(R, W)); return (sq(a) - sq(d)) / (sq(a) + sq(d)) * r**2
ok &= abs(far(mp.mpf(10)**4) / far(mp.mpf(10)**3) - 1) < 1e-2
report(12, ok, "dA = R^w; F R = -(e/4 pi rho^2) R; F annihilates the covector R; E.B = 0, E^2 - B^2 = (e/4 pi rho^2)^2; invariant/energy = O(r^-2)")

al = sp.symbols('alpha', real=True); st = sp.Matrix(sp.BlockMatrix([[sp.zeros(3), -sp.eye(3)], [sp.eye(3), sp.zeros(3)]])); Rt = sp.cos(al) * sp.eye(6) + sp.sin(al) * st
ok = st * st == -sp.eye(6) and zero((Rt.T * Eta * Rt - sp.cos(2 * al) * Eta - sp.sin(2 * al) * Eta * st).applyfunc(sp.trigsimp))
for m in range(8):
    sub = {(E[i] if trip[m][i] == 1 else B[i]): 0 for i in range(3)}; im = st * vF.subs(sub); ok &= zero(hat(list(im[:3]), list(im[3:])) * bas[(m + 4) % 8])
report(13, ok, "pullback of the wedge pairing under duality; the quarter turn maps the plane of each octant to that of its opposite")

# ---------- maps into U + P, restrictions, force map ----------
wz = sp.symbols('w'); sec = [(wz + 1) / 2, (wz - 1) / (2 * sp.I), 0]; ok = sp.expand(sum(a**2 for a in sec) - wz) == 0
h2 = hom_sparse([sympow(A, 2) for A in VF], VD); ok &= h2 == 4
qc = lambda E, B: (np.array(B) + 1j * np.array(E)) @ (np.array(B) + 1j * np.array(E))
for _ in range(5):
    E_, B_ = rng.normal(size=3), rng.normal(size=3); Lf = expm(sum(c_ * X_ for c_, X_ in zip(rng.normal(size=6), VF))); ok &= abs(qc(*EB(Lf @ two(E_, B_))) - qc(E_, B_)) < 1e-6 * (1 + abs(qc(E_, B_)))
def stab_fields(y):                                 # two-forms fixed by the stabiliser of a vector y
    st = null(np.array([X_ @ y for X_ in vect]).T); return len(st), len(null(np.vstack([sum(c_ * X_ for c_, X_ in zip(w_, VF)) for w_ in st])))
st = tuple(stab_fields(np.array(y_)) for y_ in ([1., 0, 0, 0], [0, 1., 0, 0], [1., 0, 0, 1.], [0., 0, 0, 0])); ok &= st == ((3, 0), (3, 0), (3, 0), (6, 0))
report(14, ok, f"dim Hom(Sym^2 V_F, V_D) = {h2}; q invariant; s(w).s(w) = w; (stabiliser, fixed two-forms) for timelike, spacelike, light-like and zero y: {st}")

seen = {tuple(sorted(p)) for sg in it.product((0, 1), repeat=3) for p in it.combinations_with_replacement([i + 3 * a for i, a in enumerate(sg)], 2)}
ok = set(it.combinations_with_replacement(range(6), 2)) - seen == {(0, 3), (1, 4), (2, 5)}
xi, yi = sp.symbols('xi yi', real=True); Ji = -2 * sp.Matrix([[yi, xi], [-xi, yi]]); et2 = -sp.Matrix([[0, 1], [1, 0]]) / 2
ok &= zero(et2 * Ji - sp.Matrix([[-xi, yi], [yi, xi]])) and zero(Ji**2 - 4 * ((yi**2 - xi**2) * sp.eye(2) + 2 * xi * yi * sp.Matrix([[0, 1], [-1, 0]])))
report(15, ok, "the eight planes miss exactly E_i B_i; J_i^2 = 4[(y^2 - x^2) + 2xy eps]")

iota = lambda v: v[0] * b[0] - sum((v[k] * c[k] for k in (1, 2, 3)), z8)
def fourforce(E, B, v): Ev, Bv, vv = sp.Matrix(E), sp.Matrix(B), sp.Matrix(v[1:]); s3 = v[0] * Ev + vv.cross(Bv); return [Ev.dot(vv)] + list(s3)
ok = zero(iota(list(-h * sp.Matrix((X * sum((u[m] * b[m] for m in range(4)), z8))[4:]))) - iota(fourforce(E, B, u)))
for k in (1, 2, 3):
    n = sp.Matrix(unit(k - 1))
    dub = [-u[k]] + [-u[0] * n[i] for i in range(3)]; ok &= zero(Pk[k] * iota(u) - iota(dub))
    dE, dB = n.cross(Bv), -n.cross(Ev); tot = [p + q for p, q in zip(fourforce(list(dE), list(dB), u), fourforce(E, B, dub))]
    ok &= zero(Pk[k] * iota(fourforce(E, B, u)) - iota(tot))
    dur = [0] + list(n.cross(v)); rE, rB = n.cross(Ev), n.cross(Bv); tot = [p + q for p, q in zip(fourforce(list(rE), list(rB), u), fourforce(E, B, dur))]
    ok &= zero(L[k] * iota(u) - iota(dur)) and zero(L[k] * iota(fourforce(E, B, u)) - iota(tot))
v0 = [sp.Rational(5, 4), sp.Rational(3, 4), 0, 0]; X1 = hat([1, 0, 0], O)
ok &= X1 * (v0[0] * b[0] + v0[1] * b[1]) == sp.Rational(5, 4) * c[1] - sp.Rational(3, 4) * c[0] and X1 * iota(v0) == sp.Rational(5, 4) * c[1]
report(16, ok, "force map equivariant under rho_field x rho_dis -> rho_dis; direct product loses the time component")

lap = lambda p: sum((p.diff(xx[i], 2) for i in (1, 2, 3)), z8); ok = z(op(op(psi, -1), 1) - psi.diff(t, 2) + lap(psi)); ch = fn('chi')
gauge = ch.diff(t) * b[0] + sum((ch.diff(xx[i]) * c[i] for i in (1, 2, 3)), z8); ok &= z(op(gauge, -1) - (ch.diff(t, 2) - sum(ch.diff(xx[i], 2) for i in (1, 2, 3))) * b[0])
j3 = e[1] * e[2] * e[3]; ok &= j3 * j3 == -I8 and all(br(j3, e[k]) == Z8 for k in (1, 2, 3)) and all(lL[k] == j3 * lK[k] or lL[k] == -j3 * lK[k] for k in (1, 2, 3))
npm = lambda M: np.array(M.tolist(), float); dis8 = [npm(p) for p in L[1:] + Pk[1:]]; fie8 = [npm(p) for p in L[1:] + Qk[1:]]; lam8 = [npm(p) for p in lL[1:] + lK[1:]]
dec = lambda R: tuple(int(hom(m_, R)) for m_ in ([np.zeros((1, 1))] * 6, vect, spin, VF)); D8 = (dec(dis8), dec(fie8), dec(lam8)); ok &= D8 == ((0, 2, 0, 0), (2, 0, 0, 2), (0, 0, 4, 0))
sub8 = lambda R: [np.block([[A, np.zeros((4, 4))], [np.zeros((4, 4)), -A.T]]) for A in R]; D9 = (dec(sub8(spin)), dec(sub8(vect))); ok &= D9 == ((0, 0, 4, 0), (0, 2, 0, 0))
report(17, ok, f"product of the operators is the wave operator; pure gauge; Hom from (1, U, W, V_F) into S: Section 5 {D8}, restrictions of the half-spinors {D9}")

print('ALL PASS' if not FAILED else f'FAILED: {FAILED}'); sys.exit(1 if FAILED else 0)
