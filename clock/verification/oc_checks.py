"""Checks oc-1 to oc-8: positive matter and the charge (Sections 3 and 4). numpy, scipy."""
import itertools, sys
import numpy as np
from scipy.linalg import null_space, expm
rng = np.random.default_rng(20261223); ALL = []
def report(k, ok, text): ALL.append(bool(ok)); print(("PASS" if ok else "FAIL") + f" oc-{k}: {text}", flush=True)
sx, sz, ep, I2 = np.array([[0,1.],[1,0]]), np.diag([1.,-1]), np.array([[0,1.],[-1,0]]), np.eye(2)
def gens(N):                                                              # N symmetric (+1), then N antisymmetric (-1)
    def k(i, x): out = np.eye(1); [out := np.kron(out, sz if j < i else x if j == i else I2) for j in range(N)]; return out
    return [k(i, sx) for i in range(N)] + [k(i, ep) for i in range(N)]
e = gens(3); eta = np.diag([1.]*3 + [-1.]*3); s = lambda v, g=e: sum(x*y for x, y in zip(v, g)); T = e[0]@e[1]@e[2]
ev = np.linalg.eigvalsh; ct = lambda M: M.conj().T; pos = lambda M: ev((M + ct(M))/2)[0] > 1e-9
bi = [(i,j) for i in range(6) for j in range(i)]; B = [e[i]@e[j] for i, j in bi]
def spin(sc=.35):                                                         # L in Spin(3,3) and R with L v^ L^-1 = (Rv)^
    L = expm(sum(sc*rng.normal()*b for b in B)); Li = np.linalg.inv(L); R = np.array([[np.trace(L@e[j]@Li@e[i])*eta[i,i]/8 for j in range(6)] for i in range(6)]); return L, R
def betas(W):                                                             # real basis of {beta complex 8x8: beta w^ Hermitian for w in W}
    rows = []; E8 = np.eye(8)
    for w in W:                                                           # beta = X + iY; X w^ symmetric, Y w^ antisymmetric
        a = s(w); K = np.kron(E8, a.T); P = np.eye(64)[[8*j + i for i in range(8) for j in range(8)]]
        rows.append(np.block([[K - P@K, np.zeros((64,64))], [np.zeros((64,64)), K + P@K]]))
    N = null_space(np.vstack(rows)); return [(c[:64] + 1j*c[64:]).reshape(8,8) for c in N.T]
E6 = np.eye(6); co = lambda idx: [E6[i] for i in idx]
# --- oc-1  which subspaces allow a positive density
ok = True; tab = {}
cases = {f"({p},{q})": co(list(range(p)) + list(range(3, 3 + q))) for p in range(4) for q in range(4) if p + q >= 2}
cases.update({"(0,0,2)": [E6[0] + E6[3], E6[1] + E6[4]], "(1,0,1)": [E6[0], E6[1] + E6[4]], "(1,2,1)": [E6[0], E6[4], E6[5], E6[1] + E6[3]], "(1,1,2)": [E6[0], E6[3], E6[1] + E6[4], E6[2] + E6[5]], "(2,2,1)": [E6[0], E6[1], E6[3], E6[4], E6[2] + E6[5]]})
for name, W in cases.items():
    L, R = spin(); W0 = W; W = [R@w for w in W]; bs = betas(W); found = False; g = np.array(W)@eta@np.array(W).T; w0, U = np.linalg.eigh(g)
    lor = (abs(w0) > 1e-9).all() and ((w0 > 0).sum() == 1 or (w0 < 0).sum() == 1)
    ms = [U[:,i]@np.array(W) for i in range(len(W))] + [rng.normal(size=len(W))@np.array(W) for _ in range(6)]
    if name.count(',') == 1 and lor:                                      # the standard positive law, tilted with W
        i = next(i for i, w in enumerate(W0) if (np.sign(w0) == np.sign(w@eta@w)).sum() == 1); a = s(W0[i]); b = ct(np.linalg.inv(L))@(a if W0[i]@eta@W0[i] > 0 else -a)@np.linalg.inv(L)
        found = pos(b@s(W[i])) and all(np.allclose(b@s(w), ct(b@s(w))) for w in W)
    for m in ms:
        M = [b@s(m) for b in bs]
        if not M: continue
        G = np.array([[np.trace(ct(x)@y).real for y in M] for x in M]); t = np.array([np.trace(x).real for x in M]); X = sum(c*x for c, x in zip(np.linalg.lstsq(G, t, rcond=None)[0], M))   # projection of 1
        found |= pos(X)
        for _ in range(12):                                               # non-Lorentzian: every density has as many - as + (or is singular)
            Y = sum(rng.normal()*x for x in M); w = ev(Y); found |= w[0] > 1e-9 or w[-1] < -1e-9
    tab[name] = bool(found); ok &= found == lor
report(1, ok, "a density beta n^ on a (tilted) subspace of R^(3,3) can be positive exactly on Lorentzian subspaces: " + ", ".join(k for k, v in tab.items() if v) + "; not on " + ", ".join(k for k, v in tab.items() if not v))
# --- positive laws on W: beta = L^-T e1 (or -e4) L^-1 x positive commuting part
def poslaw(L, W, m0, R):                                                  # a random general law, positive at R e_m0
    bs = betas(W); Li = np.linalg.inv(L); b0 = ct(Li)@(e[m0] if m0 < 3 else -e[m0])@Li; m = R@E6[m0]; d = sum(rng.normal()*x for x in bs); t = 1.
    t *= 3*np.linalg.norm(b0)/np.linalg.norm(d)
    while not pos((b0 + t*d)@s(m)): t *= .7
    return b0 + t*d
ok = True; cnt = 0
for idx, m0 in (((0,3,4,5), 0), ((0,1,2,3), 3), ((0,3,4), 0), ((1,2,4), 4), ((0,3), 0)):
    for _ in range(4):
        L, R = spin(); W = [R@w for w in co(idx)]; m = R@E6[m0]; b = poslaw(L, W, m0, R); sg = m@eta@m
        for _ in range(60):
            n = rng.normal(size=len(W))@np.array(W) + rng.uniform(-2, 2)*m; d = ev(b@s(n))[0]
            if abs(d) < 1e-7: continue
            ok &= (d > 0) == (sg*(n@eta@n) > 0 and sg*(n@eta@m) > 0); cnt += 1
report(2, ok, f"for positive laws of general form the positive covectors are exactly one nappe of the light cone of W ({cnt} covectors)")
# --- oc-3 gauge invariant charges in spin(3,3)
def charges(W, b):
    rows = [np.concatenate([(ct(X)@b@s(w) + b@s(w)@X).real.ravel() for w in W] + [(ct(X)@b@s(w) + b@s(w)@X).imag.ravel() for w in W]) for X in B]; return null_space(np.array(rows).T, rcond=1e-9).T
ok = True; dims = {}
for idx, m0, perp in (((0,3,4,5), 0, (1,2)), ((0,1,2,3), 3, (4,5)), ((0,3,4), 0, None), ((1,2,4), 4, None)):
    for r in range(4):
        L, R = spin(); W = [R@w for w in co(idx)]; b = poslaw(L, W, m0, R); Li = np.linalg.inv(L)
        if r == 0: b = ct(Li)@(e[0] if m0 == 0 else -e[m0])@Li              # the standard form
        C = charges(W, b); dims.setdefault(len(idx), set()).add(len(C))
        for c in C:
            Q = sum(x*y for x, y in zip(c, B)); ad = np.array([[np.trace((Q@e[j] - e[j]@Q)@e[i])*eta[i,i]/8 for j in range(6)] for i in range(6)])
            ok &= all(np.abs(ad@w).max() < 1e-7 for w in W)
            if perp: J = L@e[perp[0]]@e[perp[1]]@Li; ok &= np.allclose(Q*np.trace(J@J), J*np.trace(Q@J)); K = null_space(ad, rcond=1e-7); ok &= K.shape[1] == 4 and np.linalg.matrix_rank(np.column_stack([K] + W), tol=1e-6) == 4
        if r == 0 and perp: ok &= len(C) == 1
report(3, ok, f"a charge in spin(3,3) that leaves a positive law invariant annihilates W; for dim W = 4 it is a multiple of the rotation of the complementary plane and W is its kernel (numbers of charges found by dim W: {dims})")
# --- oc-4 kernels of generators
ok = True; sig = {}
for _ in range(400):
    a, b = [rng.normal(size=3)*(rng.random() > .3) for _ in range(2)]; h = lambda v: np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); q = np.block([[h(a), np.zeros((3,3))],[np.zeros((3,3)), h(b)]])
    if not (a.any() or b.any()): continue
    K = null_space(q, rcond=1e-9); w = ev(K.T@eta@K); k = (int((w > 0).sum()), int((w < 0).sum())); sig[k] = sig.get(k, 0) + 1; ok &= k == ((1 if a.any() else 3), (1 if b.any() else 3))
for _ in range(300): x = rng.normal(size=(6,6)); q = eta@(x - x.T); ok &= null_space(q, rcond=1e-9).shape[1] <= 4; a, b = rng.normal(size=(2,6)); q = np.outer(a, eta@b) - np.outer(b, eta@a); ok &= null_space(q, rcond=1e-9).shape[1] == 4
report(4, ok, f"kernels of compact generators of so(3,3) have signature {sorted(sig)}; no generator has a kernel of dimension above 4")
# --- oc-5 the direction from the charge
ok = True
for _ in range(100):
    n = rng.normal(size=3); n /= np.linalg.norm(n); J = s(np.r_[n, 0, 0, 0])@T; ok &= np.allclose(J@J, -np.eye(8)) and np.allclose(s(np.r_[n, 0, 0, 0]), -J@T) and all(np.allclose(J@g, g@J) for g in e[3:]) and np.allclose(J@s(np.r_[n,0,0,0]), s(np.r_[n,0,0,0])@J)
    p = np.cross(n, rng.normal(size=3)); ok &= np.linalg.norm(J@s(np.r_[p,0,0,0]) - s(np.r_[p,0,0,0])@J) > 1e-3
report(5, ok, "n = -J T: with the oriented triple the charge J fixes the clock direction, and reversing the charge reverses it")
# --- oc-6 averaging: laws on all six directions
def rot3(): return np.linalg.qr(rng.normal(size=(3,3)))[0]
ok = True; g15 = [e[0], 1j*e[1], 1j*e[2]] + e[3:]; A15 = lambda n: e[0]@sum(x*g for x, g in zip(n, g15))
for _ in range(300): n = rng.normal(size=6); n[0] = abs(n[0])*2; ok &= np.allclose(A15(n), ct(A15(n))) and pos(A15(n)) == (n[0] > np.linalg.norm(n[1:]))
J = e[1]@e[2]; ok &= all(np.allclose(J.T@A15(E6[i]) + A15(E6[i])@J, {1: 2*A15(E6[2]), 2: -2*A15(E6[1])}.get(i, 0*J)) or np.allclose(J.T@A15(E6[i]) + A15(E6[i])@J, {1: -2*A15(E6[2]), 2: 2*A15(E6[1])}.get(i, 0*J)) for i in range(6))
for _ in range(40):                                                       # random isotropic laws: A(n) = 1.(c.n_T) + n_T.X + n_S.(sigma x Z), S = spin 1/2 of SO(3)_S x C^3
    pa = [np.array([[0,1],[1,0]]), np.array([[0,-1j],[1j,0]]), np.diag([1.,-1])]; hm = lambda: (lambda a: a + ct(a))(rng.normal(size=(3,3)) + 1j*rng.normal(size=(3,3)))/4
    Xs, Z, c = [hm() for _ in range(3)], hm(), 2*rng.normal(size=3); A = lambda n: np.kron(I2, sum(n[i]*(Xs[i] + c[i]*np.eye(3)) for i in range(3))) + sum(n[3+i]*np.kron(pa[i], Z) for i in range(3))
    for _ in range(30): n = rng.normal(size=6); n[:3] = 2*c*rng.random() + n[:3]; ok &= not pos(A(n)) or (pos(A(np.r_[n[:3], 0, 0, 0])) and not pos(A(-np.r_[n[:3], 0, 0, 0])))
report(6, ok, "space-isotropic laws: a positive covector gives a positive covector in the temporal triple; the law e1(n1 e1 + i n2 e2 + i n3 e3 + n_S) on all six directions is positive on a cone of signature (1,5) and symmetric under rotations about e1")
# --- oc-7 non-abelian charges
ok = True
for sub in ([(1,2),(2,0),(0,1)], [(4,5),(5,3),(3,4)], [(1,2),(4,5)]):
    ad = lambda i, j: np.outer(E6[i], eta[j]) - np.outer(E6[j], eta[i]); K = null_space(np.vstack([ad(*x) for x in sub]), rcond=1e-9); w = ev(K.T@eta@K) ; ok &= not (len(w) >= 3 and min((w > 0).sum(), (w < 0).sum()) == 1)
report(7, ok, "so(3) of the times, so(3) of the spaces and two independent commuting charges leave no Lorentzian space of three or more directions")
# --- oc-8 second rung
G = gens(6); B2 = [G[i]@G[j] for i in range(12) for j in range(i)]; W = [0] + list(range(6, 12)); rows = np.array([np.concatenate([(X.T@G[0]@G[w] + G[0]@G[w]@X).ravel() for w in W]) for X in B2]); r = len(B2) - np.linalg.matrix_rank(rows@rows.T); ok = r == 10 and all(np.allclose((G[0]@G[w]).T, G[0]@G[w]) for w in W)
report(8, ok, f"second rung: the charges of the law on (1,6) form an algebra of dimension {r} = dim so(5)")
print("ALL PASS" if all(ALL) else "SOME FAIL"); sys.exit(not all(ALL))
