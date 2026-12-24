"""Checks ec-1 to ec-12: which directions the electric charge leaves (Section 4). numpy; the generators are those of Part II as coded for the
verification of Part III (p2rung2.py, p2common.py), numbered E[0..11] = E1..E12."""
import os, sys, itertools
import numpy as np
import p2rung2 as P
rng = np.random.default_rng(20261224); ALL = []
def report(k, ok, text): ALL.append(bool(ok)); print(("PASS" if ok else "FAIL") + f" ec-{k}: {text}", flush=True)
E, I, C = P.E, P.I, lambda a, b: a@b - b@a; sgn = np.array([1.,1,1,-1,-1,-1]*2); eta = np.diag(sgn); TIME = [0,1,2,6,7,8]; SP = [3,4,5,9,10,11]
sl = lambda v: sum(x*g for x, g in zip(v, E) if x); z = lambda M: np.abs(M).max() < 1e-9
PR = [[E[i]@E[j] for j in range(12)] for i in range(12)]
def comp(Qs, m):                                                          # {n perp m : [Q, m^ n^] = 0 for all Q in Qs}
    cols = [];
    for j in range(12): X = sum(m[i]*PR[i][j] for i in range(12) if m[i]) - m[j]*sgn[j]*I; cols.append(np.concatenate([C(Q, X).ravel() for Q in Qs]))
    A = np.array(cols).T; G = A.T@A; mm = (eta@m)[None]; G = G + mm.T@mm*G.trace(); w, U = np.linalg.eigh(G); return U[:, w < 1e-9*max(w.max(), 1)]
def leaves(Qs):                                                           # coordinate directions v with [Q, v^ w^] = 0 for all members: the maximal set containing a given m
    out = {}
    for i in range(12): D = comp(Qs, np.eye(12)[i]); out[i] = D
    return out
def maxspace(Qs):                                                         # union over m of the spaces of dimension >= 3
    S = [np.column_stack([np.eye(12)[i], D]) for i, D in leaves(Qs).items() if D.shape[1] >= 2]; 
    if not S: return np.zeros((12,0))
    U, s, _ = np.linalg.svd(np.hstack(S)); return U[:, :int((s > 1e-9).sum())]
def signature(U): w = np.linalg.eigvalsh(U.T@eta@U) if U.shape[1] else np.zeros(0); return int((w > 1e-9).sum()), int((w < -1e-9).sum())
same = lambda U, idx: U.shape[1] == len(idx) and np.allclose(U@U.T, np.diag([1. if i in idx else 0. for i in range(12)]))
# --- ec-1 spectrum
wO, V = np.linalg.eig(P.Om.astype(complex)); V = np.linalg.qr(V[:, abs(wO - 1j) < 1e-9])[0]; sp = lambda X: np.linalg.eigvalsh(V.conj().T@(-1j*X)@V)
cnt = lambda X: {round(float(x)): int(n) for x, n in zip(*np.unique(np.round(sp(X)*6, 6), return_counts=True))}
report(1, cnt(P.Q) == {-6: 2, -4: 6, -2: 6, 0: 4, 2: 6, 4: 6, 6: 2} and cnt(P.Y) == {-4: 6, -3: 4, 0: 2, 1: 12, 2: 6, 6: 2}, f"on the left-handed fields (two Lorentz components each) 6Q has the values {cnt(P.Q)} and 6Y the values {cnt(P.Y)}: one family")
# --- ec-2 the table
su2L, su2R = P.la, P.lb; col = P.su3
want = {"H1 (charge of the first rung)": ([P.H[0]], [0,6,7,8] + SP), "B-L": ([P.BL], [0] + SP), "colour": (col, [0] + SP), "T3L": ([P.T3L], TIME + [3,4,5]), "su(2)_L": (su2L, TIME + [3,4,5]), "Q": ([P.Q], [0,3,4,5,9]), "Y": ([P.Y], [0,3,4,5]), "all": (P.g2 + su2L + su2R, [0,3,4,5])}
ok = True; tx = []
for k, (Qs, idx) in want.items(): U = maxspace(Qs); ok &= same(U, idx); tx.append(f"{k} {signature(U)}")
report(2, ok, "directions left by a charge, (times, spaces): " + ", ".join(tx))
# --- ec-3 nothing else: random m, also inside coordinate subspaces
ok = True; c = 0
for Q, idx in ((P.Q, [0,3,4,5,9]), (P.Y, [0,3,4,5])):
    for _ in range(60):
        S = rng.choice(12, size=int(rng.integers(1, 6)), replace=False); m = np.zeros(12); m[S] = rng.normal(size=len(S))
        if abs(m@eta@m) < 1e-2: continue
        D = comp([Q], m); inside = set(S) <= set(idx); ok &= (D.shape[1] >= 2) == inside and (not inside or D.shape[1] == len(idx) - 1); c += 1
report(3, ok, f"for {c} random directions m, tilted ones included, a space of three or more neutral directions through m exists only inside the listed one")
# --- ec-4 positive laws
ok = True
for Q, idx in ((P.Q, [0,3,4,5,9]), (P.Y, [0,3,4,5])):
    A = lambda n: E[0]@sl(n); ok &= all(z(A(np.eye(12)[i]) - A(np.eye(12)[i]).T) and z(Q.T@A(np.eye(12)[i]) + A(np.eye(12)[i])@Q) for i in idx)
    for _ in range(60): n = np.zeros(12); n[idx] = rng.normal(size=len(idx)); n[0] = 1.6*abs(n[0]) + .3; ok &= (np.linalg.eigvalsh(A(n))[0] > 0) == (n[0] > np.linalg.norm(n[1:]))
A3 = E[0]@E[9]; ok &= not z(C(P.Y, A3)) and not z(C(P.T3L, A3)) and z(C(P.Q, A3)) and all(not z(C(P.Q, E[0]@E[i])) for i in (10, 11))
report(4, ok, "the law E1 n^ is positive and Q-invariant on the (1,4) space, Y-invariant on (1,3); the fifth direction E10 is Q-neutral but breaks Y and T3L")
# --- ec-5 role of the vacuum: other embeddings T3L + g T3R g^-1
res = {}
for name, n in (("aligned", [1,0,0]), ("opposite", [-1,0,0]), ("general", None)):
    for _ in range(1 if n else 5):
        v = np.array(n if n else rng.normal(size=3), float); v /= np.linalg.norm(v);
        Qn = P.T3L + sum(x*y for x, y in zip(v, su2R)) + P.BL/3; U = maxspace([Qn]) if name != "general" else np.column_stack([np.eye(12)[0], comp([Qn], np.eye(12)[0])]); res.setdefault(name, set()).add(signature(U))
ok = z(C(P.T3L + P.T3R, P.G2@P.wS)) and not z(C(P.T3L - P.T3R, P.G2@P.wS)) and res == {"aligned": {(1,4)}, "opposite": {(1,5)}, "general": {(1,4)}}
report(5, ok, f"orientation of T3R against T3L: {res}; the mass G2 wS is neutral only for the aligned one, so the electroweak vacuum gives (1,4)")
# --- ec-6 displacement algebra: E1 in place of Gamma
BLd = .5*(E[1]@E[2] + E[6]@E[7] + E[8]@E[0]); U = maxspace([BLd]); report(6, signature(U) == (0,6), f"with rotations of the six times only, (E2 E3 + E7 E8 + E9 E1)/2, the directions left are {signature(U)}: no time, so no positive density")
# --- ec-7 third rung, vector representation, bivectors only
e3 = np.diag([1.,1,1,-1,-1,-1]*3); 
def ad(pairs): q = np.zeros((18,18)); [q.__iadd__(c0*(np.outer(np.eye(18)[i-1], e3[j-1]) - np.outer(np.eye(18)[j-1], e3[i-1]))) for i, j, c0 in pairs]; return q
def ksig(q): w, U = np.linalg.eigh(q.T@q); K = U[:, w < 1e-9]; s = np.linalg.eigvalsh(K.T@e3@K); return int((s > 0).sum()), int((s < 0).sum())
hc = [(10,16,-1.), (11,17,-1.), (12,18,-1.)]; Bem = ad([(7,13,-.5)] + [(i,j,c0/6) for i, j, c0 in hc]); a = ksig(Bem); b = ksig(ad(hc)); W4 = [ad([(i,j,1.)]) for i, j in itertools.combinations((7,13,14,15), 2)]; c4 = ksig(np.vstack([Bem] + W4)); report(7, a == (7,3) and b == (9,3) and c4 == (5,3), f"third rung, charge Bem of Part I: directions left {a}; colour alone {b}, with both weak factors {c4}: three spaces, but not one time")
# --- ec-8 the whole gauge algebra and the four-space
G = P.g2 + su2L + su2R; ok = all(z(X.T@E[0]@E[i] + E[0]@E[i]@X) for X in G for i in (0,3,4,5)); x = [sum(rng.normal()*g for g in su2L) for _ in range(3)]
rk = np.linalg.matrix_rank(np.array([np.concatenate([(X.T@E[0]@E[i] + E[0]@E[i]@X).ravel() for X in su2L]) for i in (9,10,11)])); report(8, ok and rk == 3, "all 21 gauge generators keep the four kinetic forms of E1, E4, E5, E6; no combination of the other three spaces is kept by su(2)_L")
# --- ec-9 mass and the fifth direction
al = [E[0]@E[i] for i in (3,4,5,9)]; M1 = E[0]@P.wN; M2 = M1@P.Om; ok = all(z(M + M.T) and z(M@M + I) and all(z(C(X, M)) for X in [P.Q] + col) for M in (M1, M2)) and (z(M1 - P.G2@P.wS) or z(M1 + P.G2@P.wS)) and z(M1@M2 + M2@M1); err = 0
for _ in range(40):
    k = rng.normal(size=4); m, th = abs(rng.normal()) + .2, rng.uniform(0, 2*np.pi); H = sum(x*a for x, a in zip(k, al)) + 1j*m*(np.cos(th)*M1 + np.sin(th)*M2); w2 = np.unique(np.round(np.linalg.eigvalsh(H)**2, 7))
    ex = np.unique(np.round([k[:3]@k[:3] + (k[3] + s*m*np.cos(th))**2 + (m*np.sin(th))**2 for s in (1,-1)], 7)); err = max(err, np.abs(w2 - ex).max() if len(w2) == len(ex) else 1)
report(9, ok and err < 3e-7, f"M1 = E1 wN and M2 = M1 Om are real, antisymmetric, of square -1, anticommute, and are neutral under Q and colour; with the Hermitian mass i m (cos t M1 + sin t M2): w^2 = k^2 + (k5 +- m cos t)^2 + m^2 sin^2 t (largest difference {err:.0e})")
# --- ec-10 the three other spaces with E1 are a bidoublet, blind to su(4)
F = [E[0]] + [E[0]@E[i] for i in (9,10,11)]; act = lambda X: np.array([[P.ip(f, X.T@g + g@X) for g in F] for f in F]); ok = all(z(sum(P.ip(f, X.T@g + g@X)*f for f in F) - (X.T@g + g@X)) for X in su2L + su2R for g in F)
cL = sum(act(X)@act(X) for X in su2L); cR = sum(act(X)@act(X) for X in su2R); ok &= z(cL + .75*np.eye(4)) and z(cR + .75*np.eye(4))
s4 = max(np.abs(X.T@g + g@X).max() for X in P.g2 for g in F); unit = all(z(X.T + X) for X in su2L + su2R); F1 = [I] + F[1:]; opened = any(not z(sum(P.ip(f, X.T@g + g@X)*f for f in F1) - (X.T@g + g@X)) for X in su2L for g in F1)
report(10, ok and s4 < 1e-9 and unit and opened, "the forms E1 E10, E1 E11, E1 E12 with the form E1 span one real four-dimensional space with both weak Casimirs -3/4 and no su(4) action: a (1,2,2); the unit form is invariant and does not belong to it")
st = lambda M: len(P.Gn) - np.linalg.matrix_rank(np.array([C(X, M).ravel() for X in P.Gn]), tol=1e-8)
report(11, st(E[0]@E[9]) == 18 and st(P.G2@P.wS) == 18, f'stabilisers in the gauge algebra: E1 E10 {st(E[0]@E[9])}, G2 wS {st(P.G2@P.wS)}')
# --- ec-12 several families: on a flavour line with clock image +-Gamma the charge is built with H3 -> +-H3
res = []
for s in (1, -1): BLs = P.H[0] + P.H[1] + s*P.H[2]; res.append((same(maxspace([P.T3L + P.T3R + BLs/3]), [0,3,4,5,9]), same(maxspace([P.T3R + BLs/3]), [0,3,4,5])))
report(12, res == [(True, True)]*2, "families and mirror families (clock image Gamma or -Gamma): the electric charge leaves the same (1,4) directions, the hypercharge the same (1,3)")
print("ALL PASS" if all(ALL) else "SOME FAIL"); sys.exit(not all(ALL))
