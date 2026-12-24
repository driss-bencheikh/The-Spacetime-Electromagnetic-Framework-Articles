"""Checks lg-1 to lg-8: gravity on the leaves of matter (Section 8). numpy; the linearised frame theory is that of Part III, Chapter 8
(p3frame.py from its verification): 21 metric components and 8 tilts around R^(3,3). Six quadratic forms are computed in parallel (about 10 s)."""
import os, sys, itertools
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
from multiprocessing import Pool
from p3frame import quad_forms, gauge_dirs, FIELDS, NF, e
FAM = ['R', 'IF', 'IS', 'IT', 'JA', 'JS', 'JT', 'RPP']; KEYS = FAM + ['NE', 'NP', 'R~']; ETAT = np.diag([1., -1, -1, -1, -1, -1]); eta4 = np.diag([1., -1, -1, -1])
G4 = dict(zip(FAM, [1, -2, 1, -.75, -2, 2, -1, -1]))                       # sqrt|g| R_4: curvature of the leaves
rng = np.random.default_rng(20261226); ALL = []
def report(k, ok, text): ALL.append(bool(ok)); print(("PASS" if ok else "FAIL") + f" lg-{k}: {text}", flush=True)
p0, p1 = rng.normal(size=6), rng.normal(size=6); cut = lambda p: np.concatenate([p[:4], [0, 0]]); PS = [p0, cut(p0), p1, cut(p1), np.array([0, .7, 0, 0, 0, 0.]), np.array([.9, 0, 0, .4, .5, .3])]
def job(p): return quad_forms(p, KEYS, eta_tilde=ETAT)
def vec(A, M):                                                             # field with theta^A_M = delta^A_M + eps in the single place (A, M)
    F = np.zeros((6, 6)); F[A, M] = 1; H = F + F.T; L = (F - F.T)/2; return np.array([H[a, b] if kd == 'h' else L[a, b] for kd, a, b in FIELDS])
def main():
    with Pool(min(4, os.cpu_count() or 1)) as pool: K = pool.map(job, PS)
    cb = lambda i, c: sum(x*K[i][f] for f, x in c.items())
    hh = [e('h', i, j) for i in range(4) for j in range(i, 4)]; mm = [e('h', 4, 4), e('h', 4, 5), e('h', 5, 5)]; tau = [vec(a, al) for al in range(4) for a in (4, 5)]; nn = [vec(al, a) for al in range(4) for a in (4, 5)]
    B = np.array(hh + mm + tau + nn).T; H, M, T, N = slice(0, 10), slice(10, 13), slice(13, 21), slice(21, 29); z = lambda X: np.abs(X).max() < 1e-9
    # --- lg-1 the statement of Part III, Prop. 8.9, and what it leaves out
    def free(S):                                                           # combinations whose block on the fields S has no normal momentum
        A = np.vstack([np.array([(B.T@(K[i][f] - K[j][f])@B)[S][:, S].ravel() for f in FAM]).T for i, j in ((0, 1), (2, 3))]); s = np.linalg.svd(A); return s[2][s[1] < 1e-9*s[1].max()]
    a, b = free(slice(0, 29)), free(slice(0, 13)); g = np.array([G4[f] for f in FAM]); inside = np.linalg.norm(g - b.T@(b@g)) < 1e-9
    report(1, len(a) == 1 and abs(abs(a[0][1]) - 1) < 1e-9 and len(b) == 5 and inside, f"no normal momentum in all 29 fields: only I_F (Part III, nm-6); in the metric of the leaves and of the normal plane: {len(b)} combinations, among them G = R - 2I_F + I_S - 3/4 I_T - 2J_A + 2J_S - J_T - R_PP")
    # --- lg-2 structure of G
    G = [B.T@cb(i, G4)@B for i in range(6)]; ok = True
    for i, p in enumerate(PS):
        q, k = p[:4], p[4:]; ok &= z(G[i][M, M]) and z(G[i][N, N]) and z(G[i][N, H]) and z(G[i][N, M]) and z(cb(i, G4)@gauge_dirs(p))
        for a_ in range(2): v = np.zeros(8); v[a_::2] = q; ok &= z(G[i][N, T]@v)
        X = np.array([[(np.outer(np.eye(4)[m], q) + np.outer(q, np.eye(4)[m]))[r, c]*1. for r in range(4) for c in range(r, 4)] for m in range(4)]); ok &= z(G[i][H, H]@X.T)
    ok &= z(G[0][:13, :13] - G[1][:13, :13]) and np.linalg.matrix_rank(G[0][H, H], tol=1e-9) == 6
    report(2, ok, "G: leaf metric with the four-dimensional Einstein-Hilbert form at every normal momentum (gauge invariant on the leaf, rank 6), the normal metric only through its volume times R_4, and the complement n only in the product with the curvature of the tilts")
    # --- lg-3 spin 2
    q, k = p0[:4], p0[4:]; q2, k2 = q@eta4@q, k@k
    def pol(q):                                                            # a transverse traceless polarisation
        Q = np.linalg.svd((eta4@(eta4@q))[None])[2][1:]; Y = [np.outer(x, y) + np.outer(y, x) for x, y in itertools.combinations_with_replacement(Q, 2)]; t = np.array([np.trace(eta4@y) for y in Y]); c = rng.normal(size=len(Y)); c -= t*(c@t)/(t@t); return sum(x*y for x, y in zip(c, Y))
    ep = pol(eta4@q); v = np.array([ep[f[1], f[2]] if f[0] == 'h' and f[2] < 4 else 0. for f in FIELDS]); ok3 = z(ep@(eta4@q)) and abs(np.trace(eta4@ep)) < 1e-9; w = [v@cb(0, {'R': 1, 'NE': c})@v for c in (0., -1., -2.)]; r = np.array(w)/w[1]
    report(3, ok3 and np.allclose(r, [(q2 + c*k2)/q2 for c in (1, 0, -1)]), "R + c_E N_E on transverse traceless leaf metrics is proportional to q^2 + (1 + c_E) p^2: arena 1, leafwise 0 at c_E = -1, flipped -1")
    # --- lg-4 sources: symmetric conserved T on the leaf, normal-momentum current J on the tilts
    res = {}
    for i in (0, 2, 5):
        q = PS[i][:4]; Pq = np.linalg.svd(q[None])[2][1:]; S = rng.normal(size=(3, 3)); Tm = Pq.T@(S + S.T)@Pq; J = np.array([Pq.T@rng.normal(size=3) for _ in range(2)])
        for name, c in (('G', G4), ('R~', {'R~': 1}), ('R~ + t I_F - s J_S', {'R~': 1, 'IF': 1, 'JS': -.3})):
            for lab, fT, fJ in (('T', 1, 0), ('T, J', 1, 1)):
                src = np.concatenate([fT*np.array([Tm[r, s]*(1 if r == s else 2) for r in range(4) for s in range(r, 4)]), np.zeros(3), fJ*J.T.ravel(), np.zeros(8)]); A = B.T@cb(i, c)@B
                x = np.linalg.lstsq(A, src, rcond=1e-10)[0]; res.setdefault((name, lab), []).append(np.abs(A@x - src).max())
    good = lambda *a: max(res[a]) < 1e-7; bad = lambda *a: min(res[a]) > 1e-3
    report(4, good('G', 'T') and good('G', 'T, J') and good('R~', 'T') and bad('R~', 'T, J') and good('R~ + t I_F - s J_S', 'T, J'), "leaf matter with normal-momentum current J: the equations of G are solvable, those of the flipped R[g~] only for J = 0, unless the tilts get terms of their own")
    # --- lg-5 light bending: volume of the normal plane free or fixed
    q = PS[4][:4]; src = np.zeros(13); src[0] = 1.; out = []
    for S in (13, 10):
        A = G[4][:S, :S]; x = np.linalg.lstsq(A, src[:S], rcond=1e-10)[0]; ok5 = np.abs(A@x - src[:S]).max() < 1e-9; h = np.zeros((4, 4)); it = iter(x[:10])
        for r in range(4):
            for s in range(r, 4): h[r, s] = h[s, r] = next(it)
        out.append((h[2, 2]/h[0, 0], ok5))                                 # static, q along x: h_00 and h_yy are gauge invariant
    report(5, abs(out[0][0] - .5) < 1e-8 and abs(out[1][0] - 1) < 1e-8 and out[0][1] and out[1][1], f"static source: gamma = {out[0][0]:.3f} if the volume of the normal plane is a free field, {out[1][0]:.3f} if it is fixed")
    # --- lg-6 normal-momentum current of leaf matter
    s0 = np.eye(2); sig = [s0, np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1., -1])]
    def weyl(kv): w, U = np.linalg.eigh(sum(a*b for a, b in zip(kv, sig[1:]))); return w[1], U[:, 1]
    W = [(rng.normal(), rng.normal(size=3), rng.normal(size=2)) for _ in range(3)]; D = np.zeros(2, complex); Jm = 0
    for (c1, k1, z1), (c2, k2_, z2) in itertools.product(W, W):
        w1, u1 = weyl(k1); w2, u2 = weyl(k2_); amp = np.array([c1*c2*np.conj(u1)@sg@u2 for sg in sig]); dq = np.array([w2 - w1, *(k1 - k2_)]); div = amp@(np.array([1, 1, 1, 1])*np.array([-(w2 - w1), *(k2_ - k1)])); D += abs(div)*np.abs(z2 + z1); Jm = max(Jm, np.abs(amp).max()*np.abs(z1 + z2).max())
    report(6, np.abs(D).max() < 1e-12 and Jm > .1, "a leaf field with several normal wave numbers: the current J^mu_a = Re psi^* A^mu (-i d_a) psi is conserved on every leaf and not zero")
    # --- lg-7 radiation: continuity from p = 0
    ok = True
    for _ in range(200):
        n = rng.normal(size=3); q0 = np.concatenate([[np.linalg.norm(n)], n]); Pq = np.linalg.svd(q0[None])[2][1:]; S = rng.normal(size=(3, 3)); Tm = Pq.T@(S + S.T)@Pq                    # q_mu T^{mu nu} = 0 with q covariant
        eps_ = 1e-6; q = q0.copy(); q[0] = np.sqrt(n@n - eps_); Pq = np.linalg.svd(q[None])[2][1:]; T2 = Pq.T@(Pq@Tm@Pq.T)@Pq; ups = eta4@q; q2 = q@eta4@q; th = eta4 - np.outer(ups, ups)/q2; tr = np.trace(eta4@T2); sp2 = T2 - th*tr/3
        nn_ = n/np.linalg.norm(n); a = np.cross(nn_, [1, 0, 0]); a /= np.linalg.norm(a); b_ = np.cross(nn_, a); pl = np.outer(a, a) - np.outer(b_, b_); hel = np.sum(Tm[1:, 1:]*pl); ok &= abs(np.sum(sp2[1:, 1:]*pl) - hel) < 1e-3*(1 + abs(hel))
    report(7, ok, "a source that emits ordinary gravitational waves has a nonzero spin-2 part at nearby normal momenta (same helicity-2 amplitude in the limit p -> 0)")
    # --- lg-8 Theorem 8.6 at c_E = -1 is not healthy by itself: what multiplies R_4 decides
    A = B.T@cb(0, {'R': 1, 'NE': -1})@B; A0 = B.T@cb(1, {'R': 1, 'NE': -1})@B; report(8, not z((A - A0)[H, H]) and z((G[0] - G[1])[H, H]), "at c_E = -1 the frame action removes the normal momentum from spin 2 only; G removes it from the whole leaf metric")
    print("ALL PASS" if all(ALL) else "SOME FAIL"); return not all(ALL)
if __name__ == '__main__': sys.exit(main())
