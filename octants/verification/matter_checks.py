"""Checks of the statements on matter fields: A(n) = beta n^ Hermitian on a subspace W of R^(3,3), positive for some m. Numerical; no use of the proofs.
mc-1: W of every signature: a positive law exists for the Lorentzian ones; otherwise no A(m) of any admissible beta is definite.
mc-2: charges Z = B + i alpha of a positive law: they fix W; for dim W = 4 and dim W = 3 one bivector up to a factor, the rotation of a definite plane.
"""
import itertools as it, sys
import numpy as np
from scipy.linalg import null_space, expm
rng = np.random.default_rng(7); bad = []
def report(i, ok, t): print(('PASS ' if ok else 'FAIL ') + i + ': ' + t, flush=True); (None if ok else bad.append(i))
s = np.array([[0., 0.], [1., 0.]]); z = np.diag([1., -1.]); I2 = np.eye(2); ap = [np.kron(np.kron(s, I2), I2), np.kron(np.kron(z, s), I2), np.kron(np.kron(z, z), s)]
e = [a + a.T for a in ap] + [a - a.T for a in ap]; eta = np.diag([1., 1, 1, -1, -1, -1]); vec = lambda v: sum(v[a] * e[a] for a in range(6)); I8 = np.eye(8)
def rnd():  # random element of SO(3,3), moderate
    A = rng.normal(size=(6, 6)) * .3; return expm(eta @ (A - A.T))
def betas(W):  # real basis of the matrices beta with beta n^ Hermitian for n in W
    rows = []   # beta n - n^T beta^* = 0, unknowns Re, Im of beta (row-major)
    K = np.zeros((64, 64)); 
    for a in range(8):
        for b in range(8): K[8 * a + b, 8 * b + a] = 1
    for n in W:
        R = np.kron(I8, vec(n).T); Tn = np.kron(vec(n).T, I8) @ K; rows += [np.hstack([R - Tn, 0 * R]), np.hstack([0 * R, R + Tn])]
    N = null_space(np.vstack(rows), rcond=1e-9); return [(c[:64] + 1j * c[64:]).reshape(8, 8) for c in N.T]
ok = True; seen = {}
for p in range(4):
    for q in range(4):
        if p + q < 2: continue
        L = rnd(); W = [L[:, i] for i in range(p)] + [L[:, 3 + i] for i in range(q)]; bs = betas(W); best = -9
        for _ in range(60):
            be = sum(rng.normal() * b for b in bs); c = rng.normal(size=len(W)); m = sum(x * w for x, w in zip(c, W)); ev = np.linalg.eigvalsh(be @ vec(m)); npos = (ev > 1e-9).sum(); nneg = (ev < -1e-9).sum(); best = max(best, abs(npos - nneg))
        lor = p == 1 or q == 1
        if lor:  # try to reach a positive one: maximise the least eigenvalue over beta for the vector of the single sign (projected ascent)
            m = W[0] if p == 1 else W[-1] if q == 1 else W[0]; X = [b @ vec(m) for b in bs]; y = rng.normal(size=len(X)); low = -9
            A0 = [np.array([x.real.ravel(), x.imag.ravel()]).ravel() for x in X]
            for _ in range(400):
                A = sum(c * x for c, x in zip(y, X)); w, U = np.linalg.eigh(A); low = max(low, w[0] / abs(w).max()); 
                if low > 1e-3: break
                Ap = (U * np.maximum(w, .3 * abs(w).max())) @ U.conj().T; y = np.linalg.lstsq(np.array(A0).T, np.concatenate([Ap.real.ravel(), Ap.imag.ravel()]), rcond=None)[0]
            seen[(p, q)] = low > 1e-3
        else: seen[(p, q)] = best == 8
        ok &= seen[(p, q)] == lor
report('mc-1', ok, 'positive laws for the signatures ' + ' '.join(f'({p},{q})' for (p, q), v in seen.items() if v) + '; for the others no definite A(m)')
ok = True; dims = []
bi = [(a, b) for a, b in it.combinations(range(6), 2)]
for p, q in ((1, 3), (3, 1), (1, 2), (2, 1)):
    for _ in range(3):
        L = rnd(); W = [L[:, i] for i in range(p)] + [L[:, 3 + i] for i in range(q)]; f = [vec(L[:, a]) for a in range(6)]; H = np.zeros((8, 8))
        for r in range(7):
            for c in it.combinations(range(6), r): P = np.linalg.multi_dot([I8, I8] + [f[a] for a in c]); H += P.T @ P
        m = f[0] if p == 1 else f[3]; be = H @ m if p == 1 else -H @ m; A = [be @ vec(w) for w in W]; ok &= all(np.allclose(a, a.T, atol=1e-6 * abs(a).max()) for a in A) and np.linalg.eigvalsh(be @ m)[0] > 0
        gen = [f[a] @ f[b] / 2 for a, b in bi]; M = np.array([np.concatenate([(g.T @ a + a @ g).ravel() for a in A]) for g in gen]).T; N = null_space(M / abs(M).max(), rcond=1e-8); dims.append(N.shape[1])   # alpha drops out: i alpha is always a symmetry
        for c in N.T:
            B = sum(x * g for x, g in zip(c, gen)); ok &= all(np.allclose(B @ vec(w), vec(w) @ B, atol=1e-7) for w in W); b6 = np.zeros((6, 6))
            for (a, b), x in zip(bi, c): b6[a, b] += x; b6[b, a] -= x
            ok &= np.linalg.matrix_rank(b6, tol=1e-7) == 2 and sum(abs(b6[:3, 3:]).ravel()) < 1e-6
report('mc-2', ok and set(dims) == {1}, 'the bivectors that generate symmetries form one line, commute with all of W and turn a definite plane (12 random W)')
print('all checks pass' if not bad else 'FAILED: ' + ', '.join(bad)); sys.exit(1 if bad else 0)
