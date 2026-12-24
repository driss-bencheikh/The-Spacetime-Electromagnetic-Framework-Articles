"""Checks of the metric section, the clock flow and the first statements on higher rungs. Conventions of the article: e_i^2 = 1, e_{i+3}^2 = -1,
psi(E,B) = sum E_k f_k - B_k g_k, Gamma = -(-1)^N, D_x(t,s) = (-X s, -X t), h = eta(., theta .)/2. Numerical, double precision; no use of the proofs.
me-1: octants, their planes, the clock operators, g_sigma and its signature.   me-2: naturality: reflections and scalings.
me-3: duality: anti-isometry, chirality weighting, rotated plane, annihilators of mixtures.   me-4: every pure field direction, three clock conditions.
me-5: the three bilinears of the field spinor; uniqueness of the tensor.   me-6: its spectrum.   me-7: isotropy of the clock.
me-8: clock flow on displacements and on fields, invariance of the pairing.   me-9: octant metrics and duality weighting at rungs one to three.
me-10: pairs of octants at the second rung, 6 + 9 + 1.
"""
import itertools as it, sys
from math import comb
import numpy as np
from scipy.linalg import expm, null_space
rng = np.random.default_rng(20261224); bad = []
def report(i, ok, t): print(('PASS ' if ok else 'FAIL ') + i + ': ' + t, flush=True); (None if ok else bad.append(i))
close = lambda a, b, t=1e-9: np.allclose(a, b, atol=t, rtol=0)
def clifford(m):
    """Fermionic modes in the Fock basis: ap[i], am[i]; e = ap + am, e' = ap - am."""
    s = np.array([[0., 0.], [1., 0.]]); z = np.diag([1., -1.]); I = np.eye(2); ap = []
    for i in range(m):
        M = np.eye(1)
        for j in range(m): M = np.kron(M, z if j < i else s if j == i else I)
        ap.append(M)
    return [a + a.T for a in ap] + [a - a.T for a in ap], ap
e, ap = clifford(3); am = [a.T for a in ap]; vac = np.zeros(8); vac[0] = 1
T = e[0] @ e[1] @ e[2]; cyc = [(1, 2), (2, 0), (0, 1)]
f = [ap[k] @ vac for k in range(3)]; g = [ap[i] @ ap[j] @ vac for i, j in cyc]; full = T @ vac
om = [e[i] @ e[i + 3] for i in range(3)]; NN = sum(ap[i] @ am[i] for i in range(3)); Gam = -np.diag((-1.) ** np.round(np.diag(NN)))
eta = np.diag([1., 1, 1, -1, -1, -1]); th = eta; vec = lambda v: sum(v[a] * e[a] for a in range(6))
D = lambda X: np.block([[np.zeros((3, 3)), -X], [-X, np.zeros((3, 3))]])
form = lambda X: 0.5 * eta @ th @ D(X); graph = lambda R: np.vstack([np.eye(3), -R])
psi = lambda E, B: sum(E[k] * f[k] - B[k] * g[k] for k in range(3)); sig = lambda M: (int((np.linalg.eigvalsh(M) > 1e-9).sum()), int((np.linalg.eigvalsh(M) < -1e-9).sum()))
ann = lambda p: null_space(np.array([e[a] @ p for a in range(6)]).T, rcond=1e-9)
unit = lambda: (lambda v: v / np.linalg.norm(v))(rng.normal(size=3)); S3 = list(it.product((1, -1), repeat=3))
state = {s: next(np.eye(8)[j] for j in range(8) if all(np.eye(8)[j] @ om[i] @ np.eye(8)[j] == s[i] for i in range(3))) for s in S3}
# me-1
ok = all(close(e[a] @ e[b] + e[b] @ e[a], 2 * eta[a, b] * np.eye(8)) for a in range(6) for b in range(6)) and close(state[(-1, 1, 1)], f[0]) and close(state[(1, -1, -1)], g[0]) and close(abs(state[(-1, -1, -1)] @ full), 1)
for s in S3:
    P = graph(np.diag(s)); ok &= close(P.T @ eta @ P, 0) and all(close(vec(P[:, j]) @ state[s], 0) for j in range(3)) and ann(state[s]).shape[1] == 3
    for _ in range(5):
        x = rng.uniform(.2, 3, 3); X = np.diag(x); Bx = sum(x[i] * om[i] for i in range(3)); ok &= all(close(0.5 * (Bx @ e[a] - e[a] @ Bx), vec(D(X)[:, a])) for a in range(6))
        G = P.T @ form(X) @ P; ok &= close(G, np.diag(s) * x) and close(D(X) @ P, P @ np.diag(np.array(s) * x)) and close(np.trace(G), state[s] @ Bx @ state[s]) and sig(G) == (3 - s.count(-1), s.count(-1))
report('me-1', ok, 'the eight planes; g_sigma = diag(sigma_i x_i) for random positive clocks; signatures (3-N,N); trace = eigenvalue of B_x')
# me-2
ok = True
for i in range(3):
    for a in (i, i + 3):
        M = np.eye(6); M[a, a] = -1; ok &= close(M @ eta @ M, eta) and close(M @ th, th @ M)
        for s in S3:
            t = list(s); t[i] *= -1; Q = np.hstack([M @ graph(np.diag(s)), graph(np.diag(t))]); ok &= np.linalg.matrix_rank(Q, tol=1e-9) == 3
for s in S3:
    P = np.hstack([graph(np.diag(s)), graph(-np.diag(s))]); A = P @ np.diag([1.7] * 3 + [1 / 1.7] * 3) @ np.linalg.inv(P); ok &= close(A.T @ eta @ A, eta)
report('me-2', ok, 'the reflections carry octant planes to octant planes and keep eta and theta; the scalings (mu, 1/mu) of a pair of opposite planes are isometries')
# me-3
G6 = np.block([[np.zeros((3, 3)), -np.eye(3)], [np.eye(3), np.zeros((3, 3))]]); ok = close(G6.T @ eta @ G6, -eta)
for s in S3:
    S = np.diag(s); X = np.diag(rng.uniform(.2, 3, 3)); P = graph(S); gs = P.T @ form(X) @ P; Y = G6 @ P; ok &= close(Y[3:], S @ Y[:3]) and close(Y.T @ form(X) @ Y, -gs); al = rng.uniform(0, 6.3); Z = np.cos(al) * P + np.sin(al) * Y
    ok &= close(Z.T @ form(X) @ Z, np.cos(2 * al) * gs) and close(Z.T @ eta @ Z, 2 * np.sin(2 * al) * S)
ok &= all(close(ann(psi(E, B)).shape[1], d) for E, B, d in [((lambda a, b: (a, np.cross(a, b), 2))(unit(), unit())) for _ in range(20)] + [(unit(), unit(), 0) for _ in range(20)]) and ann(psi(unit() * 2, np.zeros(3))).shape[1] == 3
v = unit(); ok &= ann(psi(v, 2 * v)).shape[1] == 0
report('me-3', ok, 'duality reverses the metric; on the plane turned by a: cos 2a g_sigma and eta = 2 sin 2a diag(sigma); annihilators of mixtures 2 (perpendicular), 0 (else), 3 (pure)')
# me-4
ok = True
for _ in range(50):
    n = unit(); X = np.diag(rng.uniform(.2, 3, 3)); H = np.eye(3) - 2 * np.outer(n, n); M = (X @ H + H @ X) / 2
    for p, c in ((psi(n, 0 * n), 1), (psi(0 * n, n), -1)):
        A = ann(p); W = A @ np.linalg.inv(A[:3]); ok &= close(W[3:], -c * H) and close(c * W.T @ form(X) @ W, M)
    w = np.cross(n, unit()); ok &= sig(M) == (2, 1) and close(M @ n, -(n @ X @ n) * n) and close(w @ M @ w, w @ X @ w)
    inv = np.linalg.matrix_rank(np.hstack([W, D(X) @ W]), tol=1e-7) == 3; ok &= not inv
ok &= np.linalg.matrix_rank(np.hstack([W, D(np.eye(3)) @ W]), tol=1e-7) == 3; X = np.diag([1.5, .5, 1]); n = np.array([1, 1, 0]) / 2 ** .5; H = np.eye(3) - 2 * np.outer(n, n); ok &= close((X @ H + H @ X) / 2, H) and not close(X @ n, (n @ X @ n) * n)
report('me-4', ok, 'electric and magnetic octants along u: same weighted metric (XH + HX)/2, signature (2,1); plane kept only if Xu || u; the example diag(3/2,1/2,1)')
# me-5
ok = True; St = lambda E, B: (E @ E + B @ B) * np.eye(3) - 2 * np.outer(E, E) - 2 * np.outer(B, B)
def Mten(E, B): p = psi(E, B); return np.array([[p @ Gam @ e[i] @ e[j + 3] @ p for j in range(3)] for i in range(3)])
for _ in range(50):
    E, B = rng.normal(size=3), rng.normal(size=3); p = psi(E, B); z = (E + 1j * B) * np.exp(1j * rng.uniform(0, 6)); ok &= close(Mten(E, B), St(E, B)) and close(p @ p / 2, (E @ E + B @ B) / 2) and close([-p @ e[i] @ p / 2 for i in range(3)], np.cross(E, B)) and close(St(z.real, z.imag), St(E, B))
eps = np.zeros((3, 3, 3)); 
for i, j in enumerate(cyc): eps[i, j[0], j[1]] = 1; eps[i, j[1], j[0]] = -1
rows = []   # bilinear maps T_{ij,ab} E_a B_b, symmetric in ij, covariant under so(3), odd under the quarter turn (alternating in a,b)
I = np.eye(3); kr = lambda *m: np.kron(np.kron(np.kron(m[0], m[1]), m[2]), m[3])
for k in range(3): L = eps[k]; rows.append(kr(L, I, I, I) + kr(I, L, I, I) + kr(I, I, L, I) + kr(I, I, I, L))
sw = np.zeros((9, 9)); 
for a in range(3):
    for b in range(3): sw[3 * a + b, 3 * b + a] = 1
cov = np.vstack(rows + [np.kron(sw - np.eye(9), np.eye(9))]); n_all = null_space(cov, rcond=1e-9).shape[1]; n_alt = null_space(np.vstack([cov, np.kron(np.eye(9), sw + np.eye(9))]), rcond=1e-9).shape[1]
report('me-5', ok and (n_all, n_alt) == (2, 0), 'psi^T Gamma e_i e_{j+3} psi = twice the Maxwell stress, energy, energy flow E x B, duality; mixed terms: 2 covariant ones, none after the quarter turn')
# me-6, me-7
ok = True
for q in range(60):
    E, B = rng.normal(size=3), rng.normal(size=3)
    if q % 3 == 0: B = np.cross(E, B); B *= np.linalg.norm(E) / np.linalg.norm(B)
    lam2 = E @ E - B @ B + 2j * E @ B; De = abs(lam2); M = St(E, B); P = np.cross(E, B); ok &= close(np.linalg.eigvalsh(M), sorted([E @ E + B @ B, De, -De]), 1e-8) and close(M @ M, De ** 2 * np.eye(3) + 4 * np.outer(P, P), 1e-8) and (q % 3 == 0) == (np.linalg.matrix_rank(M, tol=1e-6) == 1)
report('me-6', ok, 'eigenvalues 2u, |lam|^2, -|lam|^2; square; rank one exactly for null fields (20 null, 40 other fields)')
ok = True
for _ in range(40):
    x = rng.uniform(.3, 3, 3); X = np.diag(x); fr = np.linalg.qr(rng.normal(size=(3, 3)))[0]; MX = lambda M: (X @ M + M @ X) / 2; ok &= np.linalg.matrix_rank(MX(St(fr[0], fr[1])), tol=1e-9) == 2
    a, b = (x[0] + x[1]) / 2, abs(x[0] - x[1]) / 2; r = (1 - b * b / a / a) ** .5; k, w = np.array([0, 0, 1.]), np.array([1, -1, 0]) / 2 ** .5; ok &= abs(np.linalg.det(MX(St(k, r ** .5 * w)))) < 1e-9 and r < 1
report('me-7', ok, 'unequal clocks: rank two on null fields, and a non-null field with a degenerate form')
# me-8
ok = True; b0 = [vac] + [-g[k] for k in range(3)]
for _ in range(20):
    x = rng.uniform(.2, 2, 3); Bx = sum(x[i] * om[i] for i in range(3)); s = rng.uniform(.1, 2); S = expm(s * Bx / 2); ok &= all(close(S @ b0[i], np.exp(s / 2 * ((2 * x[i - 1] if i else 0) + (sum(x) if i == 0 else -sum(x)))) * b0[i], 1e-7) for i in range(4))
    E, B = rng.normal(size=3), rng.normal(size=3); F = lambda E, B: sum(E[i] * ap[i] + B[i] * am[i] for i in range(3)); ok &= close(S @ F(E, B) @ np.linalg.inv(S), F(np.exp(-s * x) * E, np.exp(s * x) * B), 1e-7)
    y, z = [sum(c * v for c, v in zip(rng.normal(size=4), b0)) for _ in range(2)]; ok &= close(y @ T @ F(E, B) @ z, (S @ y) @ T @ (S @ F(E, B) @ np.linalg.inv(S)) @ (S @ z), 1e-6) and close(F(0 * E, B) @ vac, 0) and close(T @ F(E, B) @ np.eye(8), T @ F(E, B)) and close(y @ T @ F(E, B) @ z, -z @ T @ F(E, B) @ y)
report('me-8', ok, 'rates of the clock boost on the displacement axes and on E and B; the pairing y^T T F y\' is alternating and preserved; magnetic fields annihilate the time axis')
# me-9
ok = True
for n in (1, 2, 3):
    m = 3 * n; en, a_ = clifford(m); cnt = {}; x = rng.uniform(.3, 2, m); L = list(it.product((0, 1), repeat=m)); smp = L if n < 3 else [L[j] for j in rng.choice(512, 24, replace=False)]
    for b in L: cnt[sum(b)] = cnt.get(sum(b), 0) + 1
    ok &= all(cnt[N] == comb(m, N) for N in cnt); Bd = sum(x[j] * np.einsum('ab,ba->a', en[j], en[j + m]) for j in range(m))
    for b in smp:
        j = int(''.join(map(str, b)), 2); s = 1 - 2 * np.array(b); ok &= all(np.abs((en[k] - s[k] * en[k + m])[:, j]).max() < 1e-12 for k in range(m)) and abs(Bd[j] - s @ x) < 1e-9
    # weightings symmetric under permutations: classes of weights (N_1..N_n), antipode N -> 3 - N
    ok &= any(tuple(sorted(c)) == tuple(sorted(3 - k for k in c)) for c in it.product(range(4), repeat=n)) == (n % 2 == 0)
report('me-9', ok, 'rungs 1, 2, 3: octants by their planes, trace, binomial multiplicities; a class of weights fixed by the antipode exists only at rung 2')
# me-10
bv = [e[a] @ e[c] / 2 for a, c in it.combinations(range(6), 2)]; Bm = np.array(b0).T; r4 = [Bm.T @ q @ Bm for q in bv]; d = [np.kron(r, np.eye(4)) + np.kron(np.eye(4), r) for r in r4]
SW = np.zeros((16, 16)); 
for a in range(4):
    for c in range(4): SW[4 * a + c, 4 * c + a] = 1
ok = all(close(q @ SW, SW @ q) for q in d)
def comm(gens, P): U = np.linalg.svd(P)[0][:, :int(round(np.trace(P)))]; R = [U.T @ q @ U for q in gens]; k = U.shape[1]; return null_space(np.vstack([np.kron(q, np.eye(k)) - np.kron(np.eye(k), q.T) for q in R]), rcond=1e-8).shape[1]
As, Sy = (np.eye(16) - SW) / 2, (np.eye(16) + SW) / 2   # Lorentz algebra of the form diag(1,-1,-1,-1) inside sl(4)
co = null_space(np.array([(r.T @ np.diag([1., -1, -1, -1]) + np.diag([1., -1, -1, -1]) @ r).ravel() for r in r4]).T, rcond=1e-9); lz = [sum(c * q for c, q in zip(col, d)) for col in co.T]
ok &= round(np.trace(As)) == 6 and len(lz) == 6 and comm(d, As) == 1 and comm(d, Sy) == 1 and comm(lz, Sy) == 2; hh = np.diag([1., -1, -1, -1]).ravel(); ok &= all(close(q @ hh, 0) for q in lz)
report('me-10', ok, 'M x M = 6 + 10, both irreducible; under the Lorentz algebra 10 = 9 + 1 with the metric as the scalar')
print('all checks pass' if not bad else 'FAILED: ' + ', '.join(bad)); sys.exit(1 if bad else 0)
