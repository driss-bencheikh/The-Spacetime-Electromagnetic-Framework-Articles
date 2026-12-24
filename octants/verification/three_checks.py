"""Checks of the article: three charges and three masses in uniform motion, seen from one point. Metric diag(1,-1,-1,-1).
tc-18: static fields and static tides of two different velocities, polynomials of one degree, do not cancel; those of three velocities in one plane do; four and five random velocities.
tc-19: six worldlines at special positions, exact arithmetic modulo a prime: independent up to order 5; up to order 4 dependent only if all lie in one plane with the point and meet in one event or are parallel."""
import os; os.environ['OPENBLAS_NUM_THREADS'] = '1'
import sys, itertools
import numpy as np
rng = np.random.default_rng(18); G = np.diag([1., -1, -1, -1]); bad = 0
def report(n, ok, txt):
    global bad; bad += not ok; print('PASS' if ok else 'FAIL', f'{n}: {txt}', flush=True)

eps3 = np.zeros((3, 3, 3))
for p in itertools.permutations(range(3)): eps3[p] = round(np.linalg.det(np.eye(3)[list(p)]))
def boost(w): g = np.sqrt(1 + w @ w); L = np.eye(4); L[0, 0] = g; L[0, 1:] = L[1:, 0] = w; L[1:, 1:] += np.outer(w, w) / (1 + g); return L
def harmonics(n):                              # harmonic polynomials of degree n: monomials and coefficients
    mons = [(i, j, n - i - j) for i in range(n + 1) for j in range(n + 1 - i)]; low = [(i, j, n - 2 - i - j) for i in range(n - 1) for j in range(n - 1 - i)]; A = np.zeros((len(low), len(mons)))
    for c, m in enumerate(mons):
        for k in range(3):
            if m[k] > 1: q = list(m); q[k] -= 2; A[low.index(tuple(q)), c] += m[k] * (m[k] - 1)
    return mons, np.linalg.svd(A)[2][len(low):] if low else np.eye(len(mons))
def derivatives(mons, X, order):
    out = []
    for idx in itertools.product(range(3), repeat=order):
        r = np.zeros((len(X), len(mons)))
        for c, m in enumerate(mons):
            q, f = list(m), 1
            for i in idx: f *= q[i]; q[i] -= 1
            if f: r[:, c] = f * np.prod([X[:, k]**q[k] for k in range(3)], axis=0)
        out.append(r)
    return np.array(out).reshape((3,) * order + (len(X), len(mons)))
def cancel(ws, n, spin):                       # number of relations between the fields (spin 1) or tides (spin 2) of potentials of degree n, each static for its own velocity
    P = rng.normal(size=(40, 4)); mons, V = harmonics(n); cols = []
    for w in ws:
        L = boost(w); D = derivatives(mons, np.linalg.solve(L, P.T).T[:, 1:], spin) @ V.T; M = G @ L @ G
        if spin == 1: F = np.zeros((4, 4) + D.shape[1:]); F[0, 1:] = D; F[1:, 0] = -D; T = np.einsum('abxy,ea,fb->efxy', F, M, M)
        else: C = np.zeros((4,) * 4 + D.shape[2:]); C[0, 1:, 0, 1:] = C[1:, 0, 1:, 0] = D; C[0, 1:, 1:, 0] = C[1:, 0, 0, 1:] = -D; C[1:, 1:, 1:, 1:] = -np.einsum('abm,cdn,mnxy->abcdxy', eps3, eps3, D); T = np.einsum('abcdxy,ea,fb,gc,hd->efghxy', C, M, M, M, M, optimize=True)
        cols.append(T.reshape(-1, T.shape[-1]))
    A = np.concatenate(cols, 1); s = np.linalg.svd(np.linalg.qr(A / np.linalg.norm(A, axis=0))[1], compute_uv=False); return int((s < 1e-9).sum()), s[s > 1e-9].min()
r = lambda: rng.normal(size=3) * .7; z = np.array([.48, .6, .64]); gap = 1; two = {}
for spin in (1, 2):
    two[spin] = []
    for n in range(spin, 8 - spin): c, s = cancel([r(), r()], n, spin); two[spin].append(c); gap = min(gap, s)
pl = [cancel([0 * z, z, -.5 * z], n, 1)[0] for n in (3, 4, 5)]; more = [cancel([r() for _ in range(n)], n, 1) for n in (3, 4, 5)]
report('tc-18', two == {1: [1, 0, 0, 0, 0, 0], 2: [1, 0, 0, 0]} and pl == [2, 2, 2] and all(c == 0 for c, _ in more), f"relations between two frames, degrees 1 to 6 for fields and 2 to 5 for tides: {two[1]}, {two[2]}, smallest nonzero singular value {gap:.0e}; three velocities in a plane, degrees 3 to 5: {pl}; n random velocities, degree n = 3, 4, 5: {[c for c, _ in more]}, smallest singular value " + ', '.join(f"{s:.0e}" for _, s in more))

p = 2147483549                                 # a prime = 1 mod 4; all integers below are residues in int64
inv = lambda a: pow(int(a) % p, p - 2, p); im = next(x for x in (pow(g, (p - 1) // 4, p) for g in range(2, 50)) if x * x % p == p - 1); mul = lambda a, b: a % p * (b % p) % p
xi, et, e2 = (rng.integers(1, p, size=(2, 24)) for _ in range(3))
def null(x, y): a, b, c, d = mul(x[0], y[0]), mul(x[1], y[1]), mul(x[0], y[1]), mul(x[1], y[0]); return np.array([a + b, c + d, mul(np.full(24, im), c - d), a - b]) % p   # 2 xi eta as a vector
n1, n2 = null(xi, et), null(xi, e2); sg = np.array([1, -1, -1, -1])
dot = lambda A, n: sum(mul((A[:, i] * sg[i])[:, None], n[i][None]) for i in range(4)) % p
half, M = inv(2), 6; PR = rng.integers(0, p, size=(M, 24, 6))
def features(u, z, spin):                      # Taylor coefficients of N^spin q^(-spin-1/2) along the null lines, up to a factor for each worldline, then six random combinations for each order
    d = lambda a, b: (a * b * sg).sum(1); q0 = (d(u, z)**2 - d(u, u) * d(z, z)) % p; iq = np.array([inv(x) for x in q0])[:, None]; a, b = dot(u, n1), dot(z, n1); N = (mul(b, dot(u, n2)) - mul(dot(z, n2), a)) % p
    if spin == 2: N = mul(N, N)
    X = mul((mul(d(u, z)[:, None], a) - mul(d(u, u)[:, None], b)) % p, iq); Y = mul(mul(a, a), iq); k = (spin + half) % p; C = [np.ones_like(X), mul(np.full_like(X, -2 * k % p), X)]
    for l in range(2, M): C.append(mul((mul(np.full_like(X, -2 * (l + k - 1) % p), mul(X, C[-1])) - mul(np.full_like(X, (l + 2 * k - 2) % p), mul(Y, C[-2]))) % p, np.full_like(X, inv(l))))
    f = np.array([sum(mul(mul(N, c)[:, i][:, None], PR[l, i][None]) for i in range(24)) % p for l, c in enumerate(C)]); return np.cumsum(f, axis=0) % p   # (order, worldline, 6)
def singular(A):                               # which 6 x 6 matrices are singular modulo p
    A = A.copy(); ix = np.arange(len(A)); out = np.zeros(len(A), bool)
    for c in range(6):
        v = (A[:, c:, c] != 0).argmax(1) + c; out |= A[ix, v, c] == 0; t = A[ix, c].copy(); A[ix, c] = A[ix, v]; A[ix, v] = t
        for s in range(c + 1, 6): A[:, s] = (mul(A[:, s], A[:, c, c][:, None]) - mul(A[:, c], A[:, s, c][:, None])) % p
    return out
prim = lambda v: tuple(int(x) for x in (lambda w: w * (1 if w[np.nonzero(w)[0][0]] > 0 else -1))(v // np.gcd.reduce(v)))
U = np.array([u for u in itertools.product(range(1, 5), range(-2, 3), range(-2, 3), range(-1, 2)) if u[0]**2 > u[1]**2 + u[2]**2 + u[3]**2 and np.gcd.reduce(u) == 1])
def pool(kind):                                # 18 different worldlines z + s u, none of them through the point 0
    d = rng.integers(2, 4) + 1; us = U[~U[:, d:].any(1)]; out = {}
    if 'plane' in kind: us = np.array([(a, b, 0, 0) for a in range(1, 7) for b in range(1 - a, a) if np.gcd(a, b) == 1])
    if 'three' in kind: us = us[rng.choice(len(us), 3, replace=False)]
    if 'two' in kind: us = us[rng.choice(len(us), 2, replace=False)]
    E = np.r_[rng.integers(-2, 3, size=d), np.zeros(4 - d, int)]
    if kind == 'event plane': E[2:] = 0
    for _ in range(1500):
        u = us[rng.integers(len(us))]; w = np.r_[rng.integers(-2, 3, size=d), np.zeros(4 - d, int)]
        if kind == 'line plane': w[2:] = 0
        if 'event' in kind: w = E
        if kind == 'light': w = np.array([1, 1, 0, 0]) * rng.integers(-3, 4)
        B = np.array([u[a] * w[b] - u[b] * w[a] for a, b in itertools.combinations(range(4), 2)])
        if B.any(): out[tuple(u), tuple(B)] = u, w, prim(B)
        if len(out) == 18: break
    return list(out.values())
def exception(S):
    if len({b for _, _, b in S}) > 1: return False
    k = 1 + int(np.nonzero(S[0][2][:3])[0][0]); return np.linalg.matrix_rank(np.array([[u[k], -u[0], u[0] * w[k] - u[k] * w[0]] for u, w, _ in S])) < 3
kinds = ('any', 'event', 'three', 'three plane', 'two', 'light', 'event plane', 'line plane'); num = dict.fromkeys(kinds, 0); types = {}; b5 = b4 = exc = 0; same = True; sub0 = np.array(list(itertools.combinations(range(18), 6)))
for it in range(48):
    kind = kinds[it % 8]; L = [];
    for _ in range(20): L = L if len(L) > 13 else pool(kind)
    sub = sub0[(sub0 < len(L)).all(1)]; sub = sub[rng.permutation(len(sub))[:3000]]; u, w = np.array([a for a, _, _ in L]), np.array([b for _, b, _ in L]); num[kind] += len(sub)
    vel = np.unique(u, axis=0, return_inverse=True)[1].reshape(-1)
    for s in sub[:400]: t = tuple(sorted(np.unique(vel[s], return_counts=True)[1].tolist(), reverse=True)); types[t] = types.get(t, 0) + 1
    ex = np.array([exception([L[i] for i in s]) for s in sub]) if len({b for _, _, b in L}) < len(L) else np.zeros(len(sub), bool); exc += int(ex.sum())
    for spin in (1, 2):
        F = features(u, w, spin); b5 += int(singular(F[5][sub]).sum()); s4 = singular(F[4][sub]); b4 += int(s4.sum()); same &= bool((s4 == ex).all())
report('tc-19', b5 == 0 and same and exc > 100 and len(types) == 11 and min(num.values()) > 5000, f"six worldlines, charges and masses, {sum(num.values())} sets of {len(kinds)} kinds, all {len(types)} ways to repeat velocities: dependent up to order 5: {b5}; up to order 4: {b4} = 2 x {exc}, exactly the exceptions in the plane")
sys.exit(bad > 0)
