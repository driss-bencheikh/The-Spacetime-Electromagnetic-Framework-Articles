"""Checks of the article: the canonical structure, the frame of the measure, and conditions of the bounds. X = (x, y), eta = diag(1,1,1,-1,-1,-1), G(x, y) = (-y, x).
st-1: on the motions X' = -kappa G X the canonical form and the energy of the split theory are zero.   st-2: constant forms invariant under common rotations: one, the matrix G; with it the flow gives the energy E_6; without rotations there are nine.
st-3: a turning b = diag(A, B) keeps the canonical form exactly for A = B; the charge of the split interior becomes p . J0 y.   st-4: a carried measure: constant energy, growing coordinates.
st-5: charged body in a constant electric field: energy ratio cosh((g - 2) a tau).   st-6: networks with one repulsive pair: sharp bound with the pseudoinverse.   st-7: exchange of quanta at strong coupling and low speed: the integrated phase, not its first order.
"""
import sys
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.linalg import null_space
rng = np.random.default_rng(12); bad = 0; I3 = np.eye(3); Z = np.zeros((3, 3)); eta = np.diag([1., 1, 1, -1, -1, -1]); G = np.block([[Z, -I3], [I3, Z]])
def report(n, ok, txt):
    global bad; bad += not ok; print(('PASS ' if ok else 'FAIL ') + n + ': ' + txt, flush=True)
def skew(v): return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
def two(A, B): return np.block([[A, Z], [Z, B]])
# st-1: tangent vectors (dX, dpi) of the space of motions in the phase space of the split theory
d = e = 0.
for _ in range(50):
    mu, k = rng.uniform(.3, 3, 2); X, U, V = rng.normal(size=(3, 6)); pi = lambda X: mu * eta @ (-k * G @ X)
    d = max(d, abs(U @ pi(V) - V @ pi(U))); e = max(e, abs(pi(X) @ eta @ pi(X) / (2 * mu) + mu * k * k * X @ eta @ X / 2))
report('st-1', d < 1e-12 and e < 1e-12, f'canonical form of the split theory on pairs of motions at most {d:.0e}, energy at most {e:.0e}')
# st-2
ant = [np.outer(a, b) - np.outer(b, a) for i, a in enumerate(np.eye(6)) for b in np.eye(6)[:i]]
def forms(gens): n = null_space(np.array([np.concatenate([(g.T @ O + O @ g).ravel() for g in gens]) for O in ant]).T); return [sum(c * O for c, O in zip(v, ant)) for v in n.T]
rot = [two(skew(v), skew(v)) for v in I3]; f, g = forms(rot), forms([G]); O = f[0] / f[0][3, 0]; K = (-G).T @ (-O)
report('st-2', len(f) == 1 and np.allclose(O, G) and len(g) == 9 and np.allclose(K, np.eye(6)), f'forms invariant under common rotations: {len(f)}, the matrix G; its Hamiltonian matrix is the unit matrix; forms kept by the flow alone: {len(g)}')
# st-3
r = []
for _ in range(20):
    a, b = rng.normal(size=(2, 3)); L = lambda A, B: -(two(skew(A), skew(B)) + G); r.append([np.linalg.norm(M.T @ G + G @ M) for M in (L(a, b), L(a, a))] + [np.linalg.norm(L(a, b) + L(a, b).T)])
r = np.array(r); q = 0.
for _ in range(20): mu, k = rng.uniform(.3, 3, 2); X = rng.normal(size=6); J0 = skew(I3[2]); q = max(q, abs(mu * (-k * G @ X) @ eta @ two(J0, Z) @ X - (-mu * k * X[:3]) @ J0 @ X[3:]))
report('st-3', r[:, 0].min() > .1 and r[:, 1].max() < 1e-12 and r[:, 2].max() < 1e-12 and q < 1e-12, f'change of the canonical form: independent turnings at least {r[:, 0].min():.1f}, equal ones {r[:, 1].max():.0e}; the length is kept by both ({r[:, 2].max():.0e}); charge function = p . J0 y to {q:.0e}')
# st-4, st-5: one time and one space, D = d/dtau + s K
K2 = np.array([[0, 1.], [1, 0]]); h = np.diag([1., -1])
def flow(s, z, T): return solve_ivp(lambda t, z: np.r_[z[2:] - s * K2 @ z[:2], -z[:2] - s * K2 @ z[2:]], (0, T), z, rtol=1e-11, atol=1e-13, method='DOP853').y[:, -1]
def boost(w): return np.array([[np.cosh(w), np.sinh(w)], [np.sinh(w), np.cosh(w)]])
def en(z, w): g = h @ boost(w) @ h @ boost(-w); return (z[2:] @ g @ z[2:] + z[:2] @ g @ z[:2]) / 2
z = flow(.3, [1, -1, 0, 0], 4 * np.pi); a = en(z, -.3 * 4 * np.pi) / en(np.array([1., -1, 0, 0]), 0); b = np.linalg.norm(z) / np.sqrt(2)
report('st-4', abs(a - 1) < 1e-7 and abs(b / np.exp(1.2 * np.pi) - 1) < 1e-7, f'boost 0.3 for the time 4 pi: energy of the carried measure times {a:.6f}, coordinates times {b:.2f} = exp(1.2 pi)')
w = max(abs(en(flow(-gy / 2 * .05, [1, 0, 0, 0], T), .05 * T) / .5 / np.cosh((gy - 2) * .05 * T) - 1) for gy in (0, 1, 2, 3) for T in (20, 50, 80))
report('st-5', w < 1e-7, f'gyromagnetic ratios 0, 1, 2, 3, three times: energy ratio = cosh((g - 2) a tau) to {w:.0e}; at a tau = 4: {np.cosh(4):.1f} for g = 1, {np.cosh(8):.0f} for g = 0')
# st-6
n = 0; top = 0.; low = 1.
while n < 200:
    N = rng.integers(3, 6); W = np.triu(rng.uniform(.2, 2, (N, N)), 1); W[0, 1] = -rng.uniform(.05, .6); W += W.T; Lam = np.diag(W.sum(1)) - W; ev = np.linalg.eigvalsh(Lam)
    if np.sort(ev)[0] < -1e-10 or np.sort(ev)[1] < 1e-3: continue
    n += 1; c = np.zeros(N); c[0], c[1] = 1, -1; P = np.linalg.pinv(Lam); R = c @ P @ c; y = rng.normal(size=(N, 200)); top = max(top, ((c @ y) ** 2 / (np.einsum('ij,ik,kj->j', y, Lam, y) * R)).max()); v = P @ c; low = min(low, (c @ v) ** 2 / (v @ Lam @ v * R))
report('st-6', top <= 1 + 1e-9 and abs(low - 1) < 1e-9, f'{n} networks of 3 to 5 bodies with a repulsive pair: bound never exceeded (largest ratio {top:.3f}), reached to {abs(low - 1):.0e}')
# st-7
def frac(g0, v):
    T = 40 / v; g = lambda t: g0 / (1 + (v * t) ** 2); y = solve_ivp(lambda t, y: [y[2], y[3], -y[0] - g(t) * y[1], -y[1] - g(t) * y[0]], (-T, T), [1, 0, 0, 0], rtol=1e-9, atol=1e-10, method='DOP853').y[:, -1]
    q = quad(lambda t: np.sqrt(1 + g(t)) - np.sqrt(1 - g(t)), -T, T, limit=500, points=[0])[0]; return (y[1] ** 2 + y[3] ** 2) / (y @ y), np.sin(q / 2) ** 2, np.sin(g0 * np.arctan(v * T) / v) ** 2
rows = [frac(.8, .05), frac(.7, .05), frac(.6, .05)]; A = np.array(rows)
report('st-7', np.abs(A[:, 0] - A[:, 1]).max() < .02 and np.abs(A[:, 0] - A[:, 2]).max() > .1, 'speed 0.05, strengths 0.8, 0.7, 0.6: part exchanged ' + ', '.join(f'{x:.3f}' for x in A[:, 0]) + '; integrated phase ' + ', '.join(f'{x:.3f}' for x in A[:, 1]) + '; first order ' + ', '.join(f'{x:.3f}' for x in A[:, 2]))
print(f'{7 - bad} PASS, {bad} FAIL'); sys.exit(bad > 0)
