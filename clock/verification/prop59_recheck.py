"""Second test of Proposition 5.9 (four directions). Not one of the 87 checks of the document: it repeats new-12 by another method.
It never uses the conditions (*) of the proof. It only boosts the energy density
    2w = Re(F^+ X F) + Re(F^T K F),   X -> O X O^T,   K -> conj(O) K O^T,
and reads off numerically which laws have no part that grows with the speed. Boosts go forward along each direction d only, because -d is
another direction. Usage: python3 prop59_recheck.py (about a second)."""
import sys
import numpy as np
rng = np.random.default_rng(7); ok_all = []
def report(ok, text): ok_all.append(bool(ok)); print(('PASS ' if ok else 'FAIL ') + text)
unit = lambda v: np.array(v, float) / np.linalg.norm(v)
def boost(d, z):                                  # rotation about d through the imaginary angle i z
    c = np.array([[0, -d[2], d[1]], [d[2], 0, -d[0]], [-d[1], d[0], 0]]); P = np.outer(d, d)
    return P + np.cosh(z) * (np.eye(3) - P) + 1j * np.sinh(z) * c
S = np.hstack([np.eye(3), 1j * np.eye(3)])        # F = S u with u = (Re F, Im F)
def seen(X, K, d, z):                             # real symmetric 6x6 matrix of 2w for the observer with rapidity z along d
    O = boost(d, z); Q = (S.conj().T @ (O @ X @ O.T) @ S).real + (S.T @ (O.conj() @ K @ O.T) @ S).real; return (Q + Q.T) / 2
low = lambda X, K, d, z: np.linalg.eigvalsh(seen(X, K, d, z))[0]
laws = []                                         # the 36 real coefficients
for a in range(3):
    for b in range(3):
        for c in (1, 1j): e = np.zeros((3, 3), complex); e[a, b] = c; laws += [(e, 0 * e), (0 * e, e)]
zz = np.linspace(-1.2, 1.2, 5); V = np.array([[np.exp(k * z) for k in (2, 1, 0, -1, -2)] for z in zz])
def growing(d):                                   # law -> coefficients of e^{2z} and e^{z} in the energy density
    return np.array([np.linalg.solve(V, np.array([seen(X, K, d, z).ravel() for z in zz]))[:2].ravel() for X, K in laws]).T
def free(ds):                                     # laws without a growing part for all directions of ds
    A = np.vstack([growing(d) for d in ds]); _, s, Vt = np.linalg.svd(A); r = int((s > 1e-9 * s[0]).sum()); return 36 - r, Vt[r:]
def extra(ker):                                   # a law of the kernel with K != 0, |K| = 1
    for k in ker:
        K = sum(c * l[1] for c, l in zip(k, laws))
        if np.linalg.norm(K) > 1e-6: return K / np.linalg.norm(K)
d = [unit(rng.normal(size=3)) for _ in range(6)]; one = np.eye(3); up = np.linspace(0, 12, 49)
n = [free(d[:k])[0] for k in (1, 2, 3, 4, 5)]
report(n == [24, 12, 4, 2, 2], f"random directions: {n} free coefficients for 1 to 5 directions; from four on only Maxwell's law and the axion term")
K = extra(free(d[:3])[1]); g = min(low(one, .01 * K, x, z) for x in d[:3] for z in up); f = [low(one, .01 * K, d[3], z) for z in up]
report(g > .98 and min(f) < -1, f"a law for three of them, admixture 1%: 2w >= {g:.3f} for rapidities 0 to 12 along these three; along the fourth it is negative from rapidity {up[np.argmax(np.array(f) < 0)]:.2f} on")
a = unit(rng.normal(size=3)); u = unit(np.cross(a, [1, 2, 3.])); v = np.cross(a, u)
for h, name in ((0., 'great circle'), (.6, 'small circle')):
    circ = lambda t: h * a + np.sqrt(1 - h * h) * (np.cos(t) * u + np.sin(t) * v)
    m = [free([circ(t) for t in (.3, 1.1, 2.6, 3.9, 5.5, 6.)[:k]]) for k in (3, 4, 5, 6)]; K = extra(m[-1][1]); T = np.linspace(0, 2 * np.pi, 60)
    C = max(abs(np.linalg.eigvalsh(seen(0 * K, K, circ(t), z))).max() for t in T for z in up); w = min(low(one, .5 / C * K, circ(t), z) for t in T for z in up)
    o = min(low(one, .5 / C * K, unit(a + .2 * u), z) for z in up)
    a0, n1 = h / np.sqrt(1 - h * h), a / np.sqrt(1 - h * h); Ka = (a0 * a0 + .5) * one - np.outer(n1, n1) + 1j * a0 * np.cross(one, n1)
    # X = 1, K = x Ka with real x is (1 - x/2) times Maxwell's law of the metric g^{mn} = h^{mn} - c a^m a^n of the proof, c = x/(1 - x/2)
    e = np.linalg.norm(K - np.vdot(Ka, K) / np.vdot(Ka, Ka) * Ka)
    report([x[0] for x in m] == [4] * 4 and w > .49 and o < 0 and e < 1e-6, f"{name}: 4 free coefficients for 3, 4, 5 and 6 directions; a law other than Maxwell's has 2w >= {w:.3f} for all of them at rapidities 0 to 12, and is negative for some observers off the circle; its K is, up to a complex factor, that of the metric g of the proof (error {e:.0e})")
sys.exit(0 if all(ok_all) else 1)
