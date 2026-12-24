"""Checks new-1 to new-18: statements of the paper that go beyond the earlier scripts. numpy, scipy, sympy; about half a minute.
Fields: f = B + iE; laws <F',F> = -Re(f'^T X f) - Re(f'^* K f) with arbitrary complex 3x3 matrices X, K (36 real coefficients)."""
import itertools, sys, os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, sympy as sp
from scipy.linalg import expm, null_space
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from multiprocessing import Pool
h4 = np.diag([1., -1, -1, -1]); P2 = list(itertools.combinations(range(4), 2)); ev = np.linalg.eigvalsh
G3 = [np.array(m, float) for m in ([[0,0,0],[0,0,-1],[0,1,0]], [[0,0,1],[0,0,0],[-1,0,0]], [[0,-1,0],[1,0,0],[0,0,0]])]
rot = lambda c: expm(sum(ci*g for ci, g in zip(c, G3)))                                                        # SO(3,C)
cross = lambda xi: np.array([[xi @ np.cross(np.eye(3)[i], np.eye(3)[j]) for j in range(3)] for i in range(3)])     # a^T cross(xi) b = xi.(a x b)
def tensor(E, B): F = np.zeros((4, 4)); F[0, 1:] = E; F[1, 2], F[2, 3], F[3, 1] = -B[2], -B[0], -B[1]; return F - F.T   # F_0i = E_i, F_ij = -eps_ijk B_k
def fields(F): return np.array([F[0, 1], F[0, 2], F[0, 3]]), np.array([-F[2, 3], -F[3, 1], -F[1, 2]])
def lorentz(rng, z):
    K = np.zeros((4, 4)); b = rng.normal(size=3); b *= rng.uniform(0, z)/np.linalg.norm(b); K[0, 1:] = b; K[1:, 0] = b
    a = rng.normal(size=3); K[1:, 1:] += np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return expm(K)
pair = lambda X, K, g, f: -(g @ X @ f).real - (g.conj() @ K @ f).real
def DH(X, K, f):                                                                                             # D, H from the pairing E'.D - B'.H
    D = np.array([pair(X, K, 1j*v, f) for v in np.eye(3)]); H = -np.array([pair(X, K, v + 0j, f) for v in np.eye(3)]); return D, H
cm = lambda rng: rng.normal(size=(3, 3)) + 1j*rng.normal(size=(3, 3))

def new1():
    rng = np.random.default_rng(101); err = 0
    for _ in range(60):
        X, K = cm(rng), cm(rng); E, B = rng.normal(size=(2, 3)); f = B + 1j*E; D, H = DH(X, K, f)
        err = max(err, abs(.5*(E@D + B@H) - .5*(f.conj()@X@f).real - .5*(f@K@f).real))                        # energy density
        L = lorentz(rng, 1.5); cols = []
        for v in np.concatenate([np.eye(3), 1j*np.eye(3)]): E1, B1 = fields(L.T@tensor(v.imag, v.real)@L); cols.append(B1 + 1j*E1)
        O = np.array(cols[:3]).T; err = max(err, abs(np.array(cols[3:]).T - 1j*O).max(), abs(O.T@O - np.eye(3)).max(), abs(np.linalg.det(O) - 1))   # f -> O f, O in SO(3,C)
        g = rng.normal(size=3) + 1j*rng.normal(size=3); err = max(err, abs(pair(X, K, g, f) - pair(O@X@O.T, O.conj()@K@O.T, O@g, O@f)))
    return 1, err < 1e-9, "energy density w = Re(f*Xf)/2 + Re(f^T K f)/2; Lorentz matrices act on f by SO(3,C), X -> OXO^T, K -> O'KO^T with O' the conjugate (60 random laws, largest error below 1e-9)"

def new2():
    rng = np.random.default_rng(102); pts = [(rng.normal(size=3) + 1j*rng.normal(size=3), rng.normal(size=3) + 1j*rng.normal(size=3)) for _ in range(90)]; M = np.eye(9).reshape(9, 3, 3)
    rows = lambda Xs, Ks: np.array([[pair(X, 0*X, g, f) for g, f in pts] for X in Xs] + [[pair(0*K, K, g, f) for g, f in pts] for K in Ks])
    allr = np.linalg.matrix_rank(rows([c*m for c in (1, 1j) for m in M], [c*m for c in (1, 1j) for m in M]))
    sy = [np.outer(a, b) + np.outer(b, a) for a, b in itertools.combinations_with_replacement(np.eye(3), 2)]; an = [np.outer(a, b) - np.outer(b, a) for a, b in itertools.combinations(np.eye(3), 2)]
    lag = np.linalg.matrix_rank(rows([c*m for c in (1, 1j) for m in sy], [m + 0j for m in sy] + [1j*m for m in an])); return 2, (allr, lag) == (36, 21), f"X and K are all local linear laws: rank {allr}; those with a Lagrangian (X symmetric, K Hermitian): rank {lag}"

def new3():
    rng = np.random.default_rng(103); basis = [tensor(*np.split(v, 2)) for v in np.eye(6)]; flip = np.diag([1., 1, 1, -1, -1, -1]); Max = flip; Ax = np.block([[np.zeros((3, 3)), np.eye(3)], [np.eye(3), np.zeros((3, 3))]])
    Ts = np.array([np.array([np.concatenate(fields(L.T@F@L)) for F in basis]).T for L in (lorentz(rng, 4) for _ in range(2500))])
    def low(M): Q = np.einsum('aji,jk,akl->ail', Ts, M, Ts)@flip; return np.linalg.eigvalsh((Q + Q.transpose(0, 2, 1))/2)[:, 0].min()/2
    a, b = low(Max), low(Max + .8*Ax); neg = [0, 0]
    for i in range(80):
        A = rng.normal(size=(6, 6)); A = (A - A.T)/2 if i % 2 else A; A *= .05/np.linalg.norm(A); neg[i % 2] += low(Max + A) < -1e-9
    return 3, abs(a - .5) < 1e-6 and abs(b - .5) < 1e-6 and neg == [40, 40], f"laws as 6x6 matrices, observers as Lorentz matrices (2500): Maxwell with and without axion term has least energy {a:.3f}, {b:.3f}; changed by 5 per cent, {neg[0]} of 40 general laws and {neg[1]} of 40 pure skewon laws have negative energy for some observer"

def new4():
    rng = np.random.default_rng(104); err = 0; bad = [0, 0]
    for _ in range(150):
        xi = rng.normal(size=3) + 1j*rng.normal(size=3); xi *= 10**rng.uniform(-3, -1)/np.linalg.norm(xi); X = np.eye(3) + cross(xi); E, B = rng.normal(size=(2, 3)); f = B + 1j*E
        err = max(err, abs(.5*(f.conj()@X@f).real - .5*(E@E + B@B) - xi.imag@np.cross(E, B)))                 # w = x_r(E^2+B^2)/2 + Im xi.(E x B)
        d = rng.normal(size=3); d /= np.linalg.norm(d); z = rng.uniform(-2, 2); per = xi - (d@xi)*d; s1 = (d@xi)*d + np.cosh(z)*per + 1j*np.sinh(z)*np.cross(d, per); O = rot(1j*z*d)
        err = max(err, abs(O@xi - s1).max(), abs(O@X@O.T - np.eye(3) - cross(O@xi)).max()); worst = 9.
        for d in rng.normal(size=(10, 3)): worst = min(worst, 1 - np.linalg.norm((rot(9j*d/np.linalg.norm(d))@xi).imag))     # least w at |E| = |B| = 1
        bad[0] += worst < 0
        m = cm(rng); K = (m - m.conj().T)/2; K *= 10**rng.uniform(-3, -1)/np.linalg.norm(K); worst = 9.
        for d in rng.normal(size=(10, 3)): O = rot(9j*d/np.linalg.norm(d)); worst = min(worst, 1 - abs(np.diag(O.conj()@K@O.T)).max())
        bad[1] += worst < 0
    return 4, err < 1e-8 and bad == [150, 150], f"antisymmetric part of X: w = x_r(E^2+B^2)/2 + Im xi.(E x B), and Im(O xi) grows without bound under boosts: {bad[0]} of 150 such laws and {bad[1]} of 150 with an anti-Hermitian K of size 0.001 to 0.1 have negative energy for some observer"

def cl33():
    I2, sx, sz, ep = np.eye(2), np.array([[0, 1.], [1, 0]]), np.diag([1., -1]), np.array([[0, 1.], [-1, 0]]); k3 = lambda a, b, c: np.kron(a, np.kron(b, c))
    return [k3(sx, I2, I2), k3(sz, sx, I2), k3(sz, sz, sx), k3(ep, I2, I2), k3(sz, ep, I2), k3(sz, sz, ep)]
def vec(e, M): return np.array([np.trace(M@g)/8*s for g, s in zip(e, [1, 1, 1, -1, -1, -1])])                    # M = sum v_i e_i

def new5():
    rng = np.random.default_rng(105); e = cl33(); bi = [e[i]@e[j] for i, j in itertools.combinations(range(6), 2)]; found = {}; ok = True; err = 0
    for t in range(90):
        dimW = 2 + t % 2; base = [0, 3, 4][:dimW] if t % 4 < 2 else [3, 0, 1][:dimW]; rest = [i for i in range(6) if i not in base]
        S = expm(.3*sum(c*bi[k] for k, c in enumerate(rng.normal(size=15)))); Si = np.linalg.inv(S); w = [S@e[i]@Si for i in base]                      # tilted W
        # positive forms for which m^-1 n is self-adjoint: start from the standard one, move it with the commutant (bivectors of the complement, complex phases)
        A0 = np.eye(8); g = expm(.4*sum(c*e[i]@e[j] for (i, j), c in zip(itertools.combinations(rest, 2), rng.normal(size=9)))) @ expm(1j*.3*rng.normal()*np.eye(8)); H = Si.T@g.conj().T@A0@g@Si
        if t % 3 == 2:                                                                                                  # a generic positive form with the same property: average over the group of m^-1 n
            r = rng.normal(size=(8, 8)) + 1j*rng.normal(size=(8, 8)); H0 = np.eye(8) + .3*(r@r.conj().T)/8; Xs = [np.linalg.inv(e[base[0]])@e[b] for b in base[1:]]
            el = [np.eye(8)] + Xs + ([Xs[0]@Xs[1]] if len(Xs) == 2 else []); H = Si.T@sum(q.conj().T@H0@q for q in el)@Si
        beta = H@np.linalg.inv(w[0]); As = [beta@x for x in w]; ok &= ev(As[0])[0] > 0 and all(abs(a - a.conj().T).max() < 1e-8 for a in As)      # a positive law on W
        rows = np.array([np.concatenate([(q.T@a + a@q).ravel() for a in As]) for q in bi]); rows = np.concatenate([rows.real, rows.imag], 1); N = null_space(rows.T, rcond=1e-9)
        for c in N.T:
            q = sum(x*b for x, b in zip(c, bi)); err = max(err, max(np.abs(q@x - x@q).max() for x in w)/np.linalg.norm(c))                            # b w = 0
            al = rng.normal(); Q = q + 1j*al*np.eye(8); err = max(err, max(abs(Q.conj().T@a + a@Q).max() for a in As))                                 # a phase is always allowed
        found.setdefault((dimW, 'generic' if t % 3 == 2 else 'special'), set()).add(N.shape[1])
    return 5, ok and err < 1e-7 and max(found[(2, 'special')]) == 2, f"positive laws with real or complex matrices on tilted planes and three-spaces: every bivector charge annihilates W, a phase changes nothing (dimensions of the charge algebra by dim W: { {k: sorted(v) for k, v in found.items()} })"

def new6():
    """The field equations of the family with couplings kappa, lambda from the Lagrangian; the closed equation for F_mu nu is an identity for every kappa, lambda."""
    K, Lm = sp.symbols('kappa lambda', real=True); q = sp.symbols('q0:4', real=True); p = sp.symbols('p1:3', real=True); A = sp.symbols('A0:6'); Ab = sp.symbols('Ab0:6'); et = [1, -1, -1, -1]; k = list(q) + list(p)
    F = lambda a, M, N, s: s*sp.I*(k[M]*a[N] - k[N]*a[M]); L = 0                                                   # A e^{i(qx+py)} and its conjugate: L is bilinear
    for m, n in itertools.product(range(4), repeat=2): L -= sp.Rational(1, 2)*et[m]*et[n]*F(A, m, n, 1)*F(Ab, m, n, -1)
    for m, a in itertools.product(range(4), (4, 5)): L -= K*et[m]*F(A, m, a, 1)*F(Ab, m, a, -1)
    L -= Lm*F(A, 4, 5, 1)*F(Ab, 4, 5, -1); eq = [sp.expand(sp.diff(L, b)) for b in Ab]                           # dL/dA_bar^nu = J^nu
    J = [sum(et[m]*sp.I*k[m]*F(A, m, n, 1) for m in range(4)) + K*sum(sp.I*k[a]*F(A, a, n, 1) for a in (4, 5)) for n in range(4)]
    ok = all(sp.expand(eq[n]*et[n] - J[n]) == 0 for n in range(4)); wave = -q[0]**2 + sum(x**2 for x in q[1:]) - K*(p[0]**2 + p[1]**2)
    ok &= all(sp.expand(wave*F(A, m, n, 1) - sp.I*(k[m]*J[n] - k[n]*J[m])) == 0 for m, n in itertools.combinations(range(4), 2))
    return 6, ok, "the field equation d^mu F_mu nu + kappa d_a F_a nu = J_nu follows from the Lagrangian, and (d_t^2 - Laplace_x + kappa Laplace_y) F_mu nu = d_mu J_nu - d_nu J_mu is an identity for all kappa, lambda (symbolic)"

def new7():
    rng = np.random.default_rng(107); worst = 0; info = []
    for K, Lm in ((1., 1.), (.5, 2.), (2., .3), (.7, -1.), (-1., 1.)):
        k, p, j = rng.normal(size=3)*.5, rng.normal(size=2)*1.2, rng.normal(size=3); T = 2.
        s = lambda t: (np.sin(np.pi*t/T)**6 if 0 < t < T else 0.); ds = lambda t: (6*np.sin(np.pi*t/T)**5*np.cos(np.pi*t/T)*np.pi/T if 0 < t < T else 0.)
        dds = lambda t: ((np.pi/T)**2*(30*np.sin(np.pi*t/T)**4*np.cos(np.pi*t/T)**2 - 6*np.sin(np.pi*t/T)**6) if 0 < t < T else 0.)
        Ji = lambda t: j*ds(t); J0 = lambda t: 1j*(k@j)*s(t)                                                       # J_0' = i k_i J_i: conserved on every leaf
        def F(y):
            A, dA = y[:5], y[5:]; q = np.r_[k, p]; Fs = 1j*(np.outer(q, A) - np.outer(A, q)); return dA, Fs            # F_0N = A_N', F_MN = i(q_M A_N - q_N A_M), gauge A_0 = 0
        def rhs(t, y):
            dA, Fs = F(y); d2 = np.zeros(5, complex); d2[:3] = Ji(t) + 1j*(k@Fs[:3, :3]) - K*1j*(p@Fs[3:, :3]); d2[3:] = 1j*(k@Fs[:3, 3:]) - (Lm/K)*1j*(p@Fs[3:, 3:]); return np.r_[dA, d2]
        t1 = 5.; so = solve_ivp(rhs, (0, t1), np.zeros(10, complex), rtol=1e-10, atol=1e-12, max_step=.02); dA, Fs = F(so.y[:, -1]); num = np.r_[dA[:3], Fs[0, 1], Fs[0, 2], Fs[1, 2]]
        l = np.sqrt(complex(K*(p@p) - k@k)); ts = np.linspace(0, T, 8001); wt = np.ones(8001); wt[1:-1:2], wt[2:-1:2] = 4, 2; wt *= ts[1]/3
        S = lambda t: np.r_[j*dds(t) - 1j*k*J0(t), [1j*(k[a]*Ji(t)[b] - k[b]*Ji(t)[a]) for a, b in ((0, 1), (0, 2), (1, 2))]]; Sv = np.array([S(t) for t in ts])
        th = (np.exp(l*t1)*(wt*np.exp(-l*ts))@Sv - np.exp(-l*t1)*(wt*np.exp(l*ts))@Sv)/(2*l); worst = max(worst, abs(num - th).max()/abs(th).max())
    return 7, worst < 1e-6, f"a source of finite duration, full equations for five pairs (kappa, lambda) with kappa of both signs: afterwards F_mu nu = [e^(lt)S(l) - e^(-lt)S(-l)]/(2l), l^2 = kappa p^2 - k^2, independent of lambda (largest relative difference {worst:.0e})"

wedge = lambda a, b: np.array([a[i]*b[j] - a[j]*b[i] for i, j in P2]); ann = lambda u: np.linalg.svd(np.asarray(u, float)[None])[2][1:]
def onL2(G, u): A = ann(u); W = np.array([wedge(A[0], A[1]), wedge(A[0], A[2]), wedge(A[1], A[2])]); return W@G@W.T
def onk(G, k): W = np.array([wedge(k, a) for a in ann(k)]); return W@G@W.T
MaxG = np.diag([-.5*h4[i, i]*h4[j, j] for i, j in P2])
def motions(seed):
    rng = np.random.default_rng(seed); tot = [0, 0, 0, 0]
    for t in range(6):
        while True:
            S = rng.normal(size=(6, 6)); S = (S + S.T)/2; G = MaxG + [.3, .6, 1., 1.4][t % 4]*S/np.linalg.norm(S); L = np.eye(4) + .5*rng.normal(size=(4, 4))
            T = np.array([[L[i, k]*L[j, l] - L[i, l]*L[j, k] for k, l in P2] for i, j in P2]); G = T.T@G@T
            if any(ev(onL2(G, u))[-1] < 0 for u in rng.normal(size=(300, 4))) and any(ev(onk(G, n))[0] > 0 for n in rng.normal(size=(300, 4))): break
        for u in rng.normal(size=(60, 4)):
            u /= np.linalg.norm(u); A = ann(u); X = rng.normal(size=(250, 3)); fr = lambda x: np.linalg.det(onk(G, x/np.linalg.norm(x)@A)); v = np.array([fr(x) for x in X]); lo = v.min()
            if ev(onL2(G, u))[-1] < 0: tot[0] += 1; tot[3] += lo <= 0
            else:
                tot[1] += 1
                if lo > 0: tot[2] += 1; tot[3] += min(minimize(fr, X[i], method='Nelder-Mead', options=dict(xatol=1e-9, fatol=1e-14, maxiter=4000)).fun for i in np.argsort(v)[:6]) > 1e-7
    return tot

def new9():
    rng = np.random.default_rng(109); e = cl33(); J = e[1]@e[2]; m = .7; W = [0, 3, 4, 5]; A = lambda n: e[0]@sum(x*e[i] for x, i in zip(n, W)); M = m*e[0]; ok = np.allclose(A([1, 0, 0, 0]), np.eye(8)) and np.allclose(M, M.T); err = 0
    ok &= np.allclose(J.T@M + M@J, 0) and all(np.allclose(A(v), A(v).T) and np.allclose(J.T@A(v) + A(v)@J, 0) for v in np.eye(4))
    for _ in range(50):
        k = rng.normal(size=3); w = np.linalg.eigvalsh(M - A(np.r_[0, k])); err = max(err, abs(np.sort(w) - np.sort(np.r_[[np.sqrt(k@k + m*m)]*4, [-np.sqrt(k@k + m*m)]*4])).max())
    # cones of matter and of Maxwell's law on the same directions: positive on the same spaces, and no light covector is a space of matter or vanishes on a motion of matter
    for n in rng.normal(size=(400, 4)):
        q = n[0]**2 - n[1:]@n[1:]; ok &= (ev(A(n))[0] > 0) == (n[0] > 0 and q > 0) and (ev(onk(MaxG, n))[0] > 0) == (q > 0)
        l = np.r_[np.linalg.norm(n[1:]), n[1:]]; u = np.r_[np.linalg.norm(n[1:])*1.01, rng.permutation(n[1:])]; ok &= abs(np.linalg.det(onk(MaxG, l))) < 1e-9*np.linalg.norm(l)**6 and ev(A(l))[0] < 1e-9 and l@u > 0
    return 9, ok and err < 1e-9, "the standard example (W = <e1; e4,e5,e6>, A(n) = e1 n, M = m e1, Q = J, Maxwell's law) satisfies every assumption of Theorem A; frequencies k0^2 = k^2 + m^2"

def new10():
    idx = [(m, n) for m in range(4) for n in range(m, 4)]; d2 = [(l, m) for l in range(4) for m in range(l, 4)]; first = np.zeros((10, 16)); second = np.zeros((40, 40))
    for r, (m, n) in enumerate(idx): first[r, 4*m + n] += 1; first[r, 4*n + m] += 1                              # S_mn = d_m z_n + d_n z_m
    for l in range(4):
        for r, (m, n) in enumerate(idx):
            for a, b in ((m, n), (n, m)): second[10*l + r, 4*d2.index((min(l, a), max(l, a))) + b] += 1            # d_l S_mn = d_l d_m z_n + d_l d_n z_m
    r = int(np.linalg.matrix_rank(first)), int(np.linalg.matrix_rank(second)); return 10, r == (10, 40), f"at a point, d_a h (10 numbers) and its first derivatives along the leaf (40 numbers) can be shifted to any value by the first and second derivatives of zeta: ranks {r}"

def new11():
    me = .51099895e6; e = me*np.sqrt((1 + 3e-20)/(2*3e-20)); g = 2*me*np.sqrt((1 + 6e-21)/(2*6e-21)); v = lambda k: np.sqrt((1 - k)/(1 + k)); err = 0
    for k in (1e-3, 2e-3): Eth = np.sqrt((1 + k)/(2*k)); P = np.sqrt(Eth**2 - 1); err = max(err, abs(P/Eth - v(k)))                 # the charge is as fast as light at the threshold
    for k in (1e-3, 2e-3): w = 2*np.sqrt((1 + k)/(2*k)); err = max(err, abs(w**2*(1 - 1/v(-k)**2) - 4))                               # the invariant of the quantum is (2m)^2 at the threshold
    return 11, err < 1e-9 and 2e15 < e < 2.2e15 and 9e15 < g < 9.5e15, f"thresholds for c' - 1 = -3e-20 (radiation of electrons): {e:.1e} eV; for c' - 1 = 6e-21 (decay of light into electron pairs): {g:.1e} eV"

def Sb(n, z):                                                                                                # boost with rapidity z along n, acting on (E, B)
    n = np.asarray(n, float)/np.linalg.norm(n); K = np.zeros((4, 4)); K[0, 1:] = n; K[1:, 0] = n; L = expm(z*K); return np.array([np.concatenate(fields(L.T@tensor(v[:3], v[3:])@L)) for v in np.eye(6)]).T
def grow(n, fixed=False):                                                                                   # the entries of S C S^-1 that grow with the speed, as linear conditions on the 36 numbers C; fixed: only the limit at a field fixed in the laboratory
    w, V = np.linalg.eigh(Sb(n, 1.)); l = np.round(np.log(w)).astype(int); return np.array([np.outer(V[:, a], V[:, b]).ravel() for a in range(6) for b in range(6) if l[a] > l[b] and (l[a] == 1 or not fixed)])
def least(C, n, zs): return min(np.linalg.eigvalsh((lambda Q: Q + Q.T)(Sb(n, z)@C@Sb(n, -z)))[0]/2 for z in zs)
def new12():
    rng = np.random.default_rng(112); e = np.eye(3); rk = lambda ns, fx=False: [int(np.linalg.matrix_rank(np.vstack([grow(n, fx) for n in ns[:k]]), tol=1e-8)) for k in range(1, len(ns) + 1)]
    circ = [np.r_[.8*np.cos(t), .8*np.sin(t), .6] for t in (0., 1., 2.5, 4., 5.)]; r = rk([e[0], e[1], e[2], -e[0]]), rk(rng.normal(size=(4, 3))), rk(circ), rk([e[0], -e[0], e[1], -e[1], e[2]], True); ok = r == ([12, 24, 32, 34], [12, 24, 32, 34], [12, 24, 32, 32, 32], [8, 16, 24, 32, 34])
    Z = np.zeros((3, 3)); mx = np.eye(6).ravel()/6**.5; ax = np.block([[Z, np.eye(3)], [-np.eye(3), Z]]).ravel()/6**.5; ker = null_space(np.vstack([grow(n) for n in rng.normal(size=(4, 3))]), rcond=1e-9); ok &= ker.shape[1] == 2 and all(np.allclose(ker@(ker.T@v), v) for v in (mx, ax))
    zs = np.linspace(0, 6, 13); K = .5*np.diag([-1., -1, 1]); C = np.block([[np.eye(3) - K, Z], [Z, np.eye(3) + K]]); g1 = min(least(C, [np.cos(t), np.sin(t), 0], zs) for t in np.linspace(0, 6.2, 25)), least(C, e[2], zs); ok &= g1[0] > .49 and g1[1] < -1     # great circle
    ker = null_space(np.vstack([grow(n) for n in circ[:3]] + [mx[None], ax[None]]), rcond=1e-9); H = ker@rng.normal(size=ker.shape[1]); C = np.eye(6) + .3*H.reshape(6, 6)/np.linalg.norm(H)                                                              # small circle
    g2 = min(least(C, [.8*np.cos(t), .8*np.sin(t), .6], zs) for t in np.linspace(0, 6.2, 25)), max(least(C, n, zs) for n in rng.normal(size=(25, 3))); ok &= ker.shape[1] == 2 and g2[0] > 0 > g2[1]
    bad = 0; con = lambda gi: np.array([(lambda D, H: np.r_[-D, H])(*fields(gi@tensor(v[:3], v[3:])@gi)) for v in np.eye(6)]).T      # Maxwell's law of the metric with inverse gi, as a matrix (E, B) -> (D, H)
    ok &= np.allclose(con(h4), np.eye(6))
    for _ in range(12):                                                                                          # the metric g of the proof on random circles n.d = s: observers along the circle, and the criterion 1 - c h(a, u)^2 > 0 for any observer
        n = rng.normal(size=3); n /= np.linalg.norm(n); s = rng.uniform(-.9, .9); a = np.r_[s, n]/np.sqrt(1 - s*s); e1 = null_space(n[None]).T; c = .9/max(a[0]**2, .1); C = con(h4 - c*np.outer(a, a))
        bad += min(least(C, s*n + np.sqrt(1 - s*s)*(np.cos(t)*e1[0] + np.sin(t)*e1[1]), zs) for t in np.linspace(0, 6.2, 9)) <= 0
        for _ in range(30): d = rng.normal(size=3); d /= np.linalg.norm(d); z = rng.uniform(0, 3); q = 1 - c*(a@h4@np.r_[np.cosh(z), np.sinh(z)*d])**2; bad += abs(q) > 1e-6 and (least(C, d, [z]) > 0) != (q > 0)
    ok &= bad == 0
    return 12, ok, f"conditions from observers near the speed of light in 1, 2, 3, 4 directions: ranks {r[0]} (e1, e2, e3, -e1) and {r[1]} (random), and only Maxwell and axion are left; five directions on a circle: {r[2]}; with fields fixed in the laboratory, +-e1, +-e2, e3: {r[3]}. Other laws pass on a circle: least 2w {g1[0]:.2f} on a great circle ({g1[1]:.0f} along its axis), {g2[0]:.2f} on a small one (at most {g2[1]:.0f} for 25 random directions); Maxwell's law of the metric g of the proof on 12 random circles: positive for all observers along the circle, and for 360 random observers exactly if 1 - c h(a, u)^2 > 0, exceptions: {bad}"

def new13():
    rng = np.random.default_rng(113); e = cl33(); wT, wS = e[0]@e[1]@e[2], e[3]@e[4]@e[5]; bi = list(itertools.combinations(range(6), 2)); B = np.array([e[i]@e[j] for i, j in bi]); E8 = np.eye(64).reshape(64, 8, 8); G = np.zeros((960, 960)); ok = True
    for X in B:                                                                                              # all linear maps P from two-forms to bilinear forms with P(ad_X s) + X^T P(s) + P(s) X = 0
        ad = np.array([[np.trace(b.T@(X@c - c@X))/8 for c in B] for b in B]); act = np.array([(X.T@m + m@X).ravel() for m in E8]).T; R = np.kron(act, np.eye(15)) + np.kron(np.eye(64), ad.T); G += R.T@R
    w, V = np.linalg.eigh(G); N = V[:, w < 1e-9]; W = np.array([np.array([(om@b).ravel() for b in B]).T.ravel() for om in (wT, wS)]).T; ok &= N.shape[1] == 2 and np.allclose(N@(N.T@W), W) and all(np.allclose(wT@b, (wT@b).T) and np.allclose(wS@b, -(wS@b).T) for b in B)
    for t in range(600):
        c = rng.normal(size=15)
        if t % 2: u, v = rng.normal(size=(2, 6)); c = np.array([u[i]*v[j] - u[j]*v[i] for i, j in bi])
        k = 1 + t % 3; a, b = (m + m.conj().T for m in rng.normal(size=(2, k, k)) + 1j*rng.normal(size=(2, k, k))); sg = np.tensordot(c, B, 1); P = np.kron(wT@sg, a) + 1j*np.kron(wS@sg, b); w = ev(P); ok &= np.allclose(P, P.conj().T) and abs(w.sum()) < 1e-7 and w[0] < -1e-9 and w[-1] > 1e-9
    return 13, ok, f"the invariant densities on two-forms are the combinations of w_T s (symmetric) and i w_S s (Hermitian): dimension {N.shape[1]}; 600 of them, half on planes, on one to three copies of the spinors: trace zero and both signs"

def new14():
    X = t, x1, x2, x3, y1, y2 = sp.symbols('t x1 x2 x3 y1 y2', real=True); K, Lm = sp.symbols('kappa lambda', real=True); et = [1, -1, -1, -1]; chi = sp.Function('chi')(*X); A = [sp.Integer(0), chi.diff(x2), -chi.diff(x1)] + [sp.Integer(0)]*3
    F = [[sp.diff(A[n], X[m]) - sp.diff(A[m], X[n]) for n in range(6)] for m in range(6)]; J = [sum(et[m]*sp.diff(A[n], X[m], 2) for m in range(4)) + K*sum(sp.diff(A[n], X[a], 2) for a in (4, 5)) for n in range(4)]
    e1 = [sp.expand((sum(et[m]*sp.diff(F[m][n], X[m]) for m in range(4)) + K*sum(sp.diff(F[a][n], X[a]) for a in (4, 5)) - J[n]).doit()) for n in range(4)]
    e2 = [sp.expand((K*sum(et[m]*sp.diff(F[m][a], X[m]) for m in range(4)) + Lm*sum(sp.diff(F[b][a], X[b]) for b in (4, 5))).doit()) for a in (4, 5)]; co = sp.expand(sum(et[m]*sp.diff(J[m], X[m]) for m in range(4)).doit())
    return 14, not any(e1 + e2 + [co]) and F[1][2] != 0, "a source of case (i): A = (0, d_2 chi, -d_1 chi, 0; 0, 0) with an arbitrary function chi solves all field equations for the conserved current J = (d_t^2 - Laplace_x + kappa Laplace_y) A, for every kappa and lambda (symbolic); it ends where chi ends, and F_12 is not zero"

def new15():
    rng = np.random.default_rng(115); la = sp.symbols('lambda'); h = sp.diag(1, -1, -1, -1); p, k = sp.Matrix([2, 1, 0, 0]), sp.Matrix([1, -2, 0, 0]); r = p - la*h*k; d = sp.expand((r.T*h*r)[0] - (p.T*h*p)[0]); ok = (k.T*p)[0] == 0 and 4*k[0]**2 == k[1]**2 and d == -3*la**2
    n = rng.normal(size=(200000, 3)); n /= np.linalg.norm(n, axis=1)[:, None]; low = (2 + 2*n[:, 0]).min(); return 15, ok and low >= 0, f"light of speed 1/2 and a charge exactly at the threshold, p = (2,1,0,0): the light covector k = (1,-2,0,0) vanishes on the motion, (p - lambda k)^2 - p^2 = {d}, and k(p) >= 0 for all other directions (200000): nothing is emitted"

def new16():
    rng = np.random.default_rng(116); bad = 0
    for _ in range(300):
        al, P = rng.uniform(.05, 6), rng.uniform(.01, 3); kk = np.sqrt(al)*np.r_[1 + 1e-12, 1 + np.geomspace(1e-9, 400, 20000)]; f = np.hypot(P, 1)*np.sqrt(np.maximum(kk**2 - al, 0)) - P*kk + al/2; bad += (f.min() < 0) != (P > np.sqrt(al)/2) and abs(P - np.sqrt(al)/2) > 1e-3
    return 16, bad == 0, f"kappa > 0, fixed normal wave number p: a charge with momentum P can radiate exactly if |P| > sqrt(kappa) |p|/2 (300 pairs, {bad} exceptions)"

def new17():
    a, Bf, eps = sp.symbols('alpha B epsilon', positive=True); ey, ez, by, bz = sp.symbols('ey ez by bz'); g, th = sp.symbols('gamma theta', real=True); S = lambda E, B: (sum(x**2 for x in E) - sum(x**2 for x in B))/2
    quad = lambda E, B: sp.expand((lambda s: s + a*s**3)(S([eps*x for x in E], [eps*x + b for x, b in zip(B, (0, 0, Bf))]))).coeff(eps, 2); q1, q2 = quad((0, ey, 0), (0, 0, bz)), quad((0, 0, ez), (0, by, 0))      # wave along x, field along z
    v = [sp.simplify(-q1.coeff(bz, 2)/q1.coeff(ey, 2) - (4 + 15*a*Bf**4)/(4 + 3*a*Bf**4)), sp.simplify(-q2.coeff(by, 2)/q2.coeff(ez, 2) - 1)]
    xr, xi = sp.cosh(g) + sp.sinh(g)*sp.cos(th), sp.sinh(g)*sp.sin(th); c = sp.simplify((1 + ((xr - 1)**2 + xi**2)/(2*xr) - sp.cosh(g)).rewrite(sp.exp)); return 17, v == [0, 0] and c == 0, "L = S + alpha S^3 in a magnetic field: v^2 = (4 + 15 alpha B^4)/(4 + 3 alpha B^4) and 1, although N = 0; the circle at hyperbolic distance gamma from x = 1 is cosh g + sinh g cos t + i sinh g sin t (symbolic)"

def new18():
    """h(x,y) with random polynomials, coordinates changed on every leaf by x -> x + y^a y^b zeta_ab(x)/2 (first step) or x + y^a zeta_a(x) (second step); derivatives at the origin by differences."""
    rng = np.random.default_rng(118); c0, c1, c2, c3 = (rng.normal(size=(4, 4) + (6,)*k)*.3 for k in range(4)); hs = lambda z: (lambda m: m + m.T + np.diag([4., -4, -4, -4]))(c0 + c1@z + c2@z@z + c3@z@z@z); T0, T1, T2 = (rng.normal(size=(2, 2, 4) + (4,)*k) for k in range(3))
    ze = lambda x: (lambda m: m + m.transpose(1, 0, 2))(T0 + T1@x + T2@x@x); dz = lambda x: (lambda m: m + m.transpose(1, 0, 2, 3))(T1 + T2@x + np.einsum('abmkl,k->abml', T2, x))
    def tr(step):
        def f(z):
            x, y = z[:4], z[4:]; q = np.outer(y, y)/2 if step == 1 else np.array([[y[0], 0], [0, y[1]]]); X = x + np.einsum('ab,abm->m', q, ze(x)); Jm = np.eye(4) + np.einsum('ab,abml->ml', q, dz(x)); return Jm.T@hs(np.r_[X, y])@Jm
        return f
    I6 = np.eye(6); s = 1e-4; d1 = lambda f, i: (f(s*I6[i]) - f(-s*I6[i]))/(2*s); d2 = lambda f, i, j: (f(s*(I6[i] + I6[j])) - f(s*(I6[i] - I6[j])) - f(s*(I6[j] - I6[i])) + f(-s*(I6[i] + I6[j])))/(4*s*s); zz = np.zeros(6)
    lie = lambda a, b, x: (lambda H, z, D: sum(z[l]*d1(lambda q: hs(q + np.r_[x, 0, 0]), l) for l in range(4)) + D.T@H + H@D)(hs(np.r_[x, 0, 0]), ze(x)[a, b], dz(x)[a, b]); o = np.zeros(4); f = tr(1); err = np.abs(f(zz) - hs(zz)).max()
    for a in (4, 5):
        err = max(err, np.abs(d1(f, a) - d1(hs, a)).max(), *(np.abs(d2(f, m, a) - d2(hs, m, a)).max() for m in range(4)), *(np.abs(d2(f, a, b) - d2(hs, a, b) - lie(a - 4, b - 4, o)).max() for b in (4, 5)))   # first step: only the second normal derivatives move
    f = tr(2); e2 = max(np.abs(f(zz) - hs(zz)).max(), *(np.abs(d1(f, a) - d1(hs, a) - lie(a - 4, a - 4, o)).max() for a in (4, 5)))
    sm = lambda m: (m + m.T)[np.triu_indices(4)]; r = 3*np.linalg.matrix_rank(np.array([sm(m) for m in np.eye(16).reshape(16, 4, 4)])); return 18, err < 5e-5 and e2 < 5e-5 and r == 30, f"changes of coordinates with vanishing first normal derivative shift only the second normal derivatives of h, by a Lie derivative that takes every value (rank {r}); those with a first normal derivative shift d_a h by a Lie derivative (largest differences {err:.0e}, {e2:.0e})"

def run(j): return j[0](*j[1:])
if __name__ == '__main__':
    with Pool(4) as pool:
        m = [pool.apply_async(motions, (s,)) for s in range(201, 207)]; r = [pool.apply_async(f) for f in (new3, new7, new5, new1, new2, new4, new6, new9, new10, new11, new12, new13, new14, new15, new16, new17, new18)]
        out = [x.get() for x in r]; t = np.sum([x.get() for x in m], 0)
    out.append((8, t[3] == 0 and t[0] > 60, f"36 general laws with a positive pair: of {t[0] + t[1]} random motions the {t[0]} with positive energy are annihilated by no light covector, the {t[1]} others by at least one ({t[2]} of them found by minimising)"))
    for n, ok, msg in sorted(out): print(('PASS' if ok else 'FAIL') + f' new-{n}: {msg}')
    good = all(o[1] for o in out); print('ALL PASS' if good else 'SOME FAIL'); sys.exit(not good)
