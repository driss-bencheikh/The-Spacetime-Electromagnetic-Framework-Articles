"""The linearised frame theory with the norm field: plane-wave jets, quadratic forms, blocks at normal momentum, spectra.

Helper module of the verification of Part III of the Spacetime-Electromagnetic Framework (Appendix A).
"""
import itertools
import numpy as np

NT = 8
TH = 2 * np.pi * np.arange(NT) / NT
ETA = np.diag([1.0, -1, -1, -1, 1, 1])           # Part I's arena at rung one: the normal plane (u, v) temporal
EIDX, PIDX = (0, 1, 2, 3), (4, 5)

# ------------------------------------------------------------------ field coordinates
FIELDS = [('h', M, N) for M in range(6) for N in range(M, 6)] + [('l', al, a) for al in EIDX for a in PIDX]
NF = len(FIELDS)                                   # 21 + 8 = 29


def Fmat(avec):
    F = np.zeros((6, 6))
    for c, (kind, i, j) in zip(avec, FIELDS):
        if kind == 'h':
            F[i, j] += c / 2
            if i != j:
                F[j, i] += c / 2
        else:
            F[i, j] += c
            F[j, i] -= c
    return F


def gauge_dirs(p):
    """amplitude directions of linearised diffeos: delta F_AM = xi_A p_M (unbroken rotations removed)"""
    out = []
    for A in range(6):
        xi = np.zeros(6); xi[A] = 1
        dF = np.outer(xi, p)
        h = dF + dF.T; lam = (dF - dF.T) / 2
        v = []
        for kind, i, j in FIELDS:
            v.append(h[i, j] if kind == 'h' else lam[i, j])
        out.append(np.array(v))
    return np.array(out).T


# ------------------------------------------------------------------ jets
def jz(shape):
    return np.zeros((3, NT) + tuple(shape))


def jmul(spec, a, b):
    out = None
    for i in range(3):
        for j in range(3 - i):
            t = np.einsum('t' + spec.split(',')[0] + ',t' + spec.split(',')[1].split('->')[0] + '->t' + spec.split('->')[1], a[i], b[j])
            if out is None:
                out = np.zeros((3,) + t.shape)
            out[i + j] += t
    return out


_k = np.fft.fftfreq(NT, 1.0 / NT)


def dth(a):
    f = np.fft.fft(a, axis=1)
    sh = [1] * a.ndim; sh[1] = NT
    return np.real(np.fft.ifft(f * (1j * _k).reshape(sh), axis=1))


def jinv(A):
    A0i = np.linalg.inv(A[0][0])
    out = jz(A.shape[2:])
    out[0] = A0i
    out[1] = -np.einsum('ab,tbc,cd->tad', A0i, A[1], A0i)
    out[2] = (np.einsum('ab,tbc,cd,tde,ef->taf', A0i, A[1], A0i, A[1], A0i) - np.einsum('ab,tbc,cd->tad', A0i, A[2], A0i))
    return out


def jsqrtabsdet(A):
    A0i = np.linalg.inv(A[0][0])
    X1 = np.einsum('ab,tbc->tac', A0i, A[1]); X2 = np.einsum('ab,tbc->tac', A0i, A[2])
    a1 = np.einsum('taa->t', X1); a2 = np.einsum('taa->t', X2) - 0.5 * np.einsum('tab,tba->t', X1, X1)
    s0 = np.sqrt(abs(np.linalg.det(A[0][0])))
    out = jz(())
    out[0] = s0; out[1] = s0 * a1 / 2; out[2] = s0 * (a2 / 2 + a1 ** 2 / 8)
    return out


# ------------------------------------------------------------------ gamma matrices of Cl(3,3) (real 8 x 8)
s1 = np.array([[0, 1], [1, 0.]]); s3 = np.array([[1, 0], [0, -1.]]); ep = np.array([[0, 1], [-1, 0.]]); I2 = np.eye(2)
k3 = lambda a, b, c: np.kron(a, np.kron(b, c))
GAM = [k3(s1, I2, I2), k3(ep, I2, I2), k3(s3, ep, I2), k3(s3, s3, ep), k3(s3, s1, I2), k3(s3, s3, s1)]


class Plane:
    def __init__(self, p, eta=ETA):
        self.p = np.asarray(p, float); self.eta = eta

    def terms(self, avec, eta_tilde=None):
        p = self.p; eta = self.eta
        F = Fmat(avec); E = eta @ F
        th = jz((6, 6)); th[0] = np.eye(6); th[1] = E[None] * np.cos(TH)[:, None, None]
        res = {}
        res.update(self._metric_terms(th, eta, p, tag=''))
        if eta_tilde is not None:
            res.update(self._metric_terms(th, eta_tilde, p, tag='~', only_R=True))
        return res

    def _metric_terms(self, th, eta, p, tag, only_R=False):
        ETAJ = jz((6, 6)); ETAJ[0] = eta
        g = jmul('ba,bc->ac', jmul('ab,bc->ac', ETAJ, th), th)        # g_MN = th^A_M eta_AB th^B_N
        gi = jinv(g)
        dg = dth(g)                                                     # d/dtheta; d_M = p_M d/dtheta
        # Gamma^K_{MN} = 1/2 g^{KL} (p_M g'_{LN} + p_N g'_{LM} - p_L g'_{MN})
        Tl = (np.einsum('m,stln->stlmn', p, dg) + np.einsum('n,stlm->stlmn', p, dg) - np.einsum('l,stmn->stlmn', p, dg))
        G = jmul('kl,lmn->kmn', gi, Tl) / 2
        dG = dth(G)
        # Ricci R_{LN} = d_K G^K_{NL} - d_N G^K_{KL} + G^K_{KJ} G^J_{NL} - G^K_{NJ} G^J_{KL}
        Ric = (np.einsum('k,stknl->stln', p, dG) - np.einsum('n,stkkl->stln', p, dG)
               + jmul('kkj,jnl->ln', G, G) - jmul('knj,jkl->ln', G, G))
        Rs = jmul('ln,ln->', gi, Ric)
        sq = jsqrtabsdet(g)
        out = {'R' + tag: jmul(',->', sq, Rs)}
        if only_R:
            return out
        # Riemann R^K_{LMN} = d_M G^K_{NL} - d_N G^K_{ML} + G^K_{MJ} G^J_{NL} - G^K_{NJ} G^J_{ML}
        Riem = (np.einsum('m,stknl->stklmn', p, dG) - np.einsum('n,stkml->stklmn', p, dG)
                + jmul('kmj,jnl->klmn', G, G) - jmul('knj,jml->klmn', G, G))
        Rlow = jmul('jk,klmn->jlmn', g, Riem)
        # frame vectors e_A^M (rows of th^{-1 T})
        thi = jinv(th)                                                  # (th^{-1})^M_A
        e = np.swapaxes(thi, 2, 3)                                      # e[A, M]
        PP = np.zeros((3, NT, 6, 6)); PE = np.zeros((3, NT, 6, 6))
        for a in PIDX:
            PP += eta[a, a] * jmul('m,n->mn', e[:, :, a], e[:, :, a])
        for al in EIDX:
            PE += eta[al, al] * jmul('m,n->mn', e[:, :, al], e[:, :, al])
        out['RicPP'] = jmul(',->', sq, jmul('mn,mn->', PP, Ric))
        out['RPP'] = jmul(',->', sq, jmul('km,km->', PP, jmul('ln,klmn->km', PP, Rlow)))
        # spin connection W_M[C, D] = th[C, N] (d_M e_D^N + G^N_{MP} e_D^P) = omega_M^C_D
        de = dth(e)
        Wc = jmul('cn,mdn->mcd', th, np.einsum('m,stdn->stmdn', p, de) + jmul('nmq,dq->mdn', G, e))
        etaJ = jz((6, 6)); etaJ[0] = eta
        wl = jmul('ce,med->mcd', etaJ, Wc)                              # omega_{M C D}, antisymmetric in C, D
        wf = jmul('bm,mcd->bcd', e, wl)                                 # frame derivative index
        ei = np.diag(eta)
        X = wf[:, :, :4, :4, 4:]                                        # omega_{beta, alpha a}: E-derivative, broken generator
        Y = wf[:, :, 4:, :4, 4:]                                        # omega_{b, alpha a}: Pi-derivative
        wE, wP = ei[:4], ei[4:]
        def contr(A_, B_, w1, w2, w3):
            return jmul('bca,bca->', A_ * (w1[:, None, None] * w2[None, :, None] * w3[None, None, :]), B_)
        XA = (X - np.swapaxes(X, 2, 3)) / 2; XS = (X + np.swapaxes(X, 2, 3)) / 2
        tX = jmul('aac,a->c', XS, _const(wE))                         # trace over beta = alpha
        out['IF'] = jmul(',->', sq, contr(XA, XA, wE, wE, wP))
        IS_full = contr(XS, XS, wE, wE, wP)
        IT = jmul('c,c->', tX * wP, tX)
        out['IT'] = jmul(',->', sq, IT)
        out['IS'] = jmul(',->', sq, IS_full - IT / 4)
        # Pi part: Y[b, alpha, a] -> antisym/sym/trace in (b, a)
        Yt = np.transpose(Y, (0, 1, 2, 4, 3))                           # [b, a, alpha]
        YA = (Yt - np.swapaxes(Yt, 2, 3)) / 2; YS = (Yt + np.swapaxes(Yt, 2, 3)) / 2
        def contrP(A_, B_):
            w = wP[:, None, None] * wP[None, :, None] * wE[None, None, :]
            return jmul('bac,bac->', A_ * w, B_)
        tY = jmul('bba,b->a', YS, _const(wP))
        JT = jmul('a,a->', tY * wE, tY)
        out['JA'] = jmul(',->', sq, contrP(YA, YA))
        out['JT'] = jmul(',->', sq, JT)
        out['JS'] = jmul(',->', sq, contrP(YS, YS) - JT / 2)
        # the frame action's norm terms with gamma matrices, for calibration: D_M = C0^-1 (Om^T C0 + C0 Om), C0 = -gamma^0
        gup = [eta[a, a] * GAM[a] for a in range(6)]
        GG = np.array([[gup[a] @ gup[b] for b in range(6)] for a in range(6)])   # (6, 6, 8, 8)
        Om = jmul('mab,abij->mij', wl, np.broadcast_to(GG, (3, NT) + GG.shape) * (np.arange(3) == 0)[:, None, None, None, None, None]) / 4
        C0 = -GAM[0]; C0i = np.linalg.inv(C0)
        D = np.einsum('ij,stmkj,kl->stmil', C0i, Om, C0) + np.einsum('ij,stmjk->stmik', C0i @ C0, Om)
        DD = jmul('mij,nji->mn', D, D)
        out['NE'] = jmul(',->', sq, jmul('mn,mn->', PE, DD) / 8)
        out['NP'] = jmul(',->', sq, jmul('mn,mn->', PP, DD) / 8)
        return out


def _const(v):
    out = jz(np.shape(v)); out[0] = v
    return out


def avg2(j):
    """theta-average of the eps^2 coefficient"""
    return float(np.mean(j[2]))


def quad_forms(p, keys=None, eta=ETA, eta_tilde=None, rng=None):
    """K(p) for every term: <L^(2)> = (1/2) a^T K a, from the 29 basis vectors and their pairwise sums"""
    pl = Plane(p, eta)
    diag = {}
    base = [pl.terms(np.eye(NF)[i], eta_tilde) for i in range(NF)]
    names = list(base[0].keys()) if keys is None else keys
    K = {k: np.zeros((NF, NF)) for k in names}
    for i in range(NF):
        for k in names:
            K[k][i, i] = 2 * avg2(base[i][k])
    for i, j in itertools.combinations(range(NF), 2):
        t = pl.terms(np.eye(NF)[i] + np.eye(NF)[j], eta_tilde)
        for k in names:
            K[k][i, j] = K[k][j, i] = avg2(t[k]) - (K[k][i, i] + K[k][j, j]) / 2
    return K


# ================================================================== rest-frame blocks (exact)

from fractions import Fraction
import itertools
import numpy as np
import sympy as sp

W_ = sp.Symbol('omega')
IDX = {f: i for i, f in enumerate(FIELDS)}


def fid(kind, i, j):
    if kind == 'h':
        i, j = min(i, j), max(i, j)
    return IDX[(kind, i, j)]


def e(kind, i, j):
    v = np.zeros(NF); v[fid(kind, i, j)] = 1
    return v


TR = e('h', 1, 1) + e('h', 2, 2) + e('h', 3, 3)
# blocks for p = (w, 0, 0, 0, kappa, 0): (name, basis vectors, axial-gauge fields removed)
def blocks_k():
    return {
        'tensor': [e('h', 1, 2)],
        'vector+': [e('h', 0, 1), e('l', 1, 4)],          # after h_{1u} = 0
        'vector-': [e('h', 1, 5), e('l', 1, 5)],
        'scalar+': [e('h', 0, 0), e('h', 5, 5), TR, e('l', 0, 4)],
        'scalar-': [e('h', 0, 5), e('l', 0, 5)],
    }


def blocks_k_full():
    return {
        'tensor': [e('h', 1, 2)],
        'vector+': [e('h', 0, 1), e('h', 1, 4), e('l', 1, 4)],
        'vector-': [e('h', 1, 5), e('l', 1, 5)],
        'scalar+': [e('h', 0, 0), e('h', 0, 4), e('h', 4, 4), e('h', 5, 5), TR, e('l', 0, 4)],
        'scalar-': [e('h', 0, 5), e('h', 4, 5), e('l', 0, 5)],
    }


def rat(x, den=144):
    f = Fraction(x).limit_denominator(den)
    assert abs(float(f) - x) < 1e-9, (x, f)
    return sp.Rational(f.numerator, f.denominator)


def coeff_mats(keys, pa, pb, eta=None, eta_tilde=None):
    """K(w p_a + p_b) = w^2 A + w B + C for every key, rationalised; returns dict key -> (A, B, C) as numpy float"""
    kw = {} if eta is None else {'eta': eta}
    Ka = quad_forms(pa, keys, eta_tilde=eta_tilde, **kw)
    Kb = quad_forms(pb, keys, eta_tilde=eta_tilde, **kw)
    Kab = quad_forms(np.asarray(pa) + np.asarray(pb), keys, eta_tilde=eta_tilde, **kw)
    out = {}
    for k in keys:
        A, C = Ka[k], Kb[k]; B = Kab[k] - A - C
        out[k] = (A, B, C)
    return out


def block_matrix(mats, basis, combo):
    """sympy matrix K(w) on the block basis for the linear combination combo = {key: sympy coefficient}"""
    Bm = np.array(basis).T
    n = Bm.shape[1]
    K = sp.zeros(n, n)
    for k, c in combo.items():
        A, B, C = mats[k]
        for X, pw in ((A, 2), (B, 1), (C, 0)):
            Y = Bm.T @ X @ Bm
            for i in range(n):
                for j in range(n):
                    if abs(Y[i, j]) > 1e-12:
                        K[i, j] += c * rat(Y[i, j]) * W_ ** pw
    return sp.expand(K)


def spectrum(K, P=-1):
    """modes of the block K(w) (action P * K): list of (w^2, energy sign) for each root; None if degenerate"""
    K = sp.expand(P * K)
    d = sp.factor(K.det())
    removed = []
    if d == 0:
        n = K.shape[0]
        for r_ in range(1, n):
            for drop in reversed(list(itertools.combinations(range(n), r_))):
                keep = [i for i in range(n) if i not in drop]
                Ks = K.extract(keep, keep)
                if sp.expand(Ks.det()) != 0:
                    K = Ks; d = sp.factor(Ks.det()); removed = list(drop)
                    break
            if removed:
                break
        if not removed:
            return 'empty', 0
    poly = sp.Poly(sp.expand(d), W_)
    modes = []
    for r, m in sp.roots(poly, W_).items():
        if not (sp.im(r) == 0 and r >= 0):
            if sp.re(r) <= 0 and sp.im(r) == 0:
                continue                                         # the -w partner of a positive root
            if sp.im(r) != 0 and (sp.re(r) < 0 or (sp.re(r) == 0 and sp.im(r) < 0)):
                continue
        Kn = K.subs(W_, r)
        N = Kn.nullspace()
        Kp = sp.diff(K, W_).subs(W_, r)
        if sp.im(r) != 0:
            modes.append((sp.nsimplify(sp.expand(r ** 2)), 'unstable', m))
            continue
        if r == 0:
            modes.append((0, 'zero', m))
            continue
        s = [sp.sign(sp.nsimplify(sp.expand(r * (v.T * Kp * v)[0]))) for v in N]
        modes.append((sp.nsimplify(sp.expand(r ** 2)), s, m))
    return modes, d, ('extra gauge: removed block fields %s' % removed) if removed else ''


# ================================================================== moving frames (numerical)

import numpy as np, scipy.linalg as sl

def frame_mats(keys, q, kappa, eta_tilde=None):
    pt = np.array([1.0, 0, 0, 0, 0, 0]); ps = np.array([0, q, 0, 0, kappa, 0.0])
    Ka = quad_forms(pt, keys, eta_tilde=eta_tilde); Kc = quad_forms(ps, keys, eta_tilde=eta_tilde)
    Kb = quad_forms(pt + ps, keys, eta_tilde=eta_tilde)
    return {k: (Ka[k], Kb[k] - Ka[k] - Kc[k], Kc[k]) for k in keys}

def reduced(mats, combo, axis):
    keep = [i for i, (kd, a, b) in enumerate(FIELDS) if not (kd == 'h' and axis in (a, b))]
    A = sum(c * mats[k][0] for k, c in combo.items())[np.ix_(keep, keep)]
    B = sum(c * mats[k][1] for k, c in combo.items())[np.ix_(keep, keep)]
    C = sum(c * mats[k][2] for k, c in combo.items())[np.ix_(keep, keep)]
    return A, B, C, keep

def modes(A, B, C, P=-1, tol=1e-6):
    A, B, C = P * A, P * B, P * C
    n = A.shape[0]
    rng = np.random.default_rng(0)
    w0 = 0.37 + 0.71j
    if np.linalg.matrix_rank(w0 * w0 * A + w0 * B + C, tol=1e-9) < n:
        return None
    Z, I = np.zeros((n, n)), np.eye(n)
    L0 = np.block([[Z, I], [-C, -B]]); L1 = np.block([[I, Z], [Z, A]])
    ev, V = sl.eig(L0, L1)
    fin = [(e, V[:n, i]) for i, e in enumerate(ev) if np.isfinite(e) and abs(e) < 1e2]
    out = []
    used = [False] * len(fin)
    for i, (e, v) in enumerate(fin):
        if used[i]:
            continue
        cl = [j for j, (f, _) in enumerate(fin) if abs(f - e) < 1e-5 * max(1, abs(e))]
        for j in cl:
            used[j] = True
        m = len(cl)
        if abs(e.imag) > tol * max(1, abs(e)):
            if e.imag > 0:
                out.append((complex(e * e), 'unstable', m))
            continue
        r = e.real
        if r < -tol:
            continue
        if abs(r) < tol:
            out.append((0.0, 'zero', m)); continue
        K = r * r * A + r * B + C
        u, s, vt = np.linalg.svd(K)
        k = int((s < 1e-7 * max(1, s.max())).sum())
        Nn = vt[-k:].T if k else vt[-1:].T
        Kf = r * Nn.T @ (2 * r * A + B) @ Nn
        sg = np.linalg.eigvalsh((Kf + Kf.T) / 2)
        lab = [int(np.sign(x)) if abs(x) > 1e-7 else 0 for x in sg]
        if k < m:
            lab = lab + ['J'] * (m - k)
        out.append((round(r * r, 8), lab, m))
    return sorted(out, key=lambda t: (np.real(t[0]) if not isinstance(t[0], complex) else -1))

def summary(md):
    if md is None:
        return 'degenerate pencil'
    ghosts = sum(1 for t in md if isinstance(t[1], list) and any((x == 'J') or (x != 'J' and x <= 0) for x in t[1]))
    unst = sum(1 for t in md if t[1] == 'unstable')
    return f'{len(md)} roots, ghosts {ghosts}, unstable {unst}: ' + '; '.join(
        f'{t[0]:.4g}:{t[1]}' if not isinstance(t[0], complex) else f'{t[0]:.3g}:U' for t in md)


def fix_extra(A, B, C, keep, prefer_axis=1, maxdrop=8):
    """remove further fields when the pencil is degenerate (extra gauge symmetry); prefers components along prefer_axis, then tilts"""
    n = A.shape[0]
    w0 = 0.37 + 0.71j
    def rk(idx):
        K = w0 * w0 * A + w0 * B + C
        return np.linalg.matrix_rank(K[np.ix_(idx, idx)], tol=1e-9)
    idx = list(range(n))
    d = n - rk(idx)
    if d == 0:
        return A, B, C, []
    cand = sorted(range(n), key=lambda i: (0 if prefer_axis in FIELDS[keep[i]][1:] else 1, 0 if FIELDS[keep[i]][0] == 'l' else 1))
    dropped = []
    for i in cand:
        if len(dropped) == d:
            break
        trial = [j for j in idx if j != i]
        if len(trial) - rk(trial) == d - len(dropped) - 1:
            idx = trial; dropped.append(FIELDS[keep[i]])
    if len(idx) - rk(idx) != 0:
        return None
    return A[np.ix_(idx, idx)], B[np.ix_(idx, idx)], C[np.ix_(idx, idx)], dropped
