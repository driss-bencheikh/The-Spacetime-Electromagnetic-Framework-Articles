"""Search for other pairs of charges with the same local data (four cases, random starts, one process per case).
For each case: 40 starts with the field and its first derivatives, 40 with the second derivatives as well. Prints every pair of displacements found."""
import os; os.environ['OPENBLAS_NUM_THREADS'] = '1'
import warnings; from multiprocessing import Pool
import numpy as np
from scipy.optimize import least_squares
from jets import total, jac, random_charges
def run(case):
    warnings.filterwarnings('ignore'); g = np.random.default_rng(100 + case); P = random_charges(g, 2, 4); fmt = lambda q: '  '.join('(%.3f, %.3f, %.3f)' % t for t in sorted(tuple(np.round(r[1:4], 3) + 0.) for r in q)); out = [f'case {case}: true pair {fmt(P)}']
    for m, kin in ((1, 3), (2, 4)):
        y = total(P[:, :4 + 3 * kin], m, kin); S = {}
        for _ in range(40):
            try: s = least_squares(lambda p: total(p, m, kin) - y, random_charges(g, 2, kin).ravel(), jac=lambda p: jac(p, m, kin), x_scale='jac', max_nfev=120, ftol=1e-15, xtol=1e-15, gtol=1e-15)
            except Exception: continue
            if np.linalg.norm(s.fun) < 1e-9 * np.linalg.norm(y): k = fmt(s.x.reshape(2, -1)); S[k] = S.get(k, 0) + 1
        out += [f'  derivatives up to order {m}: {len(S)} pair(s)'] + [f'    {k}   found {n} times' + ('   (true)' if k == fmt(P) else '') for k, n in S.items()]
    return '\n'.join(out)
if __name__ == '__main__':
    with Pool(4) as p: print('\n'.join(p.map(run, range(4))))
