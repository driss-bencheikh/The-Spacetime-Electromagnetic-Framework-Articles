"""Runs every check of the paper and writes checks_output.txt. Usage: python3 run_all.py
Needs numpy, scipy, sympy (versions in requirements.txt). The scripts are independent of each other and run in parallel; exit status 0 only if all pass."""
import os, re, subprocess, sys, time, platform
from concurrent.futures import ThreadPoolExecutor
here = os.path.dirname(os.path.abspath(__file__))
S = [('cf_checks.py', 'light alone, the weights as fields'), ('cf_recheck.py', 'cones from the law, independent code'), ('cc_checks.py', 'light and matter'), ('oc_checks.py', 'positive matter, the charge'),
     ('ec_checks.py', 'the electric charge at the second rung'), ('la_checks.py', 'light outside the four directions'), ('lg_checks.py', 'gravity on the leaves'), ('new_checks.py', 'statements added in the paper')]
def run(s):
    t = time.time(); r = subprocess.run([sys.executable, s], cwd=here, capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS='1')); return s, r.returncode, r.stdout, r.stderr, time.time() - t
with ThreadPoolExecutor(max(2, (os.cpu_count() or 2))) as ex: res = list(ex.map(run, [s for s, _ in S]))
import numpy, scipy, sympy
npass = sum(len(re.findall(r'^PASS ', o, re.M)) for _, _, o, _, _ in res); nfail = sum(len(re.findall(r'^FAIL ', o, re.M)) for _, _, o, _, _ in res); good = nfail == 0 and all(c == 0 for _, c, _, _, _ in res)
out = [f"{npass} checks passed, {nfail} failed; {sum(c == 0 for _, c, _, _, _ in res)} of {len(S)} scripts ended without error", f"Python {platform.python_version()}, numpy {numpy.__version__}, scipy {scipy.__version__}, sympy {sympy.__version__}", ""]
for (s, c, o, e, t), (_, what) in zip(res, S): out += [f"== {s}: {what}", o.rstrip()] + ([f"exit status {c}", e.strip()[-600:]] if c else []) + [""]
open(os.path.join(here, 'checks_output.txt'), 'w').write('\n'.join(out)); print(out[0]); [print(f"{s}: status {c}, {t:.0f} s") for s, c, _, _, t in res]; sys.exit(0 if good else 1)
