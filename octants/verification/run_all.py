"""Runs every check of the article and writes checks_output.txt. Usage: python3 run_all.py
Needs numpy, scipy, sympy (versions in requirements.txt). The scripts are independent of each other and run in parallel; exit status 0 only if all pass."""
import os, re, subprocess, sys, time, platform
from concurrent.futures import ThreadPoolExecutor
here = os.path.dirname(os.path.abspath(__file__))
S = [('sphere_checks.py', 'general octants, waves, clocks, averages'), ('metrics_checks.py', 'octant metrics, duality, stress, clock flow, rungs'), ('varying_checks.py', 'octants that turn from point to point'),
     ('pair_checks.py', 'pairs of octants, the field of a charge'), ('displacement_checks.py', 'from a field to a displacement'), ('charges_checks.py', 'two charges, the clock in a field'), ('moving_checks.py', 'charges and masses in uniform motion'), ('three_checks.py', 'three charges and three masses'),
     ('gravity_checks.py', 'gravity at one point'), ('matter_checks.py', 'matter and its charge'), ('bound_checks.py', 'bound bodies')]
def run(s):
    t = time.time(); r = subprocess.run([sys.executable, s], cwd=here, capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS='1')); return s, r.returncode, r.stdout, r.stderr, time.time() - t
with ThreadPoolExecutor(max(2, (os.cpu_count() or 2))) as ex: res = list(ex.map(run, [s for s, _ in S]))
import numpy, scipy, sympy
npass = sum(len(re.findall(r'^PASS ', o, re.M)) for _, _, o, _, _ in res); nfail = sum(len(re.findall(r'^FAIL ', o, re.M)) for _, _, o, _, _ in res); good = nfail == 0 and all(c == 0 for _, c, _, _, _ in res)
out = [f"{npass} checks passed, {nfail} failed; {sum(c == 0 for _, c, _, _, _ in res)} of {len(S)} scripts ended without error", f"Python {platform.python_version()}, numpy {numpy.__version__}, scipy {scipy.__version__}, sympy {sympy.__version__}", ""]
for (s, c, o, e, t), (_, what) in zip(res, S): out += [f"== {s}: {what}", o.rstrip()] + ([f"exit status {c}", e.strip()[-600:]] if c else []) + [""]
open(os.path.join(here, 'checks_output.txt'), 'w').write('\n'.join(out)); print(out[0]); [print(f"{s}: status {c}, {t:.0f} s") for s, c, _, _, t in res]; sys.exit(0 if good else 1)
