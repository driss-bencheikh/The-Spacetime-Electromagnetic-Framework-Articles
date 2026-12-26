"""Runs every check of the article and writes checks_output.txt. Usage: python3 run_all.py
Needs numpy, scipy, sympy (versions in requirements.txt). The scripts are independent of each other and run in parallel; exit status 0 only if all pass."""
import os, re, subprocess, sys, time, platform
from concurrent.futures import ThreadPoolExecutor
here = os.path.dirname(os.path.abspath(__file__))
S = [('energy_checks.py', 'positive measures of energy, linear couplings, quanta'),
     ('couplings_checks.py', 'couplings that keep the energy'),
     ('normfield_checks.py', 'the norm field and the field reading'),
     ('clock_checks.py', 'the charge and the interior with one clock'),
     ('bodies_checks.py', 'many bodies with one clock'),
     ('systems_checks.py', 'two systems that move past each other'),
     ('structure_checks.py', 'the canonical structure, the frame of the measure, conditions of the bounds')]
def run(s):
    t = time.time(); r = subprocess.run([sys.executable, s], cwd=here, capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS='1')); return s, r.returncode, r.stdout, r.stderr, time.time() - t
with ThreadPoolExecutor(max(2, (os.cpu_count() or 2))) as ex: res = list(ex.map(run, [s for s, _ in S]))
import numpy, scipy, sympy
npass = sum(len(re.findall(r'^PASS ', o, re.M)) for _, _, o, _, _ in res); nfail = sum(len(re.findall(r'^FAIL ', o, re.M)) for _, _, o, _, _ in res); good = nfail == 0 and all(c == 0 for _, c, _, _, _ in res)
out = [f"{npass} checks passed, {nfail} failed; {sum(c == 0 for _, c, _, _, _ in res)} of {len(S)} scripts ended without error", f"Python {platform.python_version()}, numpy {numpy.__version__}, scipy {scipy.__version__}, sympy {sympy.__version__}", ""]
for (s, c, o, e, t), (_, what) in zip(res, S): out += [f"== {s}: {what}", o.rstrip()] + ([f"exit status {c}", e.strip()[-600:]] if c else []) + [""]
open(os.path.join(here, 'checks_output.txt'), 'w').write('\n'.join(out)); print(out[0]); [print(f"{s}: status {c}, {t:.0f} s") for s, c, _, _, t in res]; sys.exit(0 if good else 1)
