# The 102 checks of *Turning Octants: Waves, Charges, Gravity and the Common Clock in Signature (3,3)*

The scripts need Python 3 with numpy, scipy and sympy; `run_all.py` runs them in parallel in about half a minute and records the output. Most checks are numerical, in double precision, with derivatives by finite differences or by exact Taylor series; some identities of `sphere_checks.py` are exact.


## `sphere_checks.py`

| check | content |
|---|---|
| os-1, os-2 | spinor, null plane and rotation; corners, quaternion units, rotations of the times |
| os-3, os-13 | eight waves and the Dirac equation of $\mathbb R^{3,3}$; no Maxwell waves on the field octants |
| os-4, os-12 | superposition over $SO(3)$ and over the sphere of directions; radii |
| os-5, os-6 | metrics on the sphere, signatures and their measure |
| os-7, os-15 | stationary octants and their indices; clock flow on matrices |
| os-8, os-14 | polar decomposition; directions reached by stationary octants |
| os-9, os-10, os-11 | duality, antipode and pairs; averages up to degree three; topology at rungs one to three |

## `metrics_checks.py`

| check | content |
|---|---|
| me-1, me-2 | octant planes, clock operators, metrics and signatures; naturality |
| me-3, me-4 | duality, rotated planes, annihilators of mixtures; every pure field direction |
| me-5, me-6, me-7 | stress, energy, energy flow, uniqueness; spectrum; isotropy of the clock |
| me-8, me-9, me-10 | clock flow and pairing; rungs one to three; pairs of octants at the second rung |

## `varying_checks.py`

| check | content |
|---|---|
| of-1, of-2, of-3 | integrability; implicit solution; wave equation, Dirac equation and conservation laws |
| of-4, of-5, of-6 | global field and its determinant; conserved integral; one clock |
| of-7, of-8, of-9 | null fields; rays, shear and twist; Maxwell's equations for the knot |
| of-10, of-11, of-12 | local rotations of the times; higher rungs; curved arenas |

## `pair_checks.py`

| check | content |
|---|---|
| oc-1, oc-2, oc-3 | decomposition for both roots; relative rotation; rest observer |
| oc-4, oc-5, oc-6 | field of a moving charge; flux and indices; turn along a ray |
| oc-7, oc-8 | transport law; octant field in six dimensions |
| oc-9 to oc-12 | invariance of $\theta$; second direction; ring; the knot at size zero |

## `displacement_checks.py`

| check | content |
|---|---|
| fd-1 to fd-4 | rules at one point; linear and quadratic rules with derivatives, counted by linear algebra |
| fd-5 to fd-8 | displacement of a moving charge; uniqueness; second derivatives; what first derivatives leave open |
| fd-9, fd-10, fd-11 | second root; covariance; fields with straight rays |

## `charges_checks.py`, `charges_search.py`

| check | content |
|---|---|
| tc-1 to tc-5 | test matrix; light along the rays; two charges at rest; $\mathbf E\cdot\mathbf B$ of two moving charges |
| tc-6 to tc-9 | ranks for one to six charges; special positions; two pairs with the same first derivatives; recovery |
| tc-10, tc-11 | clock and potential; groups that preserve $P$ or $u$ |
| tc-12 | charges and masses at rest: when finitely many derivatives suffice; the exception on a line |

## `moving_checks.py`

| check | content |
|---|---|
| tc-13 | closed form of the field along complex light directions |
| tc-14 | charges and masses in uniform motion at special positions, orders two and three |
| tc-15, tc-16 | coefficients and order of vanishing; neighbourhood of the exception; acceleration along a line |
| tc-17 | magnetic field and magnetic tide along the worldline of an observer |
| tc-20 | two charges with the same magnetic record for one observer; the curve of sets on a ray |

## `three_checks.py`

| check | content |
|---|---|
| tc-18 | static fields and tides of two and more velocities: when they can cancel |
| tc-19 | six charges and six masses at special positions, orders four and five, exact arithmetic |

## `gravity_checks.py`

| check | content |
|---|---|
| gc-1, gc-2, gc-3 | rules at one point; one mass; charge and mass of one body |
| gc-4, gc-5, gc-6 | two masses at rest; slow masses; far away |
| gc-7, gc-8, gc-9 | ranks and recovery of $P$; two centres; Reissner–Nordström and Kerr–Newman |
| gc-10, gc-11 | eight octants of a tide; temporal triple |

## `matter_checks.py`

| check | content |
|---|---|
| mc-1, mc-2 | positive laws for all signatures; charges of a positive law |

## `bound_checks.py`

| check | content |
|---|---|
| bc-1 to bc-4 | momentum with attraction; wobble; the metric used; first order in the velocities |
| bc-5 to bc-9 | ranks; reading a bound pair near and far; weighing two and three charges by light |
