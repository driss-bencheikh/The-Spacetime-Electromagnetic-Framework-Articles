# The 67 checks of *The Bounded Interior: Energy, Couplings and Clocks of Bound Bodies in Signature (3,3)*

The scripts need Python 3 with numpy, scipy and sympy (`requirements.txt`); `run_all.py` runs them in parallel in about half a minute and records the output in `checks_output.txt`. pe-7 and pe-8 are symbolic and nf-5 is exact; the others are numerical, most of them with random data. They test the statements and do not replace the proofs.

## `energy_checks.py`

| check | content |
|---|---|
| pe-1 | positive forms eta theta: nine parameters, invariant under all boosts only for eta itself |
| pe-2 | with duality three parameters, equal to twice the energy density of an observer |
| pe-3 | the infimum over all measures is \|eta(X,X)\|, over the measures with duality \|q\| |
| pe-4 | K with bounded motion: a commuting theta exists, its energy is conserved and positive |
| pe-5 | two rates: bounded iff 2 c_max < \|a - b\| |
| pe-6 | common rate: an arbitrarily weak mixing coupling makes the motion grow; definite eigenspaces are safe |
| pe-7 | L = alpha S + beta E0: energy density (alpha + beta S/E0) E6 |
| pe-8 | its waves: determinant (exact) |
| pe-9 | the same from the Hessian in random frames: growth for E0 alone, none for 0 <= beta <= alpha |
| pe-10 | the mass of a whole field is at least the integral of E0 (random superpositions of plane waves in a box) |
| pe-11 | hidden times: a positive conserved form per wave exactly for real frequency |
| pe-12 | E0 alone: in every frame some direction has a growing wave |
| pe-13 | the shifted interior (Part I, Thm 9.12): both signs of energy at every frequency; a small coupling makes it grow |
| pe-14 | E+/kappa under slow change of the rate and at the parametric resonance |
| pe-15 | boosts keep the invariants of (X, P) and make E+ large |
| pe-16 | number of quanta of a wave packet for three observers |

## `couplings_checks.py`

| check | content |
|---|---|
| sc-1 | the identity for the change of the energy along any lapse, connection and measure |
| sc-2 | compact connections, any strength and time dependence: safe with Hooke's term, unsafe in the square |
| sc-3 | a rotation of two times (the charge of matter): the square grows, Hooke's form does not |
| sc-4 | a dynamical lapse and gauge variable: E+ constant, also at resonance; g phi eta grows |
| sc-5 | free fall in Schwarzschild: the energy of the falling body's measure is constant |
| sc-6 | an accelerated body: growth at most exp(2 a tau), attained; Fermi-Walker transport: none |
| sc-7 | phase space: every coupling that commutes with E+ (mixing, quartic, time-dependent) keeps E+ |
| sc-8 | the split of g x.y into a safe and a dangerous part |
| sc-9 | boosts and E+ generate su(3,3), 35 generators, orbits of dimension 11 |
| sc-10 | first-order test for a nonlinear coupling: change of E+ independent of eps for eta^2, small for its average |
| sc-11 | unequal rates: Hooke's form is bounded iff beta is not between the rates; the square iff beta^2 != k1 k2 |
| sc-12 | both halves safe for confining nonlinear H1(x) - H2(y) |

## `normfield_checks.py`

| check | content |
|---|---|
| nf-1 | norm field (8 parameters) and velocity (3) give the measure (9): g_theta = 2 u u - g~ |
| nf-2 | random Kaluza-Klein metric: D theta = boosts by half the electric fields; identity and bound for E+ |
| nf-3 | three connections on the same orbit: Levi-Civita of g (E+ changes), norm-compatible (constant), Levi-Civita of g~ (constant, also with normal momentum) |
| nf-4 | constant field: growth rate = \|E\|; wave pulse: bounded |
| nf-5 | the fermion form does not see the mixed part of the connection |
| nf-6 | two bodies coupled by the two vectors: E+ grows |
| nf-7 | field reading with back-reaction: force, conserved quantities, rate 2\|a\| |

## `clock_checks.py`

| check | content |
|---|---|
| ci-1 | charge conservation = connection in so(1,3)+so(2); then a freely falling body keeps E+ |
| ci-2 | charged body: E+ constant for gyromagnetic ratio 2 only |
| ci-3 | light couples linearly to the three spaces only (jets of vacuum fields up to third order) |
| ci-4 | coupling to light: negative spatial energy grows, positive loses energy |
| ci-5 | two charged ends in light: \|y\|^2 <= 2H/(mu kappa^2) at strong coupling |
| ci-6 | the phase space of y is Part I's R^{3,3}: energy E_6, Lagrangian the split form; rotations of any kind keep it bounded |
| ci-7 | random couplings of size 0.3: definite energy always bounded, split energy not |
| ci-8 | tides along an orbit |

## `bodies_checks.py`

| check | content |
|---|---|
| cm-1 | one clock: commutant of the permutations; examples with two clocks and with a complex clock |
| cm-2 | n+1 bodies: first-order law on R^{3n,3n}, energy, sharp bound by the network resistance |
| cm-3 | three springs, one may push |
| cm-4 | body energies |
| cm-5 | couplings that ran away in Part III |
| cm-6 | four charged bodies, light and electrostatic force, finite size |
| cm-7 | relativistic bodies on one clock |
| cm-8 | relativistic levels of two equal bodies |

## `systems_checks.py`

| check | content |
|---|---|
| ts-1 | three clocks |
| ts-2 | the relativity algebra with interiors and an interaction |
| ts-3 | without interaction the pair is the sum of two free systems |
| ts-4 | relativistic passage: interiors bounded |
| ts-5 | the interior of a moving system is its clock |
| ts-6 | slow passage, split interior against one clock |
| ts-7 | exchange of quanta at equal and unequal rates |
| ts-8 | light and electrostatic force, two pairs |
| ts-9 | two systems in orbit around each other for a long time |

## `structure_checks.py`

| check | content |
|---|---|
| st-1 | on the motions X' = -kappa G X the canonical form and the energy of the split theory are zero |
| st-2 | constant forms invariant under common rotations: one, the matrix G; with it the flow gives the energy E_6; without rotations there are nine |
| st-3 | a turning b = diag(A, B) keeps the canonical form exactly for A = B; the charge of the split interior becomes p . J0 y |
| st-4 | a carried measure: constant energy, growing coordinates |
| st-5 | charged body in a constant electric field: energy ratio cosh((g - 2) a tau) |
| st-6 | networks with one repulsive pair: sharp bound with the pseudoinverse |
| st-7 | exchange of quanta at strong coupling and low speed: the integrated phase, not its first order |
