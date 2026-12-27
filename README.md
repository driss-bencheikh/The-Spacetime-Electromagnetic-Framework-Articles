# The Spacetime–Electromagnetic Framework: Articles

Four articles that continue *The Spacetime–Electromagnetic Framework*, Parts I–III, with their LaTeX sources and the
programs that check their statements — Driss Bencheikh, Independent Researcher.

**Website:** https://sefphysics.org explains the framework by subject, with each result, its conditions and its checks.

**Version 1.0.0 — Preprints** (articles 1–3, 24 December 2026). **Article 4 is not published yet**: it is a draft of 26 December 2026 and may still change.
The PDFs of articles 2 and 3 were replaced on 27 December 2026, under the same versions and DOIs, to credit earlier work by G. Kletetschka. No statement or proof changed.
None of the articles has been peer reviewed.

| | article | PDF | source and checks |
|---|---|---|---|
| 1 | **Displacements and Electromagnetic Fields in Signature (3,3)** — *Two Lorentz structures and the real half-spinors that connect them* | [17 pages](two_readings/two_readings.pdf), [doi:10.5281/zenodo.25615079](https://doi.org/10.5281/zenodo.25615079) | [`two_readings/`](two_readings/), 17 checks |
| 2 | **One Clock from Three Times** — *Positivity, charge and stability in signature (3,3)* | [41 pages](clock/clock.pdf), [doi:10.5281/zenodo.25615273](https://doi.org/10.5281/zenodo.25615273) | [`clock/`](clock/), 87 checks |
| 3 | **Turning Octants** — *Waves, Charges, Gravity and the Common Clock in Signature (3,3)* | [61 pages](octants/turning_octants.pdf), [doi:10.5281/zenodo.25615465](https://doi.org/10.5281/zenodo.25615465) | [`octants/`](octants/), 102 checks |
| 4 | **The Bounded Interior** — *Energy, Couplings and Clocks of Bound Bodies in Signature (3,3)* | **not published yet** — [draft, 33 pages](interior/bounded_interior.pdf) | [`interior/`](interior/), 67 checks |

Each article can be read alone. Articles 1–3 need no knowledge of Parts I–III; article 4 cites results of the three parts and of article 2 by their numbers.

## What the articles do

All four study the space R<sup>3,3</sup>, with three temporal and three spatial directions, and its Clifford algebra.

1. **Displacements and Electromagnetic Fields.** Six numbers with a quadratic form of signature (3,3) can be read as a displacement or as an
   electromagnetic field. The article proves that there are no other readings, determines the maps between the two, and shows that both act on
   one space of real half-spinors, where the action of a field gives the Lorentz force.
2. **One Clock from Three Times.** Which conditions reduce three times to one? The article examines positive densities of matter, the
   charge, and positive energy and stability for light, and states which assumption each step needs.
3. **Turning Octants.** The eight sign triples of the framework, the octants, become points of the continuous group O(3). The article follows
   this through waves, clocks, metrics and pairs of octants. It gives a rule that returns the retarded displacement of a charge from the field and
   its first derivatives. It proves how many derivatives at one point are enough to separate several charges at rest or in uniform motion, and treats the same questions for gravity.
4. **The Bounded Interior** (not published yet). The two ends of a bound body in R<sup>3,3</sup> have three times and three lengths between them, and the energy of this
   interior has no lower bound. The article determines all positive energies that could take its place and which couplings keep them. It then postulates that
   the energy of the interior is positive. Three positions and their momenta remain, with the same law of motion, a positive energy and a lowest quantum state.
   This is extended to many bodies with one common clock, to fast bodies and to two systems that pass each other.

## What they do not claim

The physical laws used are the standard ones, and no new prediction is made. "Not found in the literature" in an article means that a limited search
did not find a statement; it is not a claim of priority. The programs test identities and numbers in explicit cases; they do not replace the proofs.

## Related work

[`RELATED_WORK.md`](RELATED_WORK.md) lists papers by other authors that overlap with the framework, with what is shared, what differs and where they are cited.

## The three parts of the framework

| part | title | record |
|---|---|---|
| I | *Mathematical Structures and Obstructions in Split-Signature Clifford Geometry* (version 1.0.3) | [doi:10.5281/zenodo.25557942](https://doi.org/10.5281/zenodo.25557942) · [repository](https://github.com/driss-bencheikh/spacetime-electromagnetic-framework) |
| II | *Field Dynamics, Clifford Transport and a One-Family Pati–Salam Construction* (version 1.0.0) | [doi:10.5281/zenodo.24517088](https://doi.org/10.5281/zenodo.24517088) · [repository](https://github.com/driss-bencheikh/The-Spacetime-Electromagnetic-Framework-Part-2) |
| III | *Clifford Sectors, Three Chiral Families and a Conditional Parent Action with Gravity* (version 1.0.1) | [doi:10.5281/zenodo.25518935](https://doi.org/10.5281/zenodo.25518935) · [repository](https://github.com/driss-bencheikh/The-Spacetime-Electromagnetic-Framework-Part-III) |

## Running the checks

Python 3 with NumPy, SciPy, SymPy and mpmath (`requirements.txt`; the records were made with Python 3.13):

```
pip install -r requirements.txt
python3 two_readings/two_readings_checks.py
python3 clock/verification/run_all.py
python3 octants/verification/run_all.py
python3 interior/verification/run_all.py
```

Every check prints one line `PASS` or `FAIL`; a program ends with status 0 only if all its checks pass. The first takes a few seconds, the others
about a minute or less each. The lists of the checks are in [`clock/verification/CHECKS.md`](clock/verification/CHECKS.md),
[`octants/verification/CHECKS.md`](octants/verification/CHECKS.md) and [`interior/verification/CHECKS.md`](interior/verification/CHECKS.md). The recorded output is in the files `checks_output.txt`; the three `run_all.py` programs write theirs anew.

## Building the PDFs

pdfLaTeX (TeX Live) is needed, no BibTeX:

```
sh clock/build.sh
sh octants/build.sh
sh interior/build.sh
cd two_readings && pdflatex two_readings && pdflatex two_readings && pdflatex two_readings
```

## Use of AI assistance

Each article states in its Methods section how the AI systems Claude (Anthropic) and ChatGPT (OpenAI, for reviews) were used. The author takes full
responsibility for the content.

## Licences

Articles and documentation: [CC BY 4.0](LICENSE-CC-BY-4.0.txt). Programs: [MIT](LICENSE-MIT.txt). [`LICENSE.md`](LICENSE.md) states which files each licence covers.

## Citation

Please cite the article you use, for example:

> Driss Bencheikh, *Turning Octants: Waves, Charges, Gravity and the Common Clock in Signature (3,3)*, Zenodo preprint,
> version 1.0.0, 2026, https://doi.org/10.5281/zenodo.25615465

Article 4 is not published yet and has no DOI. If you refer to it, please call it an unpublished draft and give its date.

Machine-readable metadata: [`CITATION.cff`](CITATION.cff).
