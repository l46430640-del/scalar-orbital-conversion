# Resonant Particle Conversion in a Growing Black Hole Cloud

Calculation code and numerical data for the Letter and Supplemental Material.
Particle counts are in units of the reference particle number for each cloud.
The [MIT License](LICENSE) applies to the code, numerical data, and figure sources in this repository.

| Paper result | Files |
| --- | --- |
| Fig. 1: pair energies and bound orbitals | `paper/pair-energies.svg` |
| Fig. 2: net light particles produced, with and without conversion | `data/physical_checks/calibrated.json.gz` and `calibrated_off.json.gz`; the column names, time origin and count offsets are in `summary.json` in the same directory |
| Table S1: predicted and evolved yields | `paper/passage-inputs.json` gives the oscillator inputs in table order. The corresponding `forecast` and `measured` results are in `data/physical_checks/summary.json`. |
| Table S2: the same two particles around holes of different mass and spin | `data/fixed_masses/summary.json` gives the physical inputs, crossings and yields. `traces.json.gz` in that directory includes the frequencies of both radial oscillations during growth and the particle counts. |
| Frequency crossings, mass differences outside resonance, radiation, higher orbits and the self-consistent Newtonian spectrum | `data/physical_checks/` contains the case summaries and compact formation and passage traces. `data/histories/<case>/` holds the full formation, crossing, slow-growth and orbital evolution records, including amplitudes and horizon and escape counts. |
| Later evolution with leading horizon rates | `data/flavor_formed_passage_pn.json.gz` and `data/flavor_formed_passage_pn_late.json.gz` end at 20 and 120 passage times after the crossing. The three upstream files are alongside them. This is a separate evolution from Fig. 2. |

The four Table S1 cases are `calibrated`, `alpha09`, `unequal` and `half_cloud`.
`outside` and `outside_high` use mass differences on either side of the resonance interval for the reference cloud.
All compressed files are gzip-compressed JSON.

## Using the archive

Use Python 3.11 and run from the repository root:

```sh
python -m pip install -r requirements.txt
python paper/reproduce_passage.py
python paper/figures.py
```

The first script prints the four predicted percentages in Table S1. The second writes both figures to `paper/`; exporting Fig. 1 requires Inkscape on PATH or the `INKSCAPE` environment variable.

The field equations, Kerr spectrum and numerical solvers are in `src/`. To regenerate the six calibrated growth histories, their controls and spectral calculations in a new directory:

```sh
python scripts/research_flavor_cases.py calibrated alpha09 unequal half_cloud outside outside_high --diagnostics --runs runs/cases
python scripts/research_flavor_evidence.py --export runs/cases --archive runs/observables
```

## Fixed particle masses

In Table S2 the rows are `lighter`, `early`, `lower_spin`, `reference`,
`lower_spin_miss` and `heavier`. The Fig. 2 trajectory is reused for `reference`.
All cases keep the fractional particle mass difference fixed. Particle counts are fractions
of the cloud's own reference number. For a crossing, the evolved yield is the mean over
15 to 20 passage times after the first frequency match. For a cloud that misses,
the archive reports the largest absolute net count sampled during growth to 0.99
of the reference population. The two mass interval endpoints use the growing 211 clouds
alone. Two other cases change the initial occupations.

Reconstruct the counts and identify sign changes of both frequencies from the archived
traces without evolving the clouds again:

```sh
python scripts/research_fixed_mass_results.py
```

To regenerate the archive from the equations in a new directory:

```sh
python scripts/research_fixed_masses.py lighter early reference heavier lower_spin lower_spin_miss small_light_seed larger_seeds --runs runs/fixed
python scripts/research_fixed_masses.py edge_low edge_high --stage forecast --runs runs/fixed
python scripts/research_fixed_masses.py reference edge_high lower_spin_miss --stage forecast --spectrum --runs runs/fixed
python scripts/research_fixed_mass_results.py --export runs/fixed --archive runs/fixed-archive
```

## Later evolution

The separate late-time calculation uses leading horizon rates. Run the five stages below to start from the seeds, or just the last command to continue the archived first passage. The stage scripts look for inputs in `runs/` first, then in `data/`. Set `SCALAR_RUNS` to change the output directory or `SCALAR_DATA` to read a different archive.

```sh
python scripts/research_flavor_formation.py --deficit .00023367585760774224 --samples 801 --energy-scale .95 --postnewtonian leading --output flavor_formation_screen_pn.json
python scripts/research_flavor_formation_resonance.py flavor_formation_screen_pn.json --global-scan --output flavor_formation_resonance_pn.json
python scripts/research_flavor_slow_formation.py flavor_formation_screen_pn.json flavor_formation_resonance_pn.json --output flavor_slow_formation_pn.json
python scripts/research_flavor_formed_passage.py flavor_slow_formation_pn.json --output flavor_formed_passage_pn.json
python scripts/research_flavor_formed_passage.py flavor_slow_formation_pn.json --continue-from flavor_formed_passage_pn.json --end-width 120 --output flavor_formed_passage_pn_late.json
```
