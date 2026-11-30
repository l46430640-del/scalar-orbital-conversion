"""Reconstruct the higher radial orbitals in the Coulomb response to an actual passage."""

import argparse
import json
import numpy as np
from scipy.special import eval_genlaguerre, gammaln
from research_flavor_spin import build_model, saved_kerr_ranges
from grav_atom.scalar_io import output_file, read_result


def calculate(passage, max_n=10):
    entry = read_result(passage)
    s = read_result(entry["source_file"])
    model = build_model(
        deficit=s["deficit"],
        postnewtonian=s["postnewtonian"],
        open_energy_scale=s["open_energy_scale"],
        **saved_kerr_ranges(s),
    )[0]
    d = model.dispersion
    h = entry["case"]["history"]
    z = np.array(h["amplitudes_real"]) + 1j * np.array(h["amplitudes_imag"])
    mass = np.array(h["mass"])
    slots = [0, 1, 6, 7]
    q = np.array([1.0, 1 - s["deficit"]])
    f, alpha = s["fraction"], s["alpha"]
    r = model.fields.grid.r
    rows = []
    for n in range(4, max_n + 1):
        total = np.zeros(len(z))
        extra = np.zeros(len(z))
        gaps = []
        for a in (0, 1):
            for ell in (1, 3):
                x = (2 * q[a] ** 2 / n) * r
                norm = (2 * q[a] ** 2 / n) ** 1.5 * np.exp(
                    0.5 * (gammaln(n - ell) - np.log(2 * n) - gammaln(n + ell + 1))
                )
                radial = (
                    norm
                    * np.exp(-x / 2)
                    * x**ell
                    * eval_genlaguerre(n - ell - 1, 2 * ell + 1, x)
                )
                env, exc = np.zeros(len(z)), np.zeros(len(z))
                for (species, shell, m, multipole), groups in d.sources.items():
                    if (species, m, multipole) != (a, 1, ell):
                        continue
                    gap = d.energies[a, shell] + q[a] ** 3 / (2 * n * n)
                    amp = np.zeros(len(z), complex)
                    excited = np.zeros_like(amp)
                    for (i, j, k), coeff in groups.items():
                        if not all(v in slots for v in (i, j, k)):
                            continue
                        c = coeff @ (model.fields.weights * radial)
                        term = (
                            z[:, i]
                            * z[:, j]
                            * z[:, k].conj()
                            * (c[0] + (alpha * mass) ** 2 * (c[1] + c[2]))
                        )
                        amp += term
                        if 1 in (i, j, k) or 7 in (i, j, k):
                            excited += term
                    if np.any(amp):
                        gaps.append(abs(gap))
                    env += f / mass * abs(amp / gap)
                    exc += f / mass * abs(excited / gap)
                total += env**2
                extra += exc**2
        rows.append(
            dict(
                n=n,
                min_bare_gap_EB=min(gaps),
                max_number_envelope=float(max(total)),
                max_from_sources_containing_311=float(max(extra)),
            )
        )
    return dict(
        source=passage,
        cases=rows,
        interpretation="Projection of the already eliminated Coulomb response on n>=4, l=1,3, m=1. "
        "Carrier magnitudes add for an envelope. The total includes static distortion, "
        "and the 311-source envelope is not a difference of species abundances.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("passage")
    p.add_argument("--max-n", type=int, default=10)
    p.add_argument("--output", default="virtual.json")
    a = p.parse_args()
    result = calculate(a.passage, a.max_n)
    output_file(a.output).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(result["cases"])
