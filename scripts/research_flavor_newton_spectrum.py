"""Compare radial detunings with a self-consistent Newtonian mean field, at fixed pump occupations."""

import argparse
import json
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from research_flavor_spin import build_model, saved_kerr_ranges
from research_flavor_forecast import local_forecast
from grav_atom.research_flavor_passage_reduction import bright_coefficients
from grav_atom.research_collective_mode import RadialGrid, make_sector
from grav_atom.research_radial_spectrum import (
    collective_frequencies,
    projected_frequencies,
)
from grav_atom.scalar_io import output_file, read_result


def calculate(source_name, roots_name):
    s, r = read_result(source_name), read_result(roots_name)
    model = build_model(
        deficit=s["deficit"],
        postnewtonian=s["postnewtonian"],
        open_energy_scale=s["open_energy_scale"],
        **saved_kerr_ranges(s),
    )[0]
    a, f, d = s["alpha"], s["fraction"], s["deficit"]
    grid = RadialGrid(48)
    sectors = [
        make_sector(grid, 1, ls, size=size)
        for ls, size in [((1, 3), 18), ((1, 3, 5), 26)]
    ]
    branch = r["branch_scans"][0]
    selected = [
        min(branch, key=lambda x: abs(sum(x["population"]) - n))
        for n in (0.02, 0.25, 0.5, 0.75, 0.9, 0.985)
    ]
    rows = []
    for x in selected + r["crossings"][:1]:
        mass, pop = x["mass"], np.array(x["population"])
        reduced = projected_frequencies(model, pop, mass)
        full = []
        for sector in sectors:
            mu, gaps, _ = collective_frequencies(
                grid, sector, [1, 1 - d], f * pop / mass
            )
            full.append(
                mass**2 / f * (gaps - 2 * (mu[0] - mu[1])) - 2 * d / (f * a * a)
            )
        diff = full[-1] - reduced
        rows.append(
            dict(
                pump_population=pop.tolist(),
                mass=mass,
                newton_reduced=reduced.tolist(),
                newton_self_consistent=full[-1].tolist(),
                difference=diff.tolist(),
                equivalent_deficit_shift=(diff * f * a * a / 2).tolist(),
                basis_difference=(full[-1] - full[0]).tolist(),
            )
        )
    sensitivity = None
    if r["crossings"]:
        columns = np.array(
            [
                [
                    sum(x["population"]),
                    x["tau"],
                    x["frequency"],
                    *x["population"],
                    x["mass"],
                    x["angular"],
                ]
                for x in branch
                if sum(x["population"]) > 0.005
            ]
        )
        N = columns[:, 0]
        spline = PchipInterpolator(N, columns[:, 1:], axis=0)
        sampled = sorted((sum(v["pump_population"]), v["difference"][0]) for v in rows)
        shift = PchipInterpolator(*np.array(sampled).T)
        root = brentq(
            lambda n: spline(n)[1] + shift(n), *[sampled[i][0] for i in (0, -1)]
        )
        time, freq, na, nb, m, j = spline(root)
        dt, df = spline.derivative()(root)[:2]
        slope = (df + shift.derivative()(root)) / dt
        c = bright_coefficients(model, np.array([na, nb]), m, j)
        sensitivity = local_forecast(
            c,
            dict(
                population=[na, nb],
                tau=time,
                frequency_slopes=[slope],
                passage_time=1 / np.sqrt(abs(slope)),
            ),
            float(shift(root)),
        )
    return dict(
        samples=rows,
        has_crossing=bool(r["crossings"]),
        shifted_local_prediction=sensitivity,
        interpretation="Newtonian detuning test at matched occupations and hole mass. "
        "The instantaneous 211 profiles and their density response are solved without expanding "
        "in cloud mass. The reference Hessian retains its ordinary virtual terms. "
        "Spin, relativistic interactions and dissipation are excluded on both sides.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("roots")
    p.add_argument("--output", default="newton.json")
    a = p.parse_args()
    result = calculate(a.source, a.roots)
    output_file(a.output).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(result["samples"][-1])
