"""Predict transfer from the restricted pump crossing before opening the cloud trajectory."""

import argparse
import json
import numpy as np
from scipy.integrate import solve_ivp
from research_flavor_spin import build_model, saved_kerr_ranges
from grav_atom.research_flavor_passage_reduction import (
    bright_coefficients,
    cubic_orbit_action,
)
from grav_atom.scalar_io import read_result, output_file


def calculate(source_name, roots_name):
    source, roots = read_result(source_name), read_result(roots_name)
    if roots["source_file"] != source_name:
        raise ValueError("Inconsistent restricted history")
    result = dict(
        source_file=source_name,
        resonance_file=roots_name,
        crossings=len(roots["crossings"]),
        alpha=source["alpha"],
        deficit=source["deficit"],
        seed_ratio=source["restricted_formation"].get("seed_ratio", 1.0),
    )
    if not roots["crossings"]:
        return dict(
            **result,
            minimum_frequency_abs=[
                min(abs(r["frequency"]) for r in branch)
                for branch in roots["branch_scans"]
            ],
        )
    row = roots["crossings"][0]
    model = build_model(
        refined=source["refined"],
        deficit=source["deficit"],
        postnewtonian=source["postnewtonian"],
        open_energy_scale=source["open_energy_scale"],
        **saved_kerr_ranges(source),
    )[0]
    c = bright_coefficients(
        model, np.array(row["population"]), row["mass"], row["angular"]
    )
    return dict(**result, **local_forecast(c, row))


def local_forecast(c, row, shift=0.0):
    k, eta = c["cubic"], -abs(complex(c["source_real"], c["source_imag"]))
    T, slope, delta = (
        row["passage_time"],
        row["frequency_slopes"][-1],
        c["frequency"] + shift,
    )
    if k >= 0 or slope >= 0 or eta == 0:
        raise ValueError(
            "This fold prediction requires a driven mode with negative cubic shift and downward chirp"
        )

    def solve(start):
        roots = np.roots([k, 0.0, delta + slope * start * T, eta])
        initial = min((x.real for x in roots if abs(x.imag) < 1e-12), key=abs)

        def rhs(t, a):
            return -1j * T * ((delta + slope * t * T + k * abs(a) ** 2) * a + eta)

        solved = solve_ivp(
            rhs,
            (start, 20.0),
            [complex(initial)],
            method="DOP853",
            rtol=1e-10,
            atol=1e-13,
            max_step=0.1,
        )
        if not solved.success:
            raise ArithmeticError(solved.message)
        return 2 * cubic_orbit_action(solved.y[0, -1], delta + 20 * T * slope, k, eta)

    fold = 3 * abs(k) * (abs(eta) / (2 * abs(k))) ** (2 / 3)
    return dict(
        pump_population=row["population"],
        tau=row["tau"],
        T=T,
        slope=slope,
        eta=eta,
        kappa=k,
        chirp=abs(slope) / fold**2,
        prediction=solve(-60.0),
        prediction_start_minus40=solve(-40.0),
        other_mode_gap=abs(c["other_frequency"] - c["frequency"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("roots")
    p.add_argument("--output", default="forecast.json")
    a = p.parse_args()
    result = calculate(a.source, a.roots)
    output_file(a.output).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(result)
