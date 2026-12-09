"""Follow the same pair of particles around holes of different mass and spin.

Run next to the scripts of the v1.0.0 computational release. Each case has
its own directory; the prediction is written before the open evolution.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
D = 0.00023367585760774224
# alpha at the reference hole, reference cloud fraction, initial light/heavy ratio.
CASES = {
    "lighter": (.0788, .032, 1.),
    "early": (.0795, .032, 1.),
    "reference": (.08, .032, 1.),
    "heavier": (.0804, .032, 1.),
    "lower_spin": (.08075, .016, 1.),
    "lower_spin_miss": (.08126, .016, 1.),
    "small_light_seed": (.08, .032, .1),
    "larger_seeds": (.08, .032, 1.),
    # Endpoint checks predicted by interpolating the two-pump frequencies
    # at X=0.25 and 0.95 between the early and reference mass histories.
    "edge_low": (.0793684, .032, 1.),
    "edge_high": (.0801092, .032, 1.),
}


def run_case(name, directory, stage, spectrum=False):
    alpha, fraction, ratio = CASES[name]
    seed_log = -120. if name == "larger_seeds" else -180.
    directory.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, SCALAR_RUNS=str(directory.resolve()), SCALAR_FRESH="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")

    def run(step, script, *args):
        output = directory / (step + ".json")
        if not output.exists():
            print(f"{name}: {step}", flush=True)
            with (directory / (step + ".log")).open("w", encoding="utf-8") as log:
                subprocess.run([sys.executable, str(HERE / ("research_flavor_" + script + ".py")),
                                *args, "--output", output.name], env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
        return json.loads(output.read_bytes())

    source = run("formation", "formation", "--alpha", str(alpha), "--fraction", str(fraction),
                 "--deficit", str(D), "--seed-ratio", str(ratio), "--seed-log", str(seed_log),
                 "--radial-mobility",
                 "--energy-scale", ".95", "--postnewtonian", "leading", "--samples", "801")
    if (source["alpha"], source["fraction"], source["deficit"],
        source["restricted_formation"]["seed_ratio"], source["restricted_formation"]["seed_log"], source["open_energy_scale"],
        source["postnewtonian"], source["correction"]["configuration"]["radial_mobility"]) != (
            alpha, fraction, D, ratio, seed_log, .95, "leading", True):
        raise ValueError(f"Different formation inputs already in {directory}")
    roots = run("roots", "formation_resonance", "formation.json", "--global-scan")
    run("forecast", "forecast", "formation.json", "roots.json")
    if spectrum:
        run("newton", "newton_spectrum", "formation.json", "roots.json")
    if stage == "forecast":
        return
    if roots["crossings"]:
        run("slow", "slow_formation", "formation.json", "roots.json")
    else:
        run("slow", "slow_formation", "formation.json", "roots.json",
            "--control-width", "32000", "--control-lead", "8")
    run("passage", "formed_passage", "slow.json", "--angular-number", "1e-30")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=CASES)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--stage", choices=("forecast", "passage"), default="passage")
    parser.add_argument("--spectrum", action="store_true",
                        help="Recalculate the Newtonian frequencies with self-consistent orbitals")
    args = parser.parse_args()
    for case in args.cases:
        run_case(case, args.runs / case, args.stage, args.spectrum)
