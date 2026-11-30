"""Run the isolated-Kerr calibration, transfer predictions and independent passages in order."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

SCRIPTS = Path(__file__).resolve().parent
D0 = 0.00023367585760774224
CASES = {
    "calibrated": (0.08, D0, 1.0, "leading"),
    "alpha09": (0.09, D0 * (0.09 / 0.08) ** 2, 1.0, "leading"),
    "unequal": (0.08, D0, 3.0, "leading"),
    "outside": (0.08, D0 - 2e-6, 1.0, "leading"),
    "outside_high": (0.08, D0 + 1e-5, 1.0, "leading"),
    # Halve the displacement from the vacuum fine-structure resonance at alpha=.08.
    "half_cloud": (0.08, (D0 + 0.0002242620584338715) / 2, 1.0, "leading"),
}


def run_case(key, directory, diagnostics=False):
    alpha, deficit, seed_ratio, pn = CASES[key]
    fraction = 0.016 if key == "half_cloud" else 0.032
    directory.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        SCALAR_RUNS=str(directory.resolve()),
        SCALAR_FRESH="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )

    def run(script, output, *args):
        path = directory / (output + ".json")
        if not path.exists():
            print(f"{key}: {output}", flush=True)
            with (directory / (output + ".log")).open("w", encoding="utf-8") as log:
                subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPTS / ("research_flavor_" + script + ".py")),
                        *args,
                        "--output",
                        path.name,
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    check=True,
                )
        return json.loads(path.read_bytes())

    source = run(
        "formation",
        "formation",
        "--alpha",
        str(alpha),
        "--fraction",
        str(fraction),
        "--deficit",
        str(deficit),
        "--seed-ratio",
        str(seed_ratio),
        "--radial-mobility",
        "--energy-scale",
        ".95",
        "--postnewtonian",
        pn,
        "--samples",
        "801",
    )
    if (
        source["alpha"],
        source["fraction"],
        source["deficit"],
        source["restricted_formation"]["seed_ratio"],
        source["postnewtonian"],
        source["correction"]["configuration"]["radial_mobility"],
    ) != (alpha, fraction, deficit, seed_ratio, pn, True):
        raise ValueError("Different physical inputs in run directory")
    roots = run("formation_resonance", "roots", "formation.json", "--global-scan")
    run("forecast", "forecast", "formation.json", "roots.json")
    if roots["crossings"]:
        run("slow_formation", "slow", "formation.json", "roots.json")
        run("formed_passage", "passage", "slow.json", "--angular-number", "1e-30")
    else:
        run(
            "slow_formation",
            "slow",
            "formation.json",
            "roots.json",
            "--control-width",
            "32000",
            "--control-lead",
            "60" if key == "outside_high" else "8",
        )
        run("formed_passage", "passage", "slow.json", "--angular-number", "1e-30")
    if diagnostics:
        run("spectators", "spectators", "formation.json", "roots.json")
        if key in ("calibrated", "alpha09"):
            run("newton_spectrum", "newton", "formation.json", "roots.json")
            run("virtual_population", "virtual", "passage.json")
        if key == "calibrated":
            run(
                "formed_passage",
                "off",
                "slow.json",
                "--conversion-off",
                "--angular-number",
                "1e-30",
            )
        if key == "alpha09":
            run(
                "spectators",
                "spectators_refined",
                "formation.json",
                "roots.json",
                "--order",
                "56",
                "--max-n",
                "12",
                "--energy-nodes",
                "17",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", nargs="+", choices=CASES)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--diagnostics", action="store_true")
    a = p.parse_args()
    for case in a.cases:
        run_case(case, a.runs / case, a.diagnostics)
