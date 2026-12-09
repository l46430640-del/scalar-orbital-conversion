"""Archive fixed-mass growth histories and check the yields against the fluxes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from research_fixed_masses import CASES, D
from research_flavor_evidence import metrics, pack, read, trace_rows, unpack

ROOT = Path(__file__).resolve().parents[1]
EDGES = {"edge_low", "edge_high"}
SPECTRA = {"reference", "edge_high", "lower_spin_miss"}


def observables(item, tracks):
    """Reconstruct the crossings and the particle count without the field solver."""
    b = np.array(tracks["growth"])
    assert np.all(np.diff(b[:, 0]) > 0)
    np.testing.assert_allclose(sum(b[-1, 1:3]), .99, atol=1e-7, rtol=0)
    crossings = sorted((b[i, 0], b[i + 1, 0], branch) for branch in (0, 1)
                       for i in np.flatnonzero(b[:-1, 3 + branch] * b[1:, 3 + branch] < 0))
    assert len(crossings) == len(item["crossings"])
    for (left, right, branch), row in zip(crossings, item["crossings"], strict=True):
        assert left <= row["tau"] <= right and branch == row["branch"]
    if "passage" not in tracks:
        return None
    t = np.array(tracks["passage"])
    slow = np.array(tracks["slow"])
    np.testing.assert_allclose(slow[-1, 0], item["direct_start_tau"], rtol=0, atol=.001)
    slow_net = slow[:, 1] - slow[0, 1]
    if crossings:
        stop = item["crossings"][0]["tau"] + 20 * item["width_tau"]
    else:
        stop = b[-1, 0]
    np.testing.assert_allclose(item["direct_start_tau"] + t[-1, 0], stop, rtol=0, atol=.01)
    m = metrics(t, slow_net[-1], item["width_tau"])
    return dict(mean_fraction=m["net"] if crossings else None,
                max_abs_fraction=max(float(np.max(np.abs(slow_net))), m["max_abs_net"]))


def export_case(name, folder):
    s, r, forecast = (read(folder / (n + ".json")) for n in ("formation", "roots", "forecast"))
    f = s["restricted_formation"]
    alpha, fraction, ratio = CASES[name]
    assert (s["alpha"], s["fraction"], s["deficit"], f["seed_ratio"]) == (alpha, fraction, D, ratio)
    assert r["global_scan"] and len(r["crossings"]) == forecast["crossings"]
    item = dict(alpha_ref=alpha, fraction=fraction, alpha_initial=alpha * f["initial_mass"],
                spin_initial=f["initial_spin"], seed_log=f["seed_log"], seed_ratio=ratio,
                crossings=[dict(tau=x["tau"], branch=x["branch"], population=x["population"])
                           for x in r["crossings"]])
    a, b = r["branch_scans"]
    np.testing.assert_array_equal([x["tau"] for x in a], [x["tau"] for x in b])
    tracks = dict(growth=[[x["tau"], *x["population"], x["frequency"], y["frequency"]]
                          for x, y in zip(a, b, strict=True)])
    if r["crossings"]:
        # Retain the conservative frequency at the horizon-inclusive crossing.
        # This also lets the one-oscillator prediction be reproduced on its own.
        from research_flavor_spin import build_model, saved_kerr_ranges
        from grav_atom.research_flavor_passage_reduction import bright_coefficients
        model = build_model(refined=s["refined"], deficit=D, postnewtonian=s["postnewtonian"],
                            open_energy_scale=s["open_energy_scale"], **saved_kerr_ranges(s))[0]
        first = r["crossings"][0]
        c = bright_coefficients(model, np.array(first["population"]), first["mass"], first["angular"])
        T = forecast["T"]
        item["oscillator"] = dict(eta_T=forecast["eta"] * T, kappa_T=forecast["kappa"] * T,
                                  delta_c_T=c["frequency"] * T, nu_dot_T2=forecast["slope"] * T**2,
                                  mu_A_T=T / (fraction * alpha**2), width_tau=T,
                                  predicted_fraction=forecast["prediction"])
    if name in SPECTRA:
        newton = read(folder / "newton.json")
        item["newtonian_frequency_check"] = newton
    if name not in EDGES:
        slow, p = (read(folder / (n + ".json")) for n in ("slow", "passage"))
        assert p["case"]["stop_reason"] == "requested_time"
        T = (slow.get("control_clock") or r["crossings"][0])["passage_time"]
        item.update(width_tau=T, direct_start_tau=p["absolute_start"])
        tracks["slow"] = [[x["tau"], x["inclusive_b"]] for x in slow["samples"]]
        rows = trace_rows(p)
        net = rows[:, 1:4].sum(axis=1)
        np.testing.assert_allclose(net - net[0] + p["case"]["initial_conversion"],
                                   p["case"]["history"]["conversion_to_B"], rtol=0, atol=1e-13)
        tracks["passage"] = rows.tolist()
    item["evolved"] = observables(item, tracks)
    return item, tracks


def verify(archive):
    summary = read(archive / "summary.json")
    assert summary["deficit"] == D and set(summary["cases"]) == set(CASES)
    tracks = unpack(archive / "traces.json.gz", summary["traces_sha256"])
    for name, item in summary["cases"].items():
        assert (name in EDGES) == ("passage" not in tracks[name])
        values = observables(item, tracks[name])
        if values is not None:
            for k, value in values.items():
                if value is None:
                    assert item["evolved"][k] is None
                else:
                    np.testing.assert_allclose(value, item["evolved"][k], rtol=0, atol=2e-13)
        first = item["crossings"][:1]
        print(f"{name:16} X*={sum(first[0]['population']):.5f}" if first else f"{name:16} no crossing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data" / "fixed_masses")
    parser.add_argument("--export", type=Path, help="Directory of regenerated cases")
    parser.add_argument("--reference-run", type=Path, help="Reuse the original Fig. 2 run for 'reference'")
    args = parser.parse_args()
    if args.export:
        args.archive.mkdir(parents=True, exist_ok=True)
        cases, traces = {}, {}
        for name in CASES:
            folder = args.reference_run if name == "reference" and args.reference_run else args.export / name
            cases[name], traces[name] = export_case(name, folder)
        blob = pack(traces)
        (args.archive / "traces.json.gz").write_bytes(blob)
        summary = dict(deficit=D, units="tau = f alpha_ref^2 mu_A t; frequencies in 1/tau, counts in N_ref",
                       growth_columns=["tau", "A211", "B211", "lower_detuning", "upper_detuning"],
                       slow_columns=["tau", "bound_B_plus_signed_horizon_B_plus_escaped_B"],
                       passage_columns=["elapsed_tau", "bound_B", "signed_horizon_B", "escaped_B",
                                        "bound_n3", "horizon_K_plus_escape_K", "bound_number",
                                        "radial_quadrupole_squared", "bound_311"],
                       mean_window_in_T=[15, 20], traces_sha256=hashlib.sha256(blob).hexdigest(),
                       cases=cases)
        (args.archive / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                                  encoding="ascii")
    verify(args.archive)
