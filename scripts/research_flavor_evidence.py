"""Export compact physical checks, or reconstruct their observables from archived traces."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.integrate import trapezoid
from research_flavor_cases import CASES
from research_flavor_radiation_screen import summarize as radiation
from research_flavor_formation_passage_summary import terminal_window, tail

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "physical_checks"


def read(path):
    return json.loads(path.read_bytes())


def pack(data):
    return gzip.compress(
        json.dumps(data, separators=(",", ":"), allow_nan=False).encode(), mtime=0
    )


def unpack(path, digest):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(f"{path.name}: trace digest mismatch")
    return json.loads(gzip.decompress(blob))


def trace_rows(p):
    h = p["case"]["history"]
    z = np.array(h["amplitudes_real"]) + 1j * np.array(h["amplitudes_imag"])
    pop = abs(z) ** 2
    r = np.array(h["reservoirs"])
    shell = pop[:, [1, 2, 4, 5, 7, 8, 10, 11]].sum(axis=1)
    q = (z[:, [0, 6]].conj() * z[:, [1, 7]]).sum(axis=1)
    return np.column_stack(
        [
            h["time"],
            pop[:, 6:].sum(axis=1),
            r[:, 1],
            r[:, 4],
            shell,
            r[:, 2] + r[:, 5],
            pop.sum(axis=1),
            abs(q) ** 2,
            pop[:, [1, 7]].sum(axis=1),
        ]
    )


def metrics(rows, initial, width):
    t, b, h, e, s, k, n, q, rad = rows.T
    if np.any(np.diff(t) <= 0) or t[-1] - t[0] < 5 * width:
        raise ValueError("Incomplete trajectory")
    net = b + h + e
    net = net - net[0] + initial
    alternative = 2 * (s + k + (h + e) / 2)
    np.testing.assert_allclose(
        net - initial, alternative - alternative[0], atol=6e-9, rtol=0
    )

    def mean(val):
        x, y = terminal_window(t, val, 5 * width)
        return float(trapezoid(y, x) / (x[-1] - x[0]))

    return dict(
        net=mean(net),
        max_abs_net=float(max(abs(net))),
        bound_fraction=mean(b / n),
        quadrupole_squared=mean(q),
        maximum_radial=float(max(rad)),
    )


def export_case(raw, dest, name, passage_name="passage"):
    case = raw / name

    def load(file):
        return read(case / (file + ".json"))

    s, r, slow, pred, p = (
        load(file) for file in ("formation", "roots", "slow", "forecast", passage_name)
    )
    if p["case"]["stop_reason"] != "requested_time":
        raise ValueError(f"{name}: declared interval not completed")
    crossing = slow.get("control_clock") or r["crossings"][0]
    initial = p["case"]["initial_conversion"]
    width = crossing["passage_time"]
    measured = tail(p, width)
    rows = trace_rows(p)
    m = metrics(rows, initial, width)
    np.testing.assert_allclose(m["net"], measured, atol=2e-13, rtol=0)
    encoding = pack(rows.tolist())
    fn = name + ("_off" if passage_name == "off" else "") + ".json.gz"
    (dest / fn).write_bytes(encoding)
    shots = slow["samples"]
    states = np.array([x["state_real"] for x in shots]) + 1j * np.array(
        [x["state_imag"] for x in shots]
    )
    reservoirs = states[:, 14:].real
    shell_net = (
        2 * np.sum(abs(states[:, [1, 7]]) ** 2, axis=1)
        + 2 * (reservoirs[:, 2] + reservoirs[:, 5])
        + reservoirs[:, 1]
        + reservoirs[:, 4]
    )
    b_net = np.array([x["inclusive_b"] for x in shots])
    slow_count_difference = (b_net - b_net[0]) - (shell_net - shell_net[0])
    branch0, branch1 = r["branch_scans"]
    np.testing.assert_array_equal(
        [x["tau"] for x in branch0], [x["tau"] for x in branch1]
    )
    form_trace = name + "_formation.json.gz"
    form_packed = pack(
        dict(
            restricted=[
                [a["tau"], *a["population"], a["frequency"], b["frequency"]]
                for a, b in zip(branch0, branch1, strict=True)
            ],
            slow=np.column_stack(
                ([x["tau"] for x in shots], b_net, shell_net)
            ).tolist(),
        )
    )
    if passage_name == "off":
        on = load("passage")
        for key in (
            "amplitudes_real",
            "amplitudes_imag",
            "reservoirs",
            "mass",
            "angular",
        ):
            np.testing.assert_allclose(
                p["case"]["history"][key][0],
                on["case"]["history"][key][0],
                atol=1e-14,
                rtol=0,
            )
        np.testing.assert_equal(p["absolute_start"], on["absolute_start"])
        np.testing.assert_equal(initial, on["case"]["initial_conversion"])
    else:
        (dest / form_trace).write_bytes(form_packed)
    before = radiation(
        [x["tau"] for x in shots],
        abs(states[:, :12]) ** 2,
        states[:, 12].real,
        s["deficit"],
        s["alpha"],
    )
    traj = p["case"]["history"]
    after = radiation(
        traj["time"], traj["population"], traj["mass"], s["deficit"], s["alpha"]
    )
    gw = {
        label: before[label]["envelope_simpson"] + after[label]["envelope_simpson"]
        for label in ("annihilation_211", "transition_311_to_211")
    }
    N = [sum(x["population"]) for x in r["branch_scans"][0]]
    freq = [x["frequency"] for x in r["branch_scans"][0]]
    band = {
        str(n): float(
            s["deficit"] + np.interp(n, N, freq) * s["fraction"] * s["alpha"] ** 2 / 2
        )
        for n in (0.25, 0.5, 0.75, 0.9, 0.95, 0.985)
    }
    angular = s["angular_screens"][0]
    growth_at_end = np.interp(
        p["absolute_start"] + p["duration"],
        [x["tau"] for x in angular["samples"]],
        angular["circular_transport"]["log_total_number"],
    )
    out = dict(
        trace=fn,
        sha256=hashlib.sha256(encoding).hexdigest(),
        formation_trace=form_trace,
        formation_sha256=hashlib.sha256(form_packed).hexdigest(),
        fraction=s["fraction"],
        postnewtonian=s["postnewtonian"],
        seed_log=s["restricted_formation"]["seed_log"],
        initial_spin=s["restricted_formation"]["initial_spin"],
        conversion=p["case"]["conversion"],
        control_clock=slow.get("control_clock") is not None,
        clock_width=width,
        absolute_start=p["absolute_start"],
        elapsed_in_clock_units=p["duration"] / width,
        initial_net=initial,
        forecast=pred,
        measured=m,
        crossings=[
            dict(tau=x["tau"], N=sum(x["population"]), branch=x["branch"])
            for x in r["crossings"]
        ],
        slow_max_sampled_abs_net=max(
            abs(x["inclusive_b"] - shots[0]["inclusive_b"]) for x in shots
        ),
        number_balance_error_slow=slow["balance_errors"]["number"],
        max_slow_count_discrepancy=float(max(abs(slow_count_difference))),
        slow_final_shell_count=float(shell_net[-1] - shell_net[0]),
        number_balance_error_full=p["case"]["maximum_number_balance_error"],
        max_angular_seeded=p["maximum_angular_number"],
        log_angular_pump_probe_at_end=float(growth_at_end),
        max_isolated_mobility_error=max(
            x["maximum_relative_mobility_error"] for x in s["validation"]
        ),
        mass_deficit_at_fixed_population=band,
        passive_gw_envelopes=gw,
    )
    if passage_name == "passage":
        extras = ["spectators"]
        if name in ("alpha09", "calibrated"):
            extras += ["virtual", "newton"]
        if name == "alpha09":
            extras += ["spectators_refined"]
        for extra in extras:
            out[extra] = load(extra)
    return out


def verify(directory):
    saved = read(directory / "summary.json")
    if set(saved["cases"]) != set(CASES) | {"calibrated_off"}:
        raise ValueError("Incomplete physical-check archive")
    for name, item in saved["cases"].items():
        rows = np.array(unpack(directory / item["trace"], item["sha256"]))
        form = unpack(directory / item["formation_trace"], item["formation_sha256"])
        restricted, slow = np.array(form["restricted"]), np.array(form["slow"])
        bracket_counts = (np.diff(np.sign(restricted[:, 3:]), axis=0) != 0).sum(axis=0)
        if sum(bracket_counts) != len(item["crossings"]):
            raise ValueError(f"{name}: inconsistent restricted frequency crossings")
        if not item["crossings"]:
            np.testing.assert_allclose(
                abs(restricted[:, 3:]).min(axis=0),
                item["forecast"]["minimum_frequency_abs"],
            )
        delta = slow[:, 1:] - slow[0, 1:]
        np.testing.assert_allclose(
            max(abs(delta[:, 0])), item["slow_max_sampled_abs_net"], atol=2e-14, rtol=0
        )
        np.testing.assert_allclose(
            max(abs(delta[:, 0] - delta[:, 1])),
            item["max_slow_count_discrepancy"],
            atol=2e-14,
            rtol=0,
        )
        values = metrics(rows, item["initial_net"], item["clock_width"])
        for key, v in values.items():
            np.testing.assert_allclose(v, item["measured"][key], atol=2e-13, rtol=0)
        print(f"{name:16s} {values['net']:.10g}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--export", type=Path, help="Root containing completed physical-check runs"
    )
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    a = p.parse_args()
    if a.export:
        a.archive.mkdir(parents=True, exist_ok=True)
        cases = {k: export_case(a.export, a.archive, k) for k in CASES}
        cases["calibrated_off"] = export_case(a.export, a.archive, "calibrated", "off")
        summary = dict(
            restricted_columns=[
                "tau",
                "pump_A",
                "pump_B",
                "radial_frequency_0",
                "radial_frequency_1",
            ],
            slow_columns=["tau", "inclusive_B", "inclusive_twice_shell"],
            trace_columns=[
                "elapsed_tau",
                "bound_B",
                "horizon_B",
                "escaped_B",
                "bound_shell",
                "horizon_K_plus_escape_K",
                "bound_number",
                "abs_Q_squared",
                "radial_number",
            ],
            cases=cases,
        )
        (a.archive / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    verify(a.archive)
