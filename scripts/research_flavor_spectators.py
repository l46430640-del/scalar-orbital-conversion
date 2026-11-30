"""Test higher-orbital growth and forcing on a specified two-pump history."""

import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import trapezoid
from scipy.special import gamma, hyperu, sph_harm_y

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from boson_ep.models import State
from boson_ep.spectrum import gamma_detweiler_M, omega_real_M
from grav_atom.research_cloud_scattering import (
    Field,
    contraction,
    continuum_projection,
    coulomb_waves,
)
from grav_atom.research_two_species import CircularFields
from grav_atom.research_collective_mode import angular
from grav_atom.scalar_io import output_file, read_result


def trajectory(formation, roots):
    path = formation["restricted_formation"]["samples"]
    end = (
        roots["crossings"][0]["tau"] + 20 * roots["crossings"][0]["passage_time"]
        if roots["crossings"]
        else roots["branch_scans"][0][-1]["tau"]
    )
    t = np.array([r["tau"] for r in path])
    keep = np.r_[t[t < end], end]

    def at(values):
        return np.interp(keep, t, values)

    return (
        keep,
        np.array([at([r["population"][j] for r in path]) for j in range(2)]),
        at([r["mass"] for r in path]),
        at([r["angular"] for r in path]),
    )


def harmonic_product(output, i, j, k):
    x, w = np.polynomial.legendre.leggauss(14)

    def Y(state):
        return sph_harm_y(state[1], state[2], np.arccos(x), 0.0)

    return float(
        (2 * np.pi * np.dot(w, Y(output).conj() * Y(i) * Y(j) * Y(k).conj())).real
    )


def calculate(source, roots, *, order=40, max_n=8, energy_nodes=9):
    t, pop, mass, ang = trajectory(source, roots)
    alpha, f, ratio = source["alpha"], source["fraction"], 1 - source["deficit"]
    chi = ang / mass**2
    rp = 1 + np.sqrt(1 - chi**2)
    charges = [1.0, ratio]
    pump = (2, 1, 1)

    def one(label):
        labels = [pump, pump, label, label]
        fields = CircularFields(labels, [0, 1, 0, 1], ratio, order)
        g = fields.grid
        states = [
            Field(m, {ell: v}, {ell: dv})
            for (_, ell, m), v, dv in zip(labels, fields.radials, fields.derivatives)
        ]

        def binding(idx):
            q = charges[idx % 2]
            s = State(*labels[idx])
            isolated = np.array(
                [
                    omega_real_M(alpha * m * q, spin, s) - alpha * m * q
                    for m, spin in zip(mass, chi)
                ]
            )
            return (
                isolated / (alpha * mass) ** 3
                + f * (fields.interactions[idx, :2] @ pop) / mass
            )

        B = [binding(i) for i in range(4)]

        def sr(a):
            s = State(*label)
            return np.array(
                [
                    2
                    * gamma_detweiler_M(alpha * m * charges[a], spin, s)
                    / (m * f * alpha**3)
                    for m, spin in zip(mass, chi)
                ]
            )

        gain_sr = np.maximum(0.0, np.maximum(sr(0), sr(1)))
        result = dict(
            state=list(label), isolated_number_gain=float(trapezoid(gain_sr, t))
        )
        if label[2] == 1:
            # Common radial frame: omega_na - omega_pa - 2(omega_pA - omega_pB).
            det = np.array(
                [
                    mass**2 / f * (B[a + 2] - B[a] - 2 * (B[0] - B[1]))
                    - 2 * source["deficit"] / (f * alpha**2)
                    for a in (0, 1)
                ]
            )
            # Off-diagonal ordinary exchange of an excitation between the two species.
            ell = label[1]
            overlap = fields.radials[0] * fields.radials[2]

            v = sum(
                4
                * np.pi
                / (2 * L + 1)
                * angular(ell, 1, 1, 1, L, 0) ** 2
                * np.dot(
                    fields.weights * overlap,
                    g.potential(fields.radials[1] * fields.radials[3], L),
                )
                for L in range(ell + 2)
            )
            gap = np.min(det, axis=0) - abs(ratio * v) * mass * np.sqrt(pop[0] * pop[1])
            if np.min(gap) <= 0:
                raise ArithmeticError(
                    f"{label}: spectator crosses the drive; retain it explicitly"
                )
            contact = harmonic_product(label, pump, pump, pump) * np.dot(
                fields.weights,
                fields.radials[3] * fields.radials[1] * fields.radials[0] ** 2,
            )
            force = (
                1.5
                * np.pi
                * alpha**2
                * mass**3
                * abs(contact)
                * pop[0]
                * np.sqrt(pop[1])
            )
            result.update(
                minimum_gap_tau=float(min(gap)),
                maximum_forced_number=float(max((force / gap) ** 2)),
            )
            return result

        ell_out = 0 if label[2] == 2 else 2
        output = (ell_out + 1, ell_out, 2 - label[2])
        amplitudes = np.zeros((len(t), 2, 2))
        det_pole = []
        for a in (0, 1):
            for c in (0, 1):
                # c labels the escaping/absorbed field; a labels the stimulated bound mode.
                q = charges[c]
                E_ord = B[c] + B[a] - B[2 + a]
                grav = contraction(
                    g,
                    states[a],
                    states[c],
                    states[2 + a],
                    (ell_out,),
                    mass_product=charges[a] * q,
                )[ell_out].real

                def response(energy, profile):
                    # Sample the moving carrier, including a +/-0.002 E_B energy stress.
                    grid = np.linspace(
                        min(energy) - 0.002, max(energy) + 0.002, energy_nodes
                    )
                    if ell_out == 0:
                        det_pole.append(
                            min(
                                abs(e + q**3 / (2 * n * n))
                                for e in grid
                                for n in (1, 2, 3)
                            )
                        )
                    coeff = []
                    for e in grid:
                        if ell_out == 0:
                            if e >= 0:
                                raise ArithmeticError("Monopole is unbound")
                            k = math.sqrt(-2 * q * e)
                            nu = q * q / k
                            x = 2 * k * g.r
                            v = (
                                -2
                                * q
                                * gamma(1 - nu)
                                * np.dot(
                                    g.w
                                    * g.r
                                    * np.exp(-x / 2)
                                    * x
                                    * hyperu(1 - nu, 2.0, x),
                                    profile,
                                )
                            )
                        else:
                            waves = coulomb_waves(g, (ell_out,), q * e, q * q)
                            v = (
                                math.sqrt(2 * np.pi * q)
                                * continuum_projection(g, {ell_out: profile}, waves)[
                                    ell_out
                                ]
                            )
                        coeff.append(abs(v))
                    return max(coeff)

                amplitudes[:, c, a] += response(E_ord, grav) * np.sqrt(pop[a] * pop[c])
                # A pair of species s makes a same-species final pair a=c.
                if a == c:
                    for s in (0, 1):
                        E_fast = (
                            2 * (charges[s] - q) / (alpha * mass) ** 2
                            + 2 * B[s]
                            - B[2 + a]
                        )
                        local = (
                            -1.5
                            * np.pi
                            * harmonic_product(output, pump, pump, label)
                            * fields.radials[s] ** 2
                            * fields.radials[2 + a]
                        )
                        amplitudes[:, c, a] += (
                            (alpha * mass) ** 2 * response(E_fast, local) * pop[s]
                        )
        norm2 = np.linalg.svd(amplitudes, compute_uv=False)[:, 0] ** 2
        gain = (2 * f * rp * (alpha * mass) ** 3 if ell_out == 0 else f) * norm2
        if ell_out == 0:
            result.update(
                minimum_sampled_pole_gap_EB=float(min(det_pole)),
                stimulated_number_gain=float(trapezoid(gain, t)),
                log_number_envelope=float(
                    source["restricted_formation"]["seed_log"]
                    + math.log(2)
                    + trapezoid(gain + gain_sr, t)
                ),
            )
        else:
            decay = 8 * rp * alpha**3 * mass**5 * ratio**6 / f
            result.update(maximum_gain_over_absorption=float(max(gain / decay)))
        return result

    rows = [one((1, 0, 0))]
    for n in range(4, max_n + 1):
        for ell, m in [(1, 1), (3, 1), (2, 2)]:
            rows.append(one((n, ell, m)))
    if not all(
        np.isfinite(v) for r in rows for v in r.values() if not isinstance(v, list)
    ):
        raise ArithmeticError("Nonfinite spectator estimate")
    return dict(
        order=order,
        max_n=max_n,
        energy_nodes=energy_nodes,
        end_tau=float(t[-1]),
        cases=rows,
        assumptions="Linear tests on the two-211 track; hydrogenic profiles, secular diagonal shifts "
        "and same-n two-species mixing for the driven radial probe. The monopole uses the bare "
        "Coulomb Green function. Magnitudes add before taking the largest singular value. "
        "Distinct principal carriers are resolved; the energy scan is a sensitivity test, not a GR bound.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("roots")
    p.add_argument("--order", type=int, default=40)
    p.add_argument("--max-n", type=int, default=8)
    p.add_argument("--energy-nodes", type=int, default=9)
    p.add_argument("--output", default="spectators.json")
    a = p.parse_args()
    result = calculate(
        read_result(a.source),
        read_result(a.roots),
        order=a.order,
        max_n=a.max_n,
        energy_nodes=a.energy_nodes,
    )
    output_file(a.output).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(result)
