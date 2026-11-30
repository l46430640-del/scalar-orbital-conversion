"""Passive leading GW diagnostics on an already formed radial history."""
import argparse
import json
import math
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
from scipy.integrate import simpson, trapezoid
from grav_atom.research_competing_levels import hydrogen_polynomial, product
from grav_atom.scalar_io import read_result, output_file


def radial_quadrupole():
    terms = product(hydrogen_polynomial((2, 1, 1)), hydrogen_polynomial((3, 1, 1)))
    return float(sum(value*math.factorial(power+4)/(1/2+1/3)**(power+5)
                     for power, value in terms.items()))


def rates(population, mass, deficit, alpha=.08):
    """Numbers use N_ref; tau=f*alpha^3*t/M_ref, with G=c=hbar=1."""
    population, mass = np.asarray(population), np.asarray(mass)
    r = np.array([1., 1-deficit])
    ground, radial = population[..., [0, 6]], population[..., [1, 7]]
    annihilation_coefficient = (484+9*np.pi**2)/23040
    loss = annihilation_coefficient*alpha**11*mass[..., None]**12*r**15*ground**2
    # <Y11|n_i n_j-delta_ij/3|Y11> = diag(1,1,-2)/15.
    transition_coefficient = 4/375*radial_quadrupole()**2*(5/72)**5
    transfer = transition_coefficient*alpha**5*mass[..., None]**6*r**9*ground*radial
    return loss, transfer


def summarize(times, population, mass, deficit, alpha=.08):
    times = np.asarray(times)
    if np.any(np.diff(times) <= 0):
        raise ValueError('Require increasing physical tau samples')
    loss, transfer = rates(population, mass, deficit, alpha)
    result = {}
    for name, flux in (('annihilation_211', loss), ('transition_311_to_211', transfer)):
        incoherent = flux.sum(axis=-1)
        envelope = np.sqrt(flux).sum(axis=-1)**2
        result[name] = dict(incoherent_simpson=float(simpson(incoherent, x=times)),
            envelope_simpson=float(simpson(envelope, x=times)),
            envelope_trapezoid=float(trapezoid(envelope, times)),
            maximum_envelope_rate=float(max(envelope)))
    return dict(duration=float(times[-1]-times[0]), samples=len(times), **result)


def calculate(passage_file):
    def load(name):
        return read_result(name)
    last = load(passage_file)
    chain = [(passage_file, last)]
    while chain[-1][1].get('continue_from'):
        name = chain[-1][1]['continue_from']
        chain.append((name, load(name)))
    chain.reverse()
    if any(entry.get('continue_index') is not None for _, entry in chain):
        raise ValueError('Integrate non-overlapping full continuations, not indexed replays')
    formed = load(last['formed_file'])
    alpha = load(formed['source_file'])['alpha']
    states = np.array([r['state_real'] for r in formed['samples']])+1j*np.array(
        [r['state_imag'] for r in formed['samples']])
    times = np.array([r['tau'] for r in formed['samples']])
    rows = [dict(source_file=last['formed_file'], phase='formation',
        **summarize(times, abs(states[:, :12])**2, states[:, 12].real, last['deficit'], alpha))]
    for name, entry in chain:
        history = entry['case']['history']
        rows.append(dict(source_file=name, phase='full_passage', **summarize(history['time'],
            history['population'], history['mass'], last['deficit'], alpha)))
    return dict(source_file=passage_file, deficit=last['deficit'], radial_quadrupole=radial_quadrupole(),
        segments=rows, totals={name: sum(r[name]['envelope_simpson'] for r in rows)
            for name in ('annihilation_211', 'transition_311_to_211')},
        limitations=['Passive leading hydrogenic radiation on a saved history, without backreaction',
            'The envelope bounds interference only for the retained radiation sources',
            'Different transition frequencies are replaced by their leading common-mass value in the interference envelope',
            'Excited-orbital annihilations, mixed-orbital annihilations, curvature and cloud corrections are not included',
            'Transition counts are radial-to-ground transfers, not species conversion or total particle loss'])
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('passages', nargs='+')
    parser.add_argument('--output', default='flavor_formed_radiation_screen.json')
    args = parser.parse_args()
    result = dict(cases=[calculate(name) for name in args.passages])
    (output_file(args.output)).write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
