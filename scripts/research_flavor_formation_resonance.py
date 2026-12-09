"""Locate the radial forced resonance on a previously calculated pump history."""
from pathlib import Path
import argparse
import json
import os
import sys
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from grav_atom.research_flavor_formation import pump_radial_response
from grav_atom.research_flavor_compiled import CompiledSpinRates
from research_flavor_spin import build_model, saved_kerr_ranges
from grav_atom.scalar_io import read_result, output_file


def calculate(path, *, global_scan=False):
    data = read_result(path.name)
    model, center, escape, horizon, validation = build_model(refined=data['refined'],
        deficit=data['deficit'], open_energy_scale=data.get('open_energy_scale', 1.09),
        postnewtonian=data.get('postnewtonian', 'off'), **saved_kerr_ranges(data))
    fast = CompiledSpinRates(model, center, escape, horizon, conversion=True)
    formation = data['restricted_formation']
    scale = formation['time_scale']
    rows = formation['samples']
    values = [[*np.log(row['population']), row['mass'], row['angular']] for row in rows]
    spline = CubicSpline([r['scaled_time'] for r in rows], values)

    def response(t, branch=None):
        y = spline(t)
        wave = np.zeros(model.size, dtype=complex)
        wave[[0, model.stride]] = np.exp(y[:2]/2)
        result = pump_radial_response(model, fast, wave, y[2], y[3])
        if result['anomalous_generator_norm'] > 1e-12:
            raise ArithmeticError('The radial probe requires a full Bogoliubov treatment')
        matrix = np.array(result['generator_real'])+1j*np.array(result['generator_imag'])
        source = np.array(result['source_real'])+1j*np.array(result['source_imag'])
        eigenvalues, vectors = np.linalg.eig(matrix)
        index = int(np.argmin(abs(eigenvalues.imag)) if branch is None else np.argsort(-eigenvalues.imag)[branch])
        projected = np.linalg.solve(vectors, source)
        hermitian = (matrix+matrix.conj().T)/2
        return dict(scaled_time=float(t), tau=float(t/scale), branch=branch,
            population=np.exp(y[:2]).tolist(), mass=float(y[2]), angular=float(y[3]),
            frequency=float(-eigenvalues[index].imag), amplitude_growth=float(eigenvalues[index].real),
            source_abs=float(abs(projected[index])), eigenvector_condition=float(np.linalg.cond(vectors)),
            maximum_homogeneous_number_growth=float(2*(max(np.linalg.eigvalsh(hermitian))
                                                       +result['anomalous_generator_norm'])),
            eigenvector_real=vectors[:, index].real.tolist(), eigenvector_imag=vectors[:, index].imag.tolist(),
            separation=float(abs(eigenvalues[index]-eigenvalues[1-index])), conditional=result)

    # Scan the resolved interior minimum found between the 75% and 90% checkpoints.
    lower = next(r['scaled_time'] for r in data['checkpoints'] if r['target_fraction'] == .75)
    upper = next(r['scaled_time'] for r in data['checkpoints'] if r['target_fraction'] == (.99 if global_scan else .9))
    if global_scan:
        initial = formation['samples'][0]['scaled_time']
        initial_number = sum(formation['samples'][0]['population'])
        def at_amount(amount):
            return brentq(lambda t: np.exp(spline(t)[:2]).sum()-amount, initial, upper, xtol=1e-12)
        times = np.unique(np.r_[initial, [at_amount(n) for n in np.exp(np.linspace(-175., -5., 45))
                                          if n > initial_number],
                               [at_amount(n) for n in np.linspace(.01, .985, 131)], upper])
        scans = [[response(t, branch) for t in times] for branch in (0, 1)]
    else:
        scans = [[response(t) for t in np.linspace(lower, upper, 41)]]
    crossings = []
    for left, right in [pair for scan in scans for pair in zip(scan[:-1], scan[1:])]:
        if left['frequency']*right['frequency'] >= 0:
            continue
        branch = left['branch']
        t = brentq(lambda t: response(t, branch)['frequency'], left['scaled_time'], right['scaled_time'], xtol=1e-12)
        row = response(t, branch)
        if abs(row['frequency']) > 1e-9:
            continue
        slopes = [(response(t+h, branch)['frequency']-response(t-h, branch)['frequency'])/(2*h)*scale
                  for h in (.002, .001)]
        slope = slopes[-1]
        duration = 1/np.sqrt(abs(slope))
        number = 2*np.pi*row['source_abs']**2/abs(slope)
        row.update(frequency_slopes=slopes, passage_time=duration,
            constant_source_linear_passage_number=float(number),
            growth_times_passage=float(row['amplitude_growth']*duration))
        # Report finite offsets, never interpret the divergent frozen root as a population.
        row['nearby'] = [response(t+offset*duration*scale, branch) for offset in (-10., -3., -1., 1., 3., 10.)]
        crossings.append(row)
    crossings.sort(key=lambda row: row['tau'])
    return dict(source_file=path.name, refined=data['refined'], deficit=data['deficit'],
        postnewtonian=data.get('postnewtonian', 'off'),
        alpha=data['alpha'], fraction=data['fraction'],
        global_scan=global_scan, open_energy_scale=data.get('open_energy_scale', 1.09),
        validation=validation, crossings=crossings, scan=scans[0], branch_scans=scans,
        interpretation='Forced radial crossing on the conversion-off restricted pump history. '
            'The 2*pi*|source|^2/|frequency_slope| estimate neglects nonlinear detuning, '
            'pump depletion and the feedback of conversion on the hole; it is not a conversion yield.')
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source')
    parser.add_argument('--output', default='flavor_formation_resonance.json')
    parser.add_argument('--global-scan', action='store_true')
    args = parser.parse_args()
    result = calculate(Path(args.source), global_scan=args.global_scan)
    path = output_file(args.output)
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(dict(path=path.name, crossings=[
        {k: v for k, v in row.items() if k not in ('nearby', 'conditional')} for row in result['crossings']])))
