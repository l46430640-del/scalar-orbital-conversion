"""Screen whether two near-degenerate 211 clouds can form before angular growth."""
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
from scipy.optimize import brentq
from scipy.interpolate import CubicSpline
from grav_atom.research_flavor_formation import pump_formation, angular_gain_screen, pump_radial_response
from grav_atom.research_flavor_compiled import CompiledSpinRates
from research_flavor_spin import build_model
from grav_atom.scalar_io import output_file


def calculate(*, refined=False, seed_log=-180., duration=220., samples=401,
              deficit=.00023367585760774224, energy_scale=1.09, postnewtonian='off',
              alpha=.08, fraction=.032, radial_mobility=False, seed_ratio=1.):
    model, center, escape, horizon, validation = build_model(refined=refined,
        deficit=deficit, open_energy_scale=energy_scale, mass_range=(.9998, 1.04),
        angular_range=(min(.305, 4*alpha/(1+4*alpha**2)-.005), max(.72, 4*alpha/(1+4*alpha**2)+fraction/alpha+.005)),
        postnewtonian=postnewtonian, alpha=alpha, fraction=fraction, radial_mobility=radial_mobility)
    formation, solved, _ = pump_formation(model, center, escape, horizon,
        seed_log=seed_log, duration=duration, tolerance=2e-11 if refined else 2e-10,
        max_step=.0625 if refined else .125, seed_ratio=seed_ratio)
    print(json.dumps({k: v for k, v in formation.items() if k != 'samples'}), flush=True)
    screens = []
    for conversion in (False, True):
        screen = angular_gain_screen(model, center, escape, horizon, formation, solved,
            samples=samples, conversion=conversion)
        screens.append(screen)
        print(json.dumps(dict(conversion=conversion,
            first_sample_above_threshold=screen['first_sample_above_threshold'])), flush=True)
    checkpoints = []
    fast_conversion = CompiledSpinRates(model, center, escape, horizon, conversion=True)
    for amount in (.25, .5, .75, .9, .95, .99, 1.):
        rows = formation['samples']
        crossing_index = next((i for i, r in enumerate(rows) if sum(r['population']) >= amount), None)
        if crossing_index is None:
            checkpoints.append(dict(target_fraction=amount, reached=False))
            continue
        t = brentq(lambda t: np.exp(solved.sol(t)[:2]).sum()-amount,
                   rows[max(0, crossing_index-1)]['scaled_time'], rows[crossing_index]['scaled_time'])
        y = solved.sol(t)
        crossing = dict(scaled_time=float(t), tau=float(t/formation['time_scale']),
            population=np.exp(y[:2]).tolist(), mass=float(y[2]), angular=float(y[3]),
            spin=float(y[3]/y[2]**2))
        gains = []
        for screen in screens:
            times = [r['scaled_time'] for r in screen['samples']]
            values = [r['number_gain'] for r in screen['samples']]
            gains.append(float(CubicSpline(times, values)(t)))
        transport = screens[0]['circular_transport']
        log_number = float(CubicSpline([r['scaled_time'] for r in screens[0]['samples']],
                                       transport['log_total_number'])(t))
        wave = np.zeros(model.size, dtype=complex)
        wave[[0, model.stride]] = np.exp(y[:2]/2)
        checkpoints.append(dict(target_fraction=amount, reached=True, **crossing,
            number_gains_conversion_off_on=gains, transported_log_angular_number=log_number,
            conditional_radial_response=pump_radial_response(model, fast_conversion, wave, y[2], y[3])))

    radial_scan = []
    reached_checkpoints = [row for row in checkpoints if row['reached']]
    scan_times = (np.linspace(reached_checkpoints[0]['scaled_time'],
                             reached_checkpoints[-1]['scaled_time'], 81)
                  if len(reached_checkpoints) > 1 else [])
    for t in scan_times:
        y = solved.sol(t)
        wave = np.zeros(model.size, dtype=complex)
        wave[[0, model.stride]] = np.exp(y[:2]/2)
        radial_scan.append(dict(scaled_time=float(t), population=np.exp(y[:2]).tolist(),
            mass=float(y[2]), angular=float(y[3]),
            response=pump_radial_response(model, fast_conversion, wave, y[2], y[3])))

    return dict(deficit=deficit, alpha=alpha, fraction=fraction, refined=refined, open_energy_scale=energy_scale,
        postnewtonian=postnewtonian, radial_pn=None if model.radial_pn is None else model.radial_pn.to_dict(),
        correction=model.kerr_surface.to_dict(), validation=validation,
        restricted_formation=formation, angular_screens=screens, checkpoints=checkpoints,
        conditional_radial_scan=radial_scan,
        limitations=['The two-pump path disables species conversion and projects out angular orbitals',
            'Angular gains integrate instantaneous eigenvalues, without following eigenvectors or quantum noise',
            'The conversion-on probe still uses the conversion-off pump trajectory',
            'Only the selected radial PN conservative correction is included; angular PN, corrected virtual and dissipative sources, and GW reaction are omitted'])
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--refined', action='store_true')
    parser.add_argument('--seed-log', type=float, default=-180.)
    parser.add_argument('--seed-ratio', type=float, default=1.)
    parser.add_argument('--alpha', type=float, default=.08)
    parser.add_argument('--fraction', type=float, default=.032)
    parser.add_argument('--radial-mobility', action='store_true')
    parser.add_argument('--duration', type=float, default=220.)
    parser.add_argument('--samples', type=int, default=401)
    parser.add_argument('--deficit', type=float, default=.00023367585760774224)
    parser.add_argument('--energy-scale', type=float, default=1.09)
    parser.add_argument('--postnewtonian', choices=('off', 'profile', 'leading', 'with_cloud_triple'), default='off')
    parser.add_argument('--output', default='flavor_formation_screen.json')
    args = parser.parse_args()
    result = calculate(refined=args.refined, seed_log=args.seed_log,
                       duration=args.duration, samples=args.samples, seed_ratio=args.seed_ratio,
                       alpha=args.alpha, fraction=args.fraction, radial_mobility=args.radial_mobility,
                       deficit=args.deficit, energy_scale=args.energy_scale, postnewtonian=args.postnewtonian)
    path = output_file(args.output)
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(path.name)
