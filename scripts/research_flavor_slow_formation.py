"""Integrate the nonlinear pre-resonance branch from microscopic pump seeds."""
import argparse
import json
import os
import time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from research_flavor_spin import build_model, saved_kerr_ranges
from grav_atom.research_flavor_compiled import CompiledSpinRates
from grav_atom.research_flavor_slow_formation import RadialFormationManifold
from grav_atom.scalar_io import read_result, output_file


def calculate(source_file, resonance_file, *, lag=True, refined=False, start_width=40., samples=161,
              control_width=None, control_lead=8.):
    started = time.monotonic()
    source = read_result(source_file)
    roots = read_result(resonance_file)
    if roots['source_file'] != source_file or roots.get('postnewtonian', 'off') != source.get('postnewtonian', 'off'):
        raise ValueError('Require the matching formation and resonance model')
    formation = source['restricted_formation']
    if control_width is None:
        crossing = roots['crossings'][0]
    else:
        if roots['crossings'] or not np.isfinite(control_width) or control_width <= 0:
            raise ValueError('The nonresonant control needs a positive clock and no earlier crossing')
        end = next(r['tau'] for r in source['checkpoints'] if r['target_fraction'] == .99)
        crossing = dict(tau=end-20*control_width, passage_time=control_width)
    scale = formation['time_scale']
    anchor, distance = crossing['tau'], start_width
    if control_width is not None:
        if not np.isfinite(control_lead) or control_lead < 5:
            raise ValueError('The explicit control must cover its five-width measurement window')
        if control_lead > 20:
            distance = control_lead-20
        else:
            anchor, distance = end, control_lead
    stop = anchor-distance*crossing['passage_time']
    model, center, escape, horizon, validation = build_model(refined=refined,
        deficit=source['deficit'], open_energy_scale=source['open_energy_scale'],
        postnewtonian=source.get('postnewtonian', 'off'), **saved_kerr_ranges(source))
    fast = CompiledSpinRates(model, center, escape, horizon)
    manifold = RadialFormationManifold(model, fast)
    initial = np.r_[formation['seed_log'], formation['seed_log']+np.log(formation.get('seed_ratio', 1.)), formation['initial_mass'],
                    formation['initial_angular'], np.zeros(12)]
    derivative_step = 250. if refined else 500.
    last_report = time.monotonic()
    def equation(t, y):
        nonlocal last_report
        row = manifold.response(y[:4], lag=lag, time_step=derivative_step)
        now = time.monotonic()
        if now-last_report > 30.:
            print(json.dumps(dict(scaled_time=t, seconds=now-started)), flush=True)
            last_report = now
        return np.r_[row['slow_rate'], row['reservoir_rate']]/scale
    solution = solve_ivp(equation, (0., stop*scale), initial, method='BDF', dense_output=True,
        rtol=2e-11 if refined else 2e-9,
        atol=np.r_[np.full(2, 2e-12), np.full(2, 2e-14), np.full(12, 2e-16)]*(.1 if refined else 1.),
        max_step=.125 if refined else .25, first_step=.01)
    if not solution.success:
        raise ArithmeticError(solution.message)
    times = np.unique(np.r_[np.linspace(0., stop*scale, samples),
                            scale*(anchor-np.geomspace(distance, 2000., 61)*crossing['passage_time'])])
    times = times[(times >= 0) & (times <= stop*scale)]
    rows, diagnostics = [], []
    diagnostic_indices = np.unique(np.r_[np.linspace(0, len(times)-1, 13, dtype=int), len(times)-1])
    for index, t in enumerate(times):
        y = solution.sol(t)
        row = manifold.response(y[:4], lag=lag, time_step=derivative_step)
        state = row['state'].copy()
        state[model.size+2:] = y[4:]
        z, m, j = state[:model.size], *state[model.size:model.size+2].real
        pop = abs(z)**2
        terms = model.energy_terms(z, m, angular=j)
        r = y[4:]
        rows.append(dict(tau=float(t/scale), scaled_time=float(t), slow=y[:4].tolist(),
            state_real=state.real.tolist(), state_imag=state.imag.tolist(),
            radial_number=float(sum(pop[manifold.radial])),
            energy=float(terms['energy']+r[7]),
            number=float(sum(pop)+sum(r[[0, 1, 3, 4]])),
            invariant=float(model.invariant@pop+r[2]+r[5]),
            angular=float(j+model.parent.fraction/model.parent.alpha*(model.magnetic@pop+r[6])),
            inclusive_b=float(sum(pop[model.stride:])+r[1]+r[4])))
        if index in diagnostic_indices:
            diagnostics.append(dict(tau=float(t/scale), **manifold.defect(y[:4], lag=lag,
                                                                         time_step=derivative_step)))
    background = CubicSpline([r['scaled_time'] for r in formation['samples']],
        [[*np.log(r['population']), r['mass'], r['angular']] for r in formation['samples']])
    end = rows[-1]
    final_slow = np.array(end['slow'])
    background_final = background(times[-1])
    return dict(source_file=source_file, resonance_file=resonance_file, refined=refined,
        lag=lag, time_derivative_step=derivative_step, start_width=distance,
        deficit=source['deficit'], open_energy_scale=source['open_energy_scale'],
        postnewtonian=source.get('postnewtonian', 'off'),
        control_clock=None if control_width is None else crossing, absolute_stop=stop, initial=initial.tolist(),
        final_charge_population=np.exp(final_slow[:2]).tolist(),
        background_charge_population=np.exp(background_final[:2]).tolist(),
        final_charge_population_difference=(np.exp(final_slow[:2])-np.exp(background_final[:2])).tolist(),
        final_mass_angular_difference=(final_slow[2:]-background_final[2:]).tolist(),
        final_radial_number=end['radial_number'], final_inclusive_b=end['inclusive_b'],
        final_horizon_b=end['state_real'][model.size+3], final_escaped_b=end['state_real'][model.size+6],
        balance_errors={key: max(abs(r[key]-rows[0][key]) for r in rows)
                        for key in ('energy', 'number', 'invariant', 'angular')},
        samples=rows, diagnostics=diagnostics, evaluations=solution.nfev,
        validation=validation,
        limitations=['Adiabatic reduction, not direct propagation of the radial fast phases from microscopic seeds',
            'Angular modes are zero; their negligible seed transport is a separate check',
            'Local invariance defects and step checks do not alone establish a global nonlinear error bound',
            'Same selected radial PN energy and leading open sources as the local passage'])
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source')
    parser.add_argument('resonance')
    parser.add_argument('--static', action='store_true')
    parser.add_argument('--refined', action='store_true')
    parser.add_argument('--start-width', type=float, default=40.)
    parser.add_argument('--control-width', type=float, help='Diagnostic clock for a crossing-free history ending at 0.99 N_ref')
    parser.add_argument('--control-lead', type=float, default=8., help='Length of the explicit control in diagnostic clock units')
    parser.add_argument('--output', default='flavor_slow_formation.json')
    args = parser.parse_args()
    if not np.isfinite(args.start_width) or args.start_width <= 0:
        parser.error('Require a finite positive distance before resonance')
    result = calculate(args.source, args.resonance, lag=not args.static, refined=args.refined,
                       start_width=args.start_width, control_width=args.control_width, control_lead=args.control_lead)
    (output_file(args.output)).write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k not in ('samples', 'validation')}, indent=2))
