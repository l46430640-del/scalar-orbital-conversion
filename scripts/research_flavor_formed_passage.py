"""Continue an adiabatically formed cloud through its first radial passage."""
import argparse
import json
import time
from research_flavor_spin import build_model, saved_kerr_ranges
import numpy as np
from scipy.integrate import trapezoid
from grav_atom.research_flavor_compiled import CompiledSpinRates
from grav_atom.research_flavor_formation import pump_phase_frame
from grav_atom.research_flavor_spin import evolve_spin
from research_flavor_formation_passage import snapshot_diagnostics
from research_flavor_formation_passage_summary import terminal_window, shell_balance
from grav_atom.scalar_io import read_result, output_file


def seeded_angular_state(state, model, number, phase):
    """Add a resolved, dilute perturbation to both circular orbitals."""
    if not np.isfinite([number, phase]).all() or not 0 < number < 1e-16:
        raise ValueError('Require a finite phase and an angular seed between zero and 1e-16')
    slots = np.r_[model.upper, model.lower]
    state = np.asarray(state, dtype=complex).copy()
    if np.any(state[slots] != 0):
        raise ValueError('Do not replace an existing angular perturbation')
    state[model.upper] = np.sqrt(number/2)*np.array([1., np.exp(1j*phase)])
    scale = np.ones(model.size)
    scale[slots] = np.sqrt(number/2)
    return state, scale


def saved_history_state(case, index, size):
    history = case['history']
    if not 0 <= index < len(history['time']):
        raise ValueError('The replay index must select a saved history sample')
    wave = np.array(history['amplitudes_real'][index])+1j*np.array(history['amplitudes_imag'][index])
    if wave.shape != (size,):
        raise ValueError('The saved and current orbital sets differ')
    return np.r_[wave, history['mass'][index], history['angular'][index], history['reservoirs'][index]]


def calculate(formed_file, *, refined=False, end_width=20., continue_from=None,
              angular_number=None, angular_phase=.73, conversion=True, continue_index=None):
    started = time.monotonic()
    formed = read_result(formed_file)
    source = read_result(formed['source_file'])
    roots = read_result(formed['resonance_file'])
    if (roots['source_file'] != formed['source_file']
            or not source['deficit'] == roots['deficit'] == formed['deficit']
            or not source.get('postnewtonian', 'off') == roots.get('postnewtonian', 'off') == formed['postnewtonian']):
        raise ValueError('Formation and crossing must use the same particle masses and radial PN model')
    crossing = formed.get('control_clock') or roots['crossings'][0]
    model, center, escape, horizon, validation = build_model(refined=refined,
        deficit=formed['deficit'], open_energy_scale=formed['open_energy_scale'],
        postnewtonian=formed['postnewtonian'], **saved_kerr_ranges(source))
    previous = formed['samples'][-1]
    absolute_start = formed['absolute_stop']
    initial_conversion = previous['inclusive_b']-formed['samples'][0]['inclusive_b']
    state = np.array(previous['state_real'])+1j*np.array(previous['state_imag'])
    wave_scale = np.ones(model.size)
    if continue_from is not None:
        if angular_number is not None:
            raise ValueError('A continuation must preserve its angular perturbation without reseeding')
        original = read_result(continue_from)
        if (original['formed_file'] != formed_file
                or (continue_index is None and original['refined'] != refined)):
            raise ValueError('A continuation must retain its formation history and numerical model')
        case = original['case']
        if case['conversion'] != conversion:
            raise ValueError('A continuation must retain its conversion setting')
        state = np.array(case['final_state_real'])+1j*np.array(case['final_state_imag'])
        wave_scale = np.array(case['wave_scale'])
        absolute_start = original['absolute_start']+case['actual_duration']
        initial_conversion = case['net_conversion_to_B']
        if continue_index is not None:
            state = saved_history_state(case, continue_index, model.size)
            absolute_start = original['absolute_start']+case['history']['time'][continue_index]
            initial_conversion = case['history']['conversion_to_B'][continue_index]
    elif angular_number is not None:
        state, wave_scale = seeded_angular_state(state, model, angular_number, angular_phase)
    if continue_index is not None and continue_from is None:
        raise ValueError('An indexed replay requires a saved passage')
    z = state[:model.size]
    fast = CompiledSpinRates(model, center, escape, horizon, conversion=conversion)
    frame = pump_phase_frame(model, fast(0., state)[:model.size], z)
    duration = crossing['tau']+end_width*crossing['passage_time']-absolute_start
    if duration <= 0:
        raise ValueError('The continuation must end later than its initial state')
    last_report = time.monotonic()
    def progress(tau):
        nonlocal last_report
        now = time.monotonic()
        if now-last_report >= 30.:
            print(json.dumps(dict(tau=tau, seconds=now-started)), flush=True)
            last_report = now
    case = evolve_spin(model, center, escape, horizon, z, duration=duration,
        initial_state=state, wave_scale=wave_scale, frame_shift=frame, conversion=conversion,
        initial_conversion=initial_conversion, compiled=True, quadratic_transverse=True,
        transverse_limit=1e-8, samples=2049, tolerance=3e-11 if refined else 2e-9,
        step_factor=20. if refined else 40., progress=progress)
    h = case['history']
    t, values = terminal_window(h['time'], h['conversion_to_B'], 5*crossing['passage_time'])
    radial = np.array(h['population'])[:, [1, model.stride+1]].sum(axis=1)
    angular = np.array(h['population'])[:, np.r_[model.upper, model.lower]].sum(axis=1)
    tail_mean = float(trapezoid(values, t)/(t[-1]-t[0]))
    return dict(formed_file=formed_file, refined=refined, source_file=formed['source_file'],
        resonance_file=formed['resonance_file'], deficit=formed['deficit'],
        open_energy_scale=formed['open_energy_scale'],
        postnewtonian=formed['postnewtonian'], absolute_start=absolute_start, continue_from=continue_from,
        continue_index=continue_index,
        end_width=end_width, duration=duration, initial_conversion=initial_conversion,
        added_angular_number=angular_number, added_angular_phase=angular_phase if angular_number else None,
        initial_state_real=state.real.tolist(), initial_state_imag=state.imag.tolist(),
        formation_balance_errors=formed['balance_errors'], case=case,
        maximum_radial=float(max(radial)),
        final_radial=float(radial[-1]),
        maximum_angular_number=float(max(angular)), final_angular_number=float(angular[-1]),
        tail_mean_conversion=tail_mean, tail_conversion_range=[float(min(values)), float(max(values))],
        tail_absolute_interval=(absolute_start+t[[0, -1]]).tolist(),
        shell_balance=shell_balance(case),
        snapshots=snapshot_diagnostics(model, center, escape, horizon, h, conversion),
        validation=validation,
        limitations=['The prior stage uses a nonlinear adiabatic reduction, not a direct microscopic-seed fast-phase integration',
            ('Dilute angular perturbations are propagated from the junction; their initial magnitude and phase are prescribed'
             if np.any(z[np.r_[model.upper, model.lower]]) else
             'Angular amplitudes remain zero; the separately checked negligible angular seeds are not propagated here'),
            'Only selected radial conservative PN terms and leading open sources are present',
            'The finite terminal average is not an asymptotic composition']
            + (['This indexed replay refines a local segment from a saved state, not its prior history']
               if continue_index is not None else []))
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('formed')
    parser.add_argument('--refined', action='store_true')
    parser.add_argument('--end-width', type=float, default=20.)
    parser.add_argument('--continue-from')
    parser.add_argument('--continue-index', type=int)
    parser.add_argument('--angular-number', type=float)
    parser.add_argument('--angular-phase', type=float, default=.73)
    parser.add_argument('--conversion-off', action='store_true')
    parser.add_argument('--output', default='flavor_formed_passage.json')
    args = parser.parse_args()
    if not np.isfinite(args.end_width) or args.end_width <= 0:
        parser.error('Require a finite positive end width')
    result = calculate(args.formed, refined=args.refined, end_width=args.end_width,
                       continue_from=args.continue_from, angular_number=args.angular_number,
                       angular_phase=args.angular_phase, conversion=not args.conversion_off,
                       continue_index=args.continue_index)
    (output_file(args.output)).write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items()
                     if k not in ('case', 'snapshots', 'validation', 'initial_state_real', 'initial_state_imag')}, indent=2))
