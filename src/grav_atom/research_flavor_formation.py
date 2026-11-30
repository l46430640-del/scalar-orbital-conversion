"""Restricted two-pump growth and passive coherent angular formation probes.

The pump trajectory sets every other orbital to zero and disables species
conversion. It is a preparation screen, not a full twelve-orbital history.
Instantaneous eigenvalue integrals are adiabatic gain estimates, not bounds.
"""
import math
import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.special import logsumexp
from .research_flavor_compiled import CompiledSpinRates


def pump_phase_frame(model, drift, wave):
    """Use the two conserved charges to hold both 211 phases stationary."""
    parents = np.array([0, model.stride])
    if np.any(np.asarray(wave)[parents] == 0):
        raise ValueError('Require two nonzero 211 amplitudes')
    frequency = -(np.asarray(drift)[parents]/np.asarray(wave)[parents]).imag
    coefficients = np.linalg.solve(np.c_[np.ones(2), model.invariant[parents]], frequency)
    return coefficients[0]+coefficients[1]*model.invariant


def pump_formation(model, center, escape, horizon, *, seed_log=-180., duration=240.,
                   tolerance=2e-10, max_step=.125, seed_ratio=1.):
    """Grow two 211 pumps at the total energy/J of the prescribed preparation.

    Populations use the original reference total cloud number, mass uses its
    reference BH mass, and tau=f*alpha**3*t/M_ref. The solver clock multiplies
    tau by the initial A211 number growth rate.
    """
    if not -600 < seed_log < -20 or duration <= 0:
        raise ValueError('Require small representable seeds and positive duration')
    p = model.parent
    slots = np.array([0, model.stride])
    target = np.zeros(model.size, dtype=complex)
    target[slots] = np.sqrt([1-p.beta, p.beta])
    target_terms = model.energy_terms(target, 1., angular=p.spin, conversion=False)
    mass0 = target_terms['energy']
    angular0 = p.spin+p.fraction/p.alpha
    fast = CompiledSpinRates(model, center, escape, horizon, conversion=False)

    def physical(y):
        state = np.zeros(model.size+14, dtype=complex)
        state[slots] = np.exp(y[:2]/2)
        state[model.size:model.size+2] = y[2:4]
        return state

    if not np.isfinite(seed_ratio) or seed_ratio <= 0 or not -600 < seed_log+math.log(seed_ratio) < -20:
        raise ValueError('Require two small finite positive pump seeds')
    initial = np.r_[seed_log, seed_log+math.log(seed_ratio), mass0, angular0]
    initial_state = physical(initial)
    initial_rate = fast(0., initial_state)
    scale = float(2*(initial_rate[0]/initial_state[0]).real)
    if scale <= 0:
        raise ValueError('The initial hole must amplify A211')

    def equation(t, y):
        state = physical(y)
        rates = fast(t/scale, state)
        return np.r_[2*(rates[slots]/state[slots]).real,
                     rates[model.size:model.size+2].real]/scale

    solved = solve_ivp(equation, (0., duration), initial, method='BDF',
        rtol=tolerance, atol=tolerance/100, max_step=max_step,
        first_step=min(.01, duration), dense_output=True)
    if not solved.success:
        raise ArithmeticError(solved.message)
    initial_energy = model.energy_terms(initial_state[:model.size], mass0,
                                         angular=angular0, conversion=False)['energy']
    initial_j = angular0+p.fraction/p.alpha*sum(np.exp(initial[:2]))
    energy_error, angular_error, off_pump_rate = 0., 0., 0.
    rows = []
    for t, y in zip(solved.t, solved.y.T):
        state = physical(y)
        terms = model.energy_terms(state[:model.size], y[2], angular=y[3], conversion=False)
        rates = fast(t/scale, state)
        off = np.setdiff1d(np.arange(model.size), slots)
        off_pump_rate = max(off_pump_rate, max(abs(rates[off])))
        energy_error = max(energy_error, abs(terms['energy']-initial_energy))
        angular_error = max(angular_error, abs(y[3]+p.fraction/p.alpha*
                                               np.exp(y[:2]).sum()-initial_j))
        rows.append(dict(scaled_time=float(t), tau=float(t/scale),
            population=np.exp(y[:2]).tolist(), mass=float(y[2]), angular=float(y[3]),
            spin=float(y[3]/y[2]**2)))
    return dict(seed_log=seed_log, seed_ratio=seed_ratio, duration=duration, tolerance=tolerance, max_step=max_step,
        initial_mass=mass0, initial_angular=angular0, initial_spin=angular0/mass0**2,
        time_scale=scale, evaluations=solved.nfev, samples=rows,
        maximum_energy_error=energy_error, maximum_angular_error=angular_error,
        maximum_off_pump_rate=float(off_pump_rate)), solved, fast


def angular_generator(model, fast, wave, mass, angular, *, step=2e-4):
    """Linear generator for (A322,B322,conjugate six m=0 partners).

    The two parent phases are stationary. The remaining axial phase freedom
    changes only a common imaginary eigenvalue shift in this angular sector.
    """
    if not np.isfinite(step) or step <= 0:
        raise ValueError('Require a finite positive differentiation step')
    parents = np.array([0, model.stride])
    slots = np.r_[model.upper, model.lower]
    base = np.asarray(wave, dtype=complex).copy()
    if np.any(base[parents] == 0) or np.any(base[slots] != 0):
        raise ValueError('Require nonzero parents and zero angular background')
    state = np.r_[base, mass, angular, np.zeros(12)].astype(complex)
    drift = fast(0., state)[:model.size]
    frame = pump_phase_frame(model, drift, base)

    def flow(displacement):
        perturbed = state.copy()
        perturbed[slots[:2]] += displacement[:2]
        perturbed[slots[2:]] += displacement[2:].conjugate()
        rate = fast(0., perturbed)[:model.size]+1j*frame*perturbed[:model.size]
        return np.r_[rate[slots[:2]], rate[slots[2:]].conjugate()]

    eye = np.eye(len(slots))*step
    def derivative(d):
        return (8*(flow(d/2)-flow(-d/2))-(flow(d)-flow(-d)))/(6*step)
    matrix = np.column_stack([derivative(d) for d in eye])
    imaginary = np.column_stack([derivative(1j*d)/1j for d in eye])
    return matrix, dict(complex_linearity_error=float(max(abs(matrix-imaginary).ravel())),
                        angular_source_norm=float(np.linalg.norm(flow(np.zeros(len(slots))))),
                        frame=frame.tolist())


def pump_radial_response(model, fast, wave, mass, angular, *, step=1e-4):
    """Conditional linear 311 response to the two frozen 211 pumps.

    A large response or a large nonlinear residual invalidates the restricted
    pump screen locally. A small response does not establish a formed history.
    """
    parents = np.array([0, model.stride])
    radial = parents+1
    state = np.r_[wave, mass, angular, np.zeros(12)].astype(complex)
    rate = fast(0., state)[:model.size]
    frame = pump_phase_frame(model, rate, state[:model.size])
    def flow(x):
        y = state.copy()
        y[radial] = x[:2]+1j*x[2:]
        drift = fast(0., y)[:model.size]+1j*frame*y[:model.size]
        return np.r_[drift[radial].real, drift[radial].imag]
    zero = np.zeros(4)
    source = flow(zero)
    eye = np.eye(4)*step
    matrix = np.column_stack([(8*(flow(d/2)-flow(-d/2))-(flow(d)-flow(-d)))/(6*step)
                              for d in eye])
    response = np.linalg.solve(matrix, -source)
    eigenvalues = np.linalg.eigvals(matrix)
    normal = .5*(matrix[:2, :2]+matrix[2:, 2:])+.5j*(matrix[2:, :2]-matrix[:2, 2:])
    anomalous = .5*(matrix[:2, :2]-matrix[2:, 2:])+.5j*(matrix[2:, :2]+matrix[:2, 2:])
    # A frozen resonance can produce an arbitrarily large formal linear root.
    # Do not evaluate the full dilute-cloud model on that unphysical state.
    residual = (float(np.linalg.norm(flow(response))/np.linalg.norm(source))
                if response@response < 1 and np.linalg.norm(source) else None)
    return dict(population=float(response@response), source_norm=float(np.linalg.norm(source)),
        minimum_singular_value=float(min(np.linalg.svd(matrix, compute_uv=False))),
        maximum_real_eigenvalue=float(max(eigenvalues.real)),
        nonlinear_relative_residual=residual,
        amplitudes_real=response[:2].tolist(), amplitudes_imag=response[2:].tolist(),
        generator_real=normal.real.tolist(), generator_imag=normal.imag.tolist(),
        anomalous_generator_norm=float(np.linalg.norm(anomalous)),
        source_real=source[:2].tolist(), source_imag=source[2:].tolist())


def adiabatic_particular(matrix, source, matrix_derivative, source_derivative):
    """First causal lag for qdot=L(t)q+s(t), away from a crossing."""
    static = np.linalg.solve(matrix, -source)
    derivative = np.linalg.solve(matrix, -(matrix_derivative@static+source_derivative))
    lag = np.linalg.solve(matrix, derivative)
    return static, lag


def angular_gain_screen(model, center, escape, horizon, formation, solved, *,
                        samples=401, conversion=False, threshold=1e-6):
    """Integrate instantaneous fastest angular number growth on a pump path.

    Early negligible populations are included with a coarser time grid. The
    growth integral uses the largest real eigenvalue at each point, so it can
    switch eigenbranches. It must not be called a propagated vacuum seed.
    """
    if samples < 21 or not 0 < threshold < 1:
        raise ValueError('Require a resolved grid and a dilute positive threshold')
    fast = CompiledSpinRates(model, center, escape, horizon, conversion=conversion)
    scale = formation['time_scale']
    initial = solved.y[0, 0]
    onset = max(0., -30.-initial)
    onset = min(onset, formation['duration'])
    times = np.unique(np.r_[np.linspace(0., onset, 31),
                           np.linspace(onset, formation['duration'], samples)])
    rows, circular = [], []
    closure_error = 0.
    for t in times:
        y = solved.sol(t)
        wave = np.zeros(model.size, dtype=complex)
        wave[[0, model.stride]] = np.exp(y[:2]/2)
        matrix, diagnostics = angular_generator(model, fast, wave, y[2], y[3])
        circular.append(matrix[:2, :2])
        closure_error = max(closure_error, float(np.linalg.norm(matrix[:2, 2:])))
        values, vectors = np.linalg.eig(matrix)
        index = np.argmax(values.real)
        gaps = abs(values-values[index])
        gaps[index] = np.inf
        rows.append(dict(scaled_time=float(t), tau=float(t/scale),
            population=np.exp(y[:2]).tolist(), mass=float(y[2]), angular=float(y[3]),
            fastest_amplitude_growth=float(values[index].real),
            fastest_frequency=float(values[index].imag),
            fastest_upper_weight=float(sum(abs(vectors[:2, index])**2)),
            minimum_spectral_gap=float(min(gaps)),
            eigenvector_condition=float(np.linalg.cond(vectors)), **diagnostics))
    gain = cumulative_trapezoid([2*r['fastest_amplitude_growth'] for r in rows],
                               [r['tau'] for r in rows], initial=0.)
    log_number = formation['seed_log']+math.log(2)+gain
    for row, g, n in zip(rows, gain, log_number):
        row.update(number_gain=float(g), log_adiabatic_angular_number=float(n))
    transport = None
    if not conversion:
        if closure_error > 1e-12:
            raise ArithmeticError('The circular subspace is not closed')
        transport = circular_transport([r['tau'] for r in rows], circular,
                                       seed_log=formation['seed_log'], threshold=threshold)
        for row, n in zip(rows, transport['log_total_number']):
            row['transported_log_angular_number'] = n
    reached = np.flatnonzero(log_number >= math.log(threshold))
    return dict(conversion=conversion, threshold=threshold, requested_samples=samples,
        interpretation='Instantaneous fastest-eigenvalue integral, not a bound or a propagated seed',
        first_sample_above_threshold=None if not len(reached) else rows[reached[0]],
        circular_closure_error=closure_error, circular_transport=transport, samples=rows)


def circular_transport(times, matrices, *, seed_log=-180., check_duration=25000., threshold=1e-6):
    """Follow two distinct instantaneous branches, including their connection.

    Equal incoherent classical seeds are specified in the original orbitals.
    Off-diagonal nonadiabatic transport is diagnosed and tested in short
    windows, rather than propagated over billions of orbital time units.
    """
    times, matrices = np.asarray(times), np.asarray(matrices)
    if len(times) < 5 or np.any(np.diff(times) <= 0) or matrices.shape != (len(times), 2, 2):
        raise ValueError('Require ordered times and matching two-mode generators')
    values, vectors = [], []
    for matrix in matrices:
        eig, vec = np.linalg.eig(matrix)
        if vectors:
            overlap = abs(np.linalg.solve(vectors[-1], vec))
            order = [0, 1] if np.trace(overlap) >= overlap[0, 1]+overlap[1, 0] else [1, 0]
        else:
            order = np.argsort(eig.imag)
        eig, vec = eig[order], vec[:, order]
        if vectors:
            for k in range(2):
                phase = np.vdot(vectors[-1][:, k], vec[:, k])
                vec[:, k] *= np.exp(-1j*np.angle(phase))
        values.append(eig)
        vectors.append(vec)
    values, vectors = np.asarray(values), np.asarray(vectors)
    derivative = np.gradient(vectors, times, axis=0, edge_order=2)
    connection = np.array([np.linalg.solve(v, dv) for v, dv in zip(vectors, derivative)])
    diagonal = np.diagonal(connection, axis1=1, axis2=2)
    gain = cumulative_trapezoid(2*(values-diagonal).real, times, axis=0, initial=0.)
    inverse = np.linalg.inv(vectors[0])
    initial_covariance = inverse@inverse.conjugate().T
    initial_error = float(np.max(abs(initial_covariance-np.eye(2))))
    if initial_error > 1e-10:
        raise ValueError('Initial branches must match orthonormal seeded orbitals')
    log_total = seed_log+logsumexp(gain, axis=1)
    gap = abs(values[:, 0]-values[:, 1])
    if np.any(gap == 0):
        raise ValueError('Distinct instantaneous branches are required')
    mixing = np.maximum(abs(connection[:, 0, 1]), abs(connection[:, 1, 0]))/gap
    spline = CubicSpline(times-times[0], matrices)
    checks = []
    # End before the probe is macroscopic; later fixed-pump growth is conditional.
    reached = np.flatnonzero(log_total >= math.log(threshold))
    last = max(0, reached[0]-1) if len(reached) else len(times)-1
    for index in np.unique([max(0, last-12), max(0, last-6), last]):
        start = times[index]-times[0]
        duration = min(check_duration, times[-1]-times[index])
        if duration <= 0:
            continue
        branch = int(np.argmax(values[index].real))
        initial = vectors[index, :, branch]
        def equation(t, z):
            matrix = spline(start+t)
            matrix = matrix-.5j*np.trace(matrix).imag*np.eye(2)
            return matrix@z
        propagated = solve_ivp(equation, (0., duration), initial, method='DOP853',
            rtol=2e-11, atol=2e-13, max_step=1000., t_eval=[duration])
        if not propagated.success:
            raise ArithmeticError(propagated.message)
        gain_spline = CubicSpline(times-times[0], gain[:, branch])
        predicted = float(np.exp(gain_spline(start+duration)-gain_spline(start)))
        actual = float(np.vdot(propagated.y[:, -1], propagated.y[:, -1]).real)
        checks.append(dict(start_tau=float(times[index]), duration=float(duration),
            predicted_number_gain=predicted, propagated_number_gain=actual,
            relative_difference=actual/predicted-1, evaluations=propagated.nfev))
    return dict(branch_number_gains=gain.tolist(), log_total_number=log_total.tolist(),
        maximum_connection_over_gap=float(max(mixing[:last+1])),
        minimum_gap_before_threshold=float(min(gap[:last+1])),
        initial_covariance_error=initial_error, short_propagation_checks=checks,
        interpretation='Adiabatic branch transport with equal incoherent classical seeds; '
                       'short propagation checks use an interpolated generator')
