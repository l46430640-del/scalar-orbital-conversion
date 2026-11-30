"""Nonlinear adiabatic radial response with slowly evolving cloud charges.

This reduction applies before the first radial resonance, while the forced
branch is isolated. It removes rapid radial phases rather than evolving them
through billions of orbital times. Its invariance defect must be checked.
"""
import numpy as np
from scipy.optimize import root
from .research_flavor_formation import pump_phase_frame


def real_pair(wave):
    return np.r_[np.asarray(wave).real, np.asarray(wave).imag]


def complex_pair(value):
    return np.asarray(value)[:2]+1j*np.asarray(value)[2:]


class RadialFormationManifold:
    def __init__(self, model, fast):
        self.model, self.fast = model, fast
        self.parents = np.array([0, model.stride])
        self.radial = self.parents+1

    def state(self, slow, radial):
        """Use P_A=N_A211+3 N_A311+2 N_B311 and P_B=N-P_A."""
        slow, radial = np.asarray(slow, dtype=float), np.asarray(radial, dtype=complex)
        if slow.shape != (4,) or radial.shape != (2,) or not np.isfinite(slow).all() or not np.isfinite(radial).all():
            raise ValueError('Require four finite slow coordinates and two radial amplitudes')
        a, b = abs(radial)**2
        population = np.exp(slow[:2])+[-3*a-2*b, 2*a+b]
        if np.any(population <= 0):
            raise ValueError('The radial response exhausts a parent')
        state = np.zeros(self.model.size+14, dtype=complex)
        state[self.parents] = np.sqrt(population)
        state[self.radial] = radial
        state[self.model.size:self.model.size+2] = slow[2:]
        return state

    def split(self, slow, radial):
        state = self.state(slow, radial)
        drift = self.fast(0., state)
        wave = state[:self.model.size]
        frame = pump_phase_frame(self.model, drift[:self.model.size], wave)
        changes = 2*(wave.conj()*drift[:self.model.size]).real
        a, b = changes[self.radial]
        charge_rates = changes[self.parents]+[3*a+2*b, -2*a-b]
        slow_rate = np.r_[charge_rates/np.exp(slow[:2]),
                          drift[self.model.size:self.model.size+2].real]
        radial_rate = drift[self.radial]+1j*frame[self.radial]*radial
        return dict(state=state, slow_rate=slow_rate, radial_rate=radial_rate,
                    reservoir_rate=drift[self.model.size+2:].real)

    def jacobian(self, slow, radial, step=None):
        if step is None:
            step = 1e-4*np.sqrt(min(np.exp(slow[:2])))
        def evaluate(displacement):
            return real_pair(self.split(slow, radial+complex_pair(displacement))['radial_rate'])
        eye = np.eye(4)*step
        return np.column_stack([(8*(evaluate(d/2)-evaluate(-d/2))
                                -(evaluate(d)-evaluate(-d)))/(6*step) for d in eye])

    def stationary(self, slow):
        """Solve near the linear forced root, away from a branch fold."""
        zero = np.zeros(2, dtype=complex)
        source = real_pair(self.split(slow, zero)['radial_rate'])
        matrix = self.jacobian(slow, zero)
        linear = np.linalg.solve(matrix, -source)
        amplitude = float(np.linalg.norm(linear))
        if not amplitude > 0:
            raise ValueError('Require a nonzero forced radial response')
        source_norm = float(np.linalg.norm(source))
        def equation(x):
            return real_pair(self.split(slow, complex_pair(amplitude*x))['radial_rate'])/source_norm
        solved = root(equation, linear/amplitude, method='hybr', options={'xtol': 2e-10})
        residual = float(np.linalg.norm(equation(solved.x)))
        if residual > 2e-9:
            raise ArithmeticError(f'Nonlinear radial root residual {residual:g}: {solved.message}')
        wave = complex_pair(amplitude*solved.x)
        jacobian = self.jacobian(slow, wave)
        return dict(radial=wave, jacobian=jacobian, relative_root_residual=residual,
                    linear=complex_pair(linear), source_norm=source_norm)

    def response(self, slow, *, lag=True, time_step=500.):
        if not np.isfinite(time_step) or time_step <= 0:
            raise ValueError('Require a finite positive time differentiation step')
        base = self.stationary(slow)
        stationary = self.split(slow, base['radial'])
        correction = np.zeros(2, dtype=complex)
        derivative = np.zeros(2, dtype=complex)
        if lag:
            step = time_step*stationary['slow_rate']
            left, right = [self.stationary(slow+sign*step)['radial'] for sign in (-1., 1.)]
            derivative = (right-left)/(2*time_step)
            correction = complex_pair(np.linalg.solve(base['jacobian'], real_pair(derivative)))
        result = self.split(slow, base['radial']+correction)
        return dict(**result, stationary=base['radial'], lag=correction,
                    stationary_derivative=derivative, root=base,
                    relative_lag=float(np.linalg.norm(correction)/np.linalg.norm(base['radial'])))

    def defect(self, slow, *, lag=True, time_step=500.):
        """Check F_q(q(s),s)-Dq(s)S(q(s),s) without imposing stationarity."""
        row = self.response(slow, lag=lag, time_step=time_step)
        derivative = []
        for step in (time_step, time_step/2):
            samples = [self.response(slow+sign*step*row['slow_rate'], lag=lag,
                                     time_step=time_step)['state'][self.radial] for sign in (-1., 1.)]
            derivative.append((samples[1]-samples[0])/(2*step))
        velocity = (4*derivative[1]-derivative[0])/3
        mismatch = row['radial_rate']-velocity
        return dict(relative_lag=row['relative_lag'],
            root_relative_residual=row['root']['relative_root_residual'],
            radial_population=float(sum(abs(row['state'][self.radial])**2)),
            relative_nonlinear_shift=float(np.linalg.norm(row['stationary']-row['root']['linear'])
                                           /np.linalg.norm(row['root']['linear'])),
            defect_norm=float(np.linalg.norm(mismatch)),
            defect_over_source=float(np.linalg.norm(mismatch)/row['root']['source_norm']),
            species_rate_defect=float(4*np.vdot(row['state'][self.radial], mismatch).real),
            radial_number_derivative=float(2*np.vdot(row['state'][self.radial], velocity).real),
            radial_derivative_norm=float(np.linalg.norm(velocity)),
            derivative_step_difference=float(np.linalg.norm(derivative[0]-derivative[1])),
            minimum_singular_value=float(min(np.linalg.svd(row['root']['jacobian'], compute_uv=False))),
            logarithmic_norm=float(max(np.linalg.eigvalsh((row['root']['jacobian']+row['root']['jacobian'].T)/2))))
