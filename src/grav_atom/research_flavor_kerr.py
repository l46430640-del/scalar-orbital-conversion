"""Isolated Kerr pole corrections within the dressed Coulomb cloud model.

Real eigenfrequencies replace the truncated one-body spectrum. Optional
widths replace only explicit scalar monopole decay. Cloud vertices,
nonresonant propagators and mode profiles remain Coulomb approximations.
"""
from dataclasses import asdict
import numpy as np
from numpy.polynomial import chebyshev as cheb
from boson_ep.models import CFSettings, State
from boson_ep.relativity import solve_quasibound_cf
from boson_ep.spectrum import omega_real_M


class KerrPoleCorrection:
    def __init__(self, model, *, truncation=3200, nodes=5, degree=3,
                 mass_range=(.9999, 1.003), angular_lmax=12):
        if not 1 <= degree < nodes or not 0 < mass_range[0] < 1 < mass_range[1]:
            raise ValueError('Require an overdetermined polynomial around the initial mass')
        self.alpha, self.fraction = model.parent.alpha, model.parent.fraction
        self.spin = model.parent.spin
        self.states, self.ratios = model.states, model.fields.masses.copy()
        self.monopoles = np.array([ell == 0 for _, ell, _ in self.states])
        self.mass_range = tuple(mass_range)
        self.settings = CFSettings(truncation=truncation, angular_lmax=angular_lmax)
        self.configuration = dict(truncation=truncation, angular_lmax=angular_lmax,
            nodes=nodes, degree=degree, mass_range=list(mass_range), spin=self.spin)
        points = np.cos(np.pi*np.arange(nodes)/(nodes-1))
        self.center, self.half_range = np.mean(mass_range), (mass_range[1]-mass_range[0])/2
        masses = self.center+self.half_range*points
        self.records = [self.direct(float(mass)) for mass in masses]
        values = np.array([row['correction'] for row in self.records])
        widths = np.array([row['monopole_widths'] for row in self.records])
        self.coefficients = cheb.chebfit(points, values, degree)
        self.width_coefficients = cheb.chebfit(points, widths, degree)
        self.derivative_coefficients = cheb.chebder(self.coefficients)/self.half_range
        self.training_error = dict(
            correction=float(np.max(abs(cheb.chebval(points, self.coefficients).T-values))),
            width=float(np.max(abs(cheb.chebval(points, self.width_coefficients).T-widths))))

    def direct(self, mass, *, truncation=None, angular=None):
        """Solve at fixed boson masses and the specified BH angular momentum."""
        spin = (self.spin if angular is None else angular)/mass**2
        if mass <= 0 or not 0 <= spin < 1:
            raise ValueError('Require a positive mass and subextremal BH')
        settings = self.settings if truncation is None else CFSettings(
            truncation=truncation, angular_lmax=self.settings.angular_lmax)
        rows, correction, widths = [], [], []
        for label, ratio in zip(self.states, self.ratios):
            state, coupling = State(*label), self.alpha*mass*ratio
            approximate = omega_real_M(coupling, spin, state)
            pole = solve_quasibound_cf(coupling, spin, state, settings)
            if not pole.converged:
                raise ArithmeticError(f'Kerr pole did not converge: {pole.to_dict()}')
            # The binding correction uses E_B0, not the instantaneous E_B.
            correction.append((pole.frequency_M.real-approximate)/(mass*self.alpha**3))
            if state.l == 0:
                width = -2*pole.frequency_M.imag/(mass*self.fraction*self.alpha**3)
                if width <= 0:
                    raise ArithmeticError('A scalar monopole pole must decay')
                widths.append(width)
            rows.append(pole.to_dict())
        return dict(mass=mass, spin=spin, correction=correction, monopole_widths=widths, poles=rows)

    def evaluate(self, mass):
        if not self.mass_range[0] <= mass <= self.mass_range[1]:
            raise ValueError('BH mass left the calibrated Kerr interval')
        x = (mass-self.center)/self.half_range
        return dict(correction=cheb.chebval(x, self.coefficients),
            derivative=cheb.chebval(x, self.derivative_coefficients),
            monopole_widths=cheb.chebval(x, self.width_coefficients))

    def validate(self, *, truncation=None):
        masses = [1., self.center-.31*self.half_range, self.center+.27*self.half_range]
        rows = []
        for mass in masses:
            direct = self.direct(mass, truncation=truncation)
            fitted = self.evaluate(mass)
            rows.append(dict(mass=mass, direct=direct,
                maximum_correction_error=float(max(abs(fitted['correction']-direct['correction']))),
                maximum_relative_width_error=float(max(abs(
                    fitted['monopole_widths']/np.array(direct['monopole_widths'])-1)))))
        return rows

    def to_dict(self):
        return dict(configuration=self.configuration, solver=asdict(self.settings),
            coefficients=self.coefficients.tolist(), width_coefficients=self.width_coefficients.tolist(),
            training_error=self.training_error, records=self.records)
