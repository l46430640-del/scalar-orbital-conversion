"""Energy-consistent BH absorption on the n=2,3 conversion model.

Hydrogenic profiles dilate with the BH mass. Only the resonant shell
Hamiltonian and leading m=0 absorption are retained. Prepared centers are
not a formation history, and continuum losses are not evolved here.
"""
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eig
from scipy.optimize import brentq
from .research_flavor_angular import AngularSidebands, OCCUPIED, UPPER, LOWER, SHELL_STATES


class AbsorbingHole(AngularSidebands):
    def __init__(self, background, alpha, fraction, deficit, beta=.5, *, fine=True, states=SHELL_STATES):
        if not 0 < deficit < .02:
            raise ValueError('Require nearby, unequal scalar masses')
        super().__init__(background, alpha, fraction, 1-deficit, beta, fine=fine, states=states)
        self.deficit = deficit
        self.bohr = self.fields.bohr
        self.fine_piece = self.fields.levels(alpha, 0., fine=fine)-self.bohr
        self.hyper_piece = self.levels-self.bohr-self.fine_piece
        gap = self.levels[1]-self.levels[0]
        self.carrier_N = (1/alpha**2+self.levels[0])/fraction
        self.carrier_K = 2*(deficit/alpha**2+self.levels[0]-self.levels[self.stride])/fraction
        self.physical_detuning = self.parent.reference+gap/fraction-self.carrier_K
        self.linear = self.bare+(self.physical_detuning-self.parent.reference)*self.shell
        self.widths0 = self.horizon_widths()
        self.dispersion = None
        self.radial_pn = None

    def moving_levels(self, mass):
        # m=0 absorption leaves BH angular momentum fixed: chi=chi0/mass^2.
        return mass**2*self.bohr+mass**4*self.fine_piece+mass**3*self.hyper_piece

    def moving_widths(self, mass):
        spin = self.parent.spin/mass**2
        if mass <= 0 or not 0 <= spin < 1:
            raise ValueError('Require a positive mass and subextremal BH')
        rp = 1+math.sqrt(1-spin*spin)
        rp0 = 1+math.sqrt(1-self.parent.spin**2)
        return self.widths0*mass**5*rp/rp0

    def energy_terms(self, z, mass, *, conversion=True):
        p = self.parent
        population = abs(z)**2
        ordinary, ordinary_gradient = self.ordinary(z)
        fast, fast_gradient = self.fast(z, conversion=conversion)
        levels = self.moving_levels(mass)
        derivatives = 2*mass*self.bohr+4*mass**3*self.fine_piece+3*mass**2*self.hyper_piece
        interaction = mass*ordinary+p.alpha**2*mass**3*fast
        force = mass*ordinary_gradient+p.alpha**2*mass**3*fast_gradient
        # Evaluate the small frequency increment without subtracting close levels.
        difference = ((mass-1)*(mass+1)*self.bohr
            +(mass-1)*(mass+1)*(mass*mass+1)*self.fine_piece
            +(mass-1)*(mass*mass+mass+1)*self.hyper_piece)
        linear = self.linear+difference/p.fraction
        rotating = float(linear@population)+interaction
        gradient = linear*z+force
        binding_gradient = levels/p.fraction*z+force
        number, light = sum(population), sum(population[self.stride:])
        energy = (mass+p.fraction*(number-self.deficit*light)
            +p.fraction*p.alpha**2*(levels@population+p.fraction*interaction))
        mass_derivative = (1+p.fraction*p.alpha**2*(derivatives@population)
            +p.fraction**2*p.alpha**2*(ordinary+3*p.alpha**2*mass**2*fast))
        if self.dispersion is not None:
            correction = self.dispersion.energy_gradient(z, mass, conversion=conversion)
            rotating += p.fraction*correction['energy']
            gradient += p.fraction*correction['gradient']
            binding_gradient += p.fraction*correction['gradient']
            energy += p.fraction**3*p.alpha**2*correction['energy']
            mass_derivative += p.fraction**3*p.alpha**2*correction['mass_derivative']
        if self.radial_pn is not None:
            slots = np.array([0, 1, self.stride, self.stride+1])
            correction = self.radial_pn.energy_gradient(z[slots], mass, p.alpha, p.fraction)
            rotating += correction['energy']
            gradient[slots] += correction['gradient']
            binding_gradient[slots] += correction['gradient']
            energy += p.fraction**2*p.alpha**2*correction['energy']
            mass_derivative += p.fraction**2*p.alpha**2*correction['mass_derivative']
        return dict(energy=float(energy), rotating=float(rotating), gradient=gradient,
            binding_gradient=binding_gradient, mass_derivative=float(mass_derivative))

    def rates(self, z, mass, center, *, feedback='energy', horizon_scale=1., conversion=True):
        if feedback not in ('energy', 'rest', 'fixed') or horizon_scale < 0:
            raise ValueError('Invalid feedback model or absorption scale')
        terms = self.energy_terms(z, mass, conversion=conversion)
        widths = horizon_scale*self.moving_widths(mass)
        flux = widths*abs(z[self.lower])**2
        p = self.parent
        rest_flux = p.fraction*(sum(flux)-self.deficit*sum(flux[3:]))
        binding_flux = p.fraction**2*p.alpha**2*np.sum(
            widths*(z[self.lower].conj()*terms['binding_gradient'][self.lower]).real)
        energy_flux = float(rest_flux+binding_flux)
        if terms['mass_derivative'] <= 0 or energy_flux < -1e-18:
            raise ArithmeticError('Absorption left the positive-energy, dilute regime')
        mass_rate = (energy_flux/terms['mass_derivative'] if feedback == 'energy'
                     else rest_flux if feedback == 'rest' else 0.)
        x = center['solution']
        dz = -1j*(terms['gradient']-(x[4]+x[5]*self.invariant)*z)
        dz[self.lower] -= widths*z[self.lower]/2
        gap = mass*mass*5/(72*p.fraction)
        return dict(**terms, dz=dz, dm=float(mass_rate), flux=flux,
            energy_flux=energy_flux, rest_flux=float(rest_flux),
            adiabaticity=float(abs(mass_rate/mass)/gap))

    def evolve(self, center, *, duration, amplitude=1e-4, feedback='energy',
               horizon_scale=1., conversion=True, tolerance=2e-9, step_factor=.5, samples=1025):
        if self.size != 12:
            raise ValueError('Use evolve_open for an expanded shell history')
        x = center['solution']
        matrix = self.operator(center)['matrix'].astype(complex)
        matrix[2:, 2:] -= .5j*horizon_scale*np.diag(self.horizon_widths())
        values, vectors = eig(matrix)
        index = int(np.argmax(values.imag))
        initial = np.zeros(17, dtype=complex)
        initial[OCCUPIED] = x[:4]
        initial[UPPER] = amplitude*vectors[:2, index]
        initial[LOWER] = amplitude*vectors[2:, index].conj()
        initial[12] = 1.
        options = dict(feedback=feedback, horizon_scale=horizon_scale, conversion=conversion)
        def rhs(t, y):
            row = self.rates(y[:12], float(y[12].real), center, **options)
            flux = row['flux']
            return np.r_[row['dz'], row['dm'], sum(flux[:3]), sum(flux[3:]),
                         self.invariant[LOWER]@flux, row['energy_flux']]
        times = np.linspace(0., duration, samples)
        solved = solve_ivp(rhs, (0., duration), initial, method='DOP853', t_eval=times,
            rtol=tolerance, atol=1e-13, max_step=step_factor/max(abs(values)))
        if not solved.success:
            raise ArithmeticError(solved.message)
        z, mass = solved.y[:12], solved.y[12].real
        population = abs(z)**2
        rows = [self.rates(w, m, center, **options) for w, m in zip(z.T, mass)]
        energy = np.array([r['energy'] for r in rows])
        balance_energy = energy+solved.y[16].real if feedback == 'fixed' else energy
        number = np.sum(population, axis=0)+np.sum(solved.y[13:15].real, axis=0)
        invariant = self.invariant@population+solved.y[15].real
        angular = self.magnetic@population
        radial, upper = np.sum(population[[1, 7]], axis=0), np.sum(population[UPPER], axis=0)
        conversion_amount = np.sum(population[6:], axis=0)+solved.y[14].real-np.sum(population[6:, 0])
        monomial = z[0]**2*z[6].conj()*z[7].conj()
        phase = np.unwrap(np.angle(monomial))
        return dict(**options, alpha=self.parent.alpha, fraction=self.parent.fraction,
            deficit=self.deficit, physical_detuning=self.physical_detuning,
            center_residual=center['residual'], duration=duration, amplitude=amplitude,
            tolerance=tolerance, step_factor=step_factor, samples=samples, evaluations=solved.nfev,
            initial_growth=float(values[index].imag), initial_radial=float(radial[0]),
            final_radial=float(radial[-1]), minimum_radial=float(min(radial)),
            final_upper=float(upper[-1]), maximum_upper=float(max(upper)), final_mass=float(mass[-1]),
            final_absorbed=solved.y[13:15, -1].real.tolist(),
            net_conversion_to_B=float(conversion_amount[-1]),
            maximum_conversion_to_B=float(max(conversion_amount)),
            minimum_conversion_to_B=float(min(conversion_amount)),
            phase_winding=float((phase[-1]-phase[0])/(2*math.pi)),
            minimum_conversion_monomial=float(min(abs(monomial))),
            maximum_energy_balance_error=float(max(abs(balance_energy-balance_energy[0]))),
            maximum_number_balance_error=float(max(abs(number-number[0]))),
            maximum_invariant_balance_error=float(max(abs(invariant-invariant[0]))),
            maximum_angular_error=float(max(abs(angular-angular[0]))),
            maximum_adiabaticity=max(r['adiabaticity'] for r in rows),
            minimum_mass_derivative=min(r['mass_derivative'] for r in rows),
            final_amplitudes_real=z[:, -1].real.tolist(), final_amplitudes_imag=z[:, -1].imag.tolist(),
            history=dict(time=times.tolist(), population=population.T.tolist(), mass=mass.tolist(),
                absorbed=solved.y[13:15].real.T.tolist(), phase=phase.tolist(),
                conversion_to_B=conversion_amount.tolist()))


def prepare_center(background, alpha, fraction, excitation, beta=.5, *, fine=True):
    """Tune a physical mass deficit rather than imposing a freely varying detuning."""
    def construct(deficit):
        model = AbsorbingHole(background, alpha, fraction, deficit, beta, fine=fine)
        center = model.parent.branch(excitation)
        return model, center
    def mismatch(deficit):
        model, center = construct(deficit)
        return model.physical_detuning-center['solution'][-1]
    estimate = 5*alpha**2/144
    deficit = brentq(mismatch, .7*estimate, 1.3*estimate, xtol=1e-20, rtol=2e-14)
    model, center = construct(deficit)
    center['tuning_residual'] = float(mismatch(deficit))
    center['solution'][-1] = model.physical_detuning
    wave = np.zeros(12, dtype=complex)
    wave[OCCUPIED] = center['solution'][:4]
    error = model.energy_terms(wave, 1.)['gradient']-(
        center['solution'][4]+center['solution'][5]*model.invariant)*wave
    center['residual'] = float(max(abs(error)))
    if center['residual'] > 1e-10:
        raise ArithmeticError('Physical mass tuning failed to reproduce the prepared center')
    return model, center
