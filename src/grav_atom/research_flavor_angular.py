"""Angular sidebands of the nonlinear interspecies radial conversion branch.

The n=2,3 hydrogenic shell model retains ordinary gravity and recoil with
zero total shell mismatch, plus the same fast GR vertex as the parent.
The default tests 322 with 200/300/320 partners. The basis can include
every n=2,3 angular state; higher principal shells remain excluded.
"""
import math
import numpy as np
from scipy.linalg import eig
from scipy.integrate import solve_ivp
from scipy.special import gammaln, lpmv
from .research_collective_mode import angular
from .research_flavor_nonlinear import FourOrbitals
from .research_two_species import CircularFields
SHELL_STATES = ((2, 1, 1), (3, 1, 1), (3, 2, 2), (2, 0, 0), (3, 0, 0), (3, 2, 0))
FULL_SHELL_STATES = SHELL_STATES+tuple((n, ell, m) for n in (2, 3)
    for ell in range(n) for m in range(-ell, ell+1) if (n, ell, m) not in SHELL_STATES)
OCCUPIED = np.array([0, 1, 6, 7])
UPPER = np.array([2, 8])
LOWER = np.array([3, 4, 5, 9, 10, 11])


class AngularSidebands:
    def __init__(self, background, alpha, fraction, ratio, beta=.5, *, fine=True, spin=None,
                 states=SHELL_STATES):
        if spin is None:
            spin = 4*alpha/(1+4*alpha*alpha)
        self.parent = FourOrbitals(background, alpha, fraction, ratio, beta, fine=fine, spin=spin)
        states = tuple(states)
        if states[:6] != SHELL_STATES or len(set(states)) != len(states) or not set(states) <= set(FULL_SHELL_STATES):
            raise ValueError('Extend the original orbitals with distinct n=2,3 shell states')
        self.stride, self.size = len(states), 2*len(states)
        self.occupied = np.array([0, 1, self.stride, self.stride+1])
        self.upper = np.array([2, self.stride+2])
        self.lower = np.r_[np.arange(3, 6), np.arange(self.stride+3, self.stride+6)]
        self.fields = f = CircularFields(states*2, (0,)*self.stride+(1,)*self.stride,
                                         ratio, background.grid.order)
        self.states = f.states
        self.shell = np.array([int(n == 3) for n, _, _ in self.states])
        self.magnetic = np.array([m for _, _, m in self.states])
        self.invariant = self.shell-np.array(f.species)/2
        self.pairs = [(i, j) for i in range(self.size) for j in range(self.size) if f.species[i] == f.species[j]]
        self.kernel = np.zeros((len(self.pairs), len(self.pairs)))
        self.recoil = np.zeros_like(self.kernel)
        groups = {}
        for slot, (i, j) in enumerate(self.pairs):
            key = (self.magnetic[j]-self.magnetic[i], self.shell[j]-self.shell[i])
            groups.setdefault(key, []).append(slot)
        for (magnetic, _), slots in groups.items():
            for rank in range(abs(magnetic), 5):
                density = np.array([f.masses[i]*angular(self.states[j][1], self.states[j][2],
                    self.states[i][1], self.states[i][2], rank, magnetic)*f.radials[i]*f.radials[j]
                    for i, j in np.array(self.pairs)[slots]]).T
                if np.any(density):
                    block = 4*math.pi/(2*rank+1)*density.T@(f.weights[:, None]*f.grid.potential(density, rank))
                    self.kernel[np.ix_(slots, slots)] += (block+block.T)/2
            momenta = np.array([f.momentum(i, j) for i, j in np.array(self.pairs)[slots]])
            self.recoil[np.ix_(slots, slots)] = (momenta.conj()@momenta.T).real
        self.kernel -= self.recoil
        polar, polar_weights = np.polynomial.legendre.leggauss(len(background.polar_weights))
        self.polar, self.polar_weights = polar, 2*math.pi*polar_weights
        angular_wave = np.array([math.sqrt((2*ell+1)/(4*math.pi)*math.exp(
            gammaln(ell-m+1)-gammaln(ell+m+1)))*lpmv(m, ell, polar) for _, ell, m in self.states])
        self.waves = f.radials[:, :, None]*angular_wave[:, None, :]
        self.pair_slots = [(i, j, 1 if i == j else 2) for i in range(self.size) for j in range(i, self.size)
                           if f.species[i] == f.species[j]]
        self.contact = np.zeros((len(self.pair_slots), len(self.pair_slots)))
        groups = {}
        for slot, (i, j, _) in enumerate(self.pair_slots):
            key = (self.magnetic[i]+self.magnetic[j], self.invariant[i]+self.invariant[j])
            groups.setdefault(key, []).append(slot)
        weights = (f.weights[:, None]*self.polar_weights).ravel()
        for slots in groups.values():
            waves = np.array([(self.waves[i]*self.waves[j]).ravel()
                              for i, j, _ in np.array(self.pair_slots)[slots]])
            self.contact[np.ix_(slots, slots)] = (3*math.pi/4)*(waves*weights)@waves.T
        levels = f.levels(alpha, spin, fine=fine)
        gap = levels[1]-levels[0]
        self.bare = np.array([(levels[i]-levels[self.stride*f.species[i]]-self.shell[i]*gap)/fraction
                              for i in range(self.size)])
        self.levels = levels
        self.pair_i, self.pair_j, self.multiplicity = np.array(self.pair_slots).T
        pair_species = np.array(self.fields.species)[self.pair_i]
        self.same_species_contact = np.where(
            pair_species[:, None] == pair_species[None, :], self.contact, 0.)

    def ordinary(self, z, *, recoil=True):
        wave = np.asarray(z, dtype=complex).reshape(2, self.stride)
        density = (wave.conj()[:, :, None]*wave[:, None, :]).ravel()
        potential = (self.kernel if recoil else self.kernel+self.recoil)@density
        energy = -.5*float(np.vdot(density, potential).real)
        gradient = -np.einsum('aji,aj->ai', potential.reshape(2, self.stride, self.stride), wave)
        return energy, gradient.ravel()

    def fast(self, z, *, conversion=True):
        i, j, multiplicity = self.pair_i, self.pair_j, self.multiplicity
        pairs = multiplicity*z[i]*z[j]
        contact = self.contact if conversion else self.same_species_contact
        potential = contact@pairs
        energy = -float(np.vdot(pairs, potential).real)
        gradient = np.zeros(self.size, dtype=complex)
        np.add.at(gradient, i, -multiplicity*z[j].conjugate()*potential)
        np.add.at(gradient, j, -multiplicity*z[i].conjugate()*potential)
        return energy, gradient

    def energy_gradient(self, z, detuning, *, fast=True, recoil=True):
        linear = self.bare+(detuning-self.parent.reference)*self.shell
        energy, gradient = self.ordinary(z, recoil=recoil)
        energy += float(linear@abs(z)**2)
        gradient += linear*z
        if fast:
            value, force = self.fast(z)
            energy += self.parent.alpha**2*value
            gradient += self.parent.alpha**2*force
        return energy, gradient

    def operator(self, result, *, step=1e-3, fast=True, recoil=True):
        """The original eight-mode angular block, including in an expanded basis."""
        x = result['solution']
        z = np.zeros(self.size, dtype=complex)
        z[self.occupied] = x[:4]
        slots = np.r_[self.upper, self.lower]
        real, imaginary = np.zeros((8, 8)), np.zeros((8, 8))
        # The force is cubic, so four-point differences remove the full
        # step-squared error rather than competing with weak growth rates.
        for column, slot in enumerate(slots):
            h = np.eye(self.size)[slot]*step
            def force(displacement):
                return self.energy_gradient(z+displacement, x[-1], fast=fast, recoil=recoil)[1][slots]
            real[:, column] = (8*(force(h/2)-force(-h/2))-(force(h)-force(-h))).real/(6*step)
            imaginary[:, column] = (8*force(.5j*h)-force(1j*h)).imag/(3*step)
        normal, anomalous = (real+imaginary)/2, (real-imaginary)/2
        normal -= np.diag(x[4]+x[5]*self.invariant[slots])
        matrix = np.block([[normal[:2, :2], anomalous[:2, 2:]],
                           [-anomalous[2:, :2], -normal[2:, 2:]]])
        return dict(matrix=matrix, normal=normal, anomalous=anomalous,
            hessian_symmetry_error=float(max(np.max(abs(normal-normal.T)),
                                            np.max(abs(anomalous-anomalous.T)))),
            forbidden_blocks=float(max(np.max(abs(anomalous[:2, :2])),
                np.max(abs(anomalous[2:, 2:])), np.max(abs(normal[:2, 2:])))))

    def horizon_widths(self):
        # Leading hydrogenic m=0 absorption in each distinct carrier. This
        # is a resonant-shell width, not a point absorber or full resolvent.
        f, p = self.fields, self.parent
        rp = 1+math.sqrt(1-p.spin*p.spin)
        return np.array([8*rp*p.alpha**3*f.masses[i]**6/self.states[i][0]**3/p.fraction
                         if self.states[i][1] == 0 else 0. for i in self.lower])

    def diagnose(self, result, *, damping=False, horizon_scale=1., anomalous=True,
                 exclude_lower=(), **options):
        if self.size != 12:
            raise ValueError('This stability diagnostic only covers the original angular block')
        op = self.operator(result, **options)
        matrix = op['matrix'].astype(complex)
        if not anomalous:
            matrix[:2, 2:] = 0.
            matrix[2:, :2] = 0.
        if damping:
            matrix[2:, 2:] -= .5j*horizon_scale*np.diag(self.horizon_widths())
        excluded = set(exclude_lower)
        if not excluded.issubset({self.states[i] for i in LOWER}):
            raise ValueError('Only retained lower angular partners can be excluded')
        keep = np.array([0, 1]+[j+2 for j, i in enumerate(LOWER) if self.states[i] not in excluded])
        values, reduced_vectors = eig(matrix[np.ix_(keep, keep)])
        vectors = np.zeros((8, len(keep)), dtype=complex)
        vectors[keep] = reduced_vectors
        index = int(np.argmax(values.imag))
        vector = vectors[:, index]
        norm = float(np.vdot(vector[:2], vector[:2]).real-np.vdot(vector[2:], vector[2:]).real)
        slow = min(self.parent.stability(result['solution'])['frequencies'])
        baseline = 2.3753*self.parent.alpha**6*self.parent.fraction
        row = dict(excitation=float(np.sum(result['solution'][[1, 3]]**2)), damping=damping,
            horizon_scale=horizon_scale, anomalous=anomalous, excluded_lower=sorted(excluded),
            maximum_growth=float(values[index].imag), fastest_frequency=float(values[index].real),
            growth_over_slow_libration=float(values[index].imag/slow),
            growth_over_prescribed_fractional_loss=float(values[index].imag/baseline),
            fastest_weights=(abs(vector)**2).tolist(), fastest_canonical_norm=norm,
            frequencies_real=values.real.tolist(), frequencies_imaginary=values.imag.tolist(),
            hessian_symmetry_error=op['hessian_symmetry_error'], forbidden_blocks=op['forbidden_blocks'],
            eigen_residual=float(np.linalg.norm((matrix@vector-values[index]*vector)[keep])))
        return row

    def finite_evolution(self, result, *, duration, damping=True, horizon_scale=1.,
                         amplitude=1e-6, tolerance=2e-9, samples=1025, step_factor=.5):
        """Follow a seeded angular mode at fixed BH, mass splitting, and basis."""
        if self.size != 12:
            raise ValueError('Use evolve_open for an expanded shell history')
        x = result['solution']
        matrix = self.operator(result)['matrix'].astype(complex)
        widths = horizon_scale*self.horizon_widths() if damping else np.zeros(len(LOWER))
        matrix[2:, 2:] -= .5j*np.diag(widths)
        values, vectors = eig(matrix)
        index = int(np.argmax(values.imag))
        if values[index].imag <= 1e-10:
            raise ValueError('A resolved growing mode is required')
        initial = np.zeros(16, dtype=complex)
        initial[OCCUPIED] = x[:4]
        initial[UPPER] = amplitude*vectors[:2, index]
        initial[LOWER] = amplitude*vectors[2:, index].conj()
        def rhs(t, y):
            z = y[:12]
            gradient = self.energy_gradient(z, x[-1])[1]
            derivative = -1j*(gradient-(x[4]+x[5]*self.invariant)*z)
            derivative[LOWER] -= widths*z[LOWER]/2
            flux = widths*abs(z[LOWER])**2
            energy_flux = np.sum(widths*(z[LOWER].conj()*gradient[LOWER]).real)
            return np.r_[derivative, np.sum(flux[:3]), np.sum(flux[3:]),
                         self.invariant[LOWER]@flux, energy_flux]
        times = np.linspace(0., duration, samples)
        solved = solve_ivp(rhs, (0., duration), initial, method='DOP853', t_eval=times,
            rtol=tolerance, atol=1e-13, max_step=step_factor/max(abs(values)))
        if not solved.success:
            raise ArithmeticError(solved.message)
        population = abs(solved.y[:12])**2
        energy = np.array([self.energy_gradient(z, x[-1])[0] for z in solved.y[:12].T])
        number = np.sum(population, axis=0)
        balance = number+np.sum(solved.y[12:14].real, axis=0)
        invariant = self.invariant@population+solved.y[14].real
        angular = self.magnetic@population
        energy_balance = energy+solved.y[15].real
        radial = np.sum(population[[1, 7]], axis=0)
        upper = np.sum(population[UPPER], axis=0)
        # A stationary radial center has a constant phase of this conversion
        # monomial. Its winding is reported only while every factor is present.
        monomial = solved.y[0]**2*solved.y[6].conj()*solved.y[7].conj()
        phase = np.unwrap(np.angle(monomial))
        return dict(duration=duration, damping=damping, horizon_scale=horizon_scale,
            amplitude=amplitude, tolerance=tolerance, step_factor=step_factor,
            samples=samples, evaluations=solved.nfev,
            initial_growth=float(values[index].imag), initial_radial=float(radial[0]),
            final_radial=float(radial[-1]), minimum_radial=float(min(radial)),
            maximum_radial=float(max(radial)), final_upper=float(upper[-1]),
            maximum_upper=float(max(upper)), final_number=float(number[-1]),
            final_absorbed=solved.y[12:14, -1].real.tolist(),
            net_conversion_to_B=float(np.sum(population[6:, -1])+solved.y[13, -1].real
                                      -np.sum(population[6:, 0])),
            maximum_number_balance_error=float(max(abs(balance-balance[0]))),
            maximum_invariant_balance_error=float(max(abs(invariant-invariant[0]))),
            maximum_angular_error=float(max(abs(angular-angular[0]))),
            maximum_energy_balance_error=float(max(abs(energy_balance-energy_balance[0]))),
            phase_winding=float((phase[-1]-phase[0])/(2*math.pi)),
            minimum_conversion_monomial=float(min(abs(monomial))),
            history=dict(time=times.tolist(), population=population.T.tolist(),
                absorbed=solved.y[12:14].real.T.tolist(), phase=phase.tolist()))

    def growth_check(self, result, *, damping=False, folds=3., amplitude=1e-8, tolerance=2e-10):
        if self.size != 12:
            raise ValueError('This growth check only covers the original angular block')
        x = result['solution']
        op = self.operator(result)['matrix'].astype(complex)
        widths = self.horizon_widths() if damping else np.zeros(len(LOWER))
        op[2:, 2:] -= .5j*np.diag(widths)
        values, vectors = eig(op)
        index = int(np.argmax(values.imag))
        frequency, vector = values[index], vectors[:, index]
        if frequency.imag <= 1e-10:
            raise ValueError('A resolved growing mode is required')
        initial = np.zeros(12, dtype=complex)
        initial[OCCUPIED] = x[:4]
        initial[UPPER] = amplitude*vector[:2]
        initial[LOWER] = amplitude*vector[2:].conj()
        def rhs(t, z):
            gradient = self.energy_gradient(z, x[-1])[1]
            derivative = -1j*(gradient-(x[4]+x[5]*self.invariant)*z)
            derivative[LOWER] -= widths*z[LOWER]/2
            return derivative
        times = np.linspace(0., folds/frequency.imag, 129)
        solved = solve_ivp(rhs, (0., times[-1]), initial, method='DOP853', t_eval=times,
            rtol=tolerance, atol=amplitude*tolerance/50, max_step=.2/max(abs(values)))
        if not solved.success:
            raise ArithmeticError(solved.message)
        measured = np.r_[solved.y[UPPER], solved.y[LOWER].conj()]
        expected = amplitude*vector[:, None]*np.exp(-1j*frequency*times)
        errors = np.linalg.norm(measured-expected, axis=0)/np.linalg.norm(expected, axis=0)
        return dict(damping=damping, excitation=float(np.sum(x[[1, 3]]**2)),
            amplitude=amplitude, folds=folds, tolerance=tolerance, duration=float(times[-1]),
            expected_growth=float(frequency.imag), maximum_relative_error=float(max(errors)),
            final_amplification=float(np.linalg.norm(measured[:, -1])/amplitude),
            evaluations=solved.nfev,
            maximum_angular_error=float(np.max(abs(self.magnetic@abs(solved.y)**2
                                                   -self.magnetic@abs(initial)**2))))
