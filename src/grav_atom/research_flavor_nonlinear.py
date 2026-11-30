"""Secular four-orbital model of gravity-mediated scalar conversion.

The orbitals are hydrogenic 211 and 311 for each actual mass. Ordinary
gravity preserves radial action; the fast GR vertex preserves Q-N_B/2.
Continuum amplitudes retain interference between both density sources.
This local conservative branch calculation is not a formation history.
"""
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import null_space
from scipy.optimize import root
from .research_cloud_scattering import Field, contraction, continuum_projection, coulomb_waves
from .research_competing_levels import hydrogen_polynomial
from .research_two_species import CircularFields
RADIAL = np.array([0., 1., 0., 1.])
INVARIANT = np.array([0., 1., -.5, .5])


class FourOrbitals:
    def __init__(self, background, alpha, fraction, ratio, beta=.5, *, fine=False, spin=0.):
        if not 0 < alpha < .2 or not 0 < fraction <= .1 or not .98 < ratio <= 1.:
            raise ValueError('Require weak binding, a dilute cloud and nearby masses')
        if not 0 < beta < 1:
            raise ValueError('Both initial ground orbitals must be occupied')
        if not 0 <= spin < 1:
            raise ValueError('Require a nonnegative subextremal BH spin')
        self.background = background
        self.alpha, self.fraction, self.ratio, self.beta = alpha, fraction, ratio, beta
        self.fine, self.spin = fine, spin
        self.masses = np.array([1., ratio])
        grid = background.grid
        self.fields, waves = [], []
        for q in self.masses:
            fields, spatial = [], []
            for n in (2, 3):
                x = q*q*grid.r
                polynomial = hydrogen_polynomial((n, 1, 1))
                radial = q**3*np.exp(-x/n)*sum(float(c)*x**p for p, c in polynomial.items())
                derivative = q**5*np.exp(-x/n)*sum(
                    float(c)*(p*x**(p-1)-x**p/n) for p, c in polynomial.items())
                fields.append(Field(1, {1: radial}, {1: derivative}))
                spatial.append(np.outer(radial, background.angular[1]))
            self.fields.append(fields)
            waves.append(spatial)
        self.waves = np.asarray(waves)
        pairs = [(a, i, j) for a in range(2) for i in range(2) for j in range(2)]
        weights = grid.w*grid.r**2
        self.kernel = np.zeros((8, 8))
        for difference in (-1, 0, 1):
            slots = [k for k, (_, i, j) in enumerate(pairs) if j-i == difference]
            for rank, zonal in background.zonal.items():
                density = np.array([self.masses[a]*(self.waves[a, i]*self.waves[a, j])
                    @(background.polar_weights*zonal) for a, i, j in np.array(pairs)[slots]]).T
                block = 4*math.pi/(2*rank+1)*density.T@(weights[:, None]*grid.potential(density, rank))
                self.kernel[np.ix_(slots, slots)] += (block+block.T)/2
        factor = 3*math.pi/4
        self.contact = np.array([[factor*np.sum(background.weights*u**4),
                                 factor*np.sum(background.weights*u*u*v*v),
                                 factor*np.sum(background.weights*v**4)] for u, v in self.waves])
        a0, a1, b0, b1 = self.waves.reshape(4, *self.waves.shape[2:])
        self.conversion = 2*factor*np.array([np.sum(background.weights*a0*a0*b0*b1),
                                           np.sum(background.weights*a0*a1*b1*b1)])
        self.bare = np.array([0., 0., 0., (ratio**3-1)*5/72/fraction])
        if fine:
            spectral = CircularFields(((2, 1, 1), (3, 1, 1))*2, (0, 0, 1, 1), ratio, grid.order)
            energies = spectral.levels(alpha, spin)
            self.bare[-1] = (energies[3]-energies[2]-energies[1]+energies[0])/fraction
        initial = np.array([math.sqrt(1-beta), 0., math.sqrt(beta), 0.])
        ground_gradient = self.ordinary(initial)[1].real
        lam = ground_gradient[0]/initial[0]
        nu = -2*(ground_gradient[2]/initial[2]-lam)
        matrix = np.zeros((2, 2))
        for j, slot in enumerate((1, 3)):
            probe = initial.copy()
            probe[slot] = 1e-6
            matrix[:, j] = self.ordinary(probe)[1][[1, 3]].real/1e-6
        matrix += np.diag(self.bare[[1, 3]]-lam-nu*INVARIANT[[1, 3]])
        frequencies, modes = np.linalg.eigh(matrix)
        self.reference = float(frequencies[-1])
        self.initial_radial_matrix = matrix-self.reference*np.eye(2)
        self.initial_composition = modes[:, -1]
        self.branch_separation = float(frequencies[-1]-frequencies[0])

    def ordinary(self, z):
        z = np.asarray(z, dtype=complex).reshape(2, 2)
        density = (z.conj()[:, :, None]*z[:, None, :]).ravel()
        potential = self.kernel@density
        energy = -.5*float(np.vdot(density, potential).real)
        gradient = -np.einsum('aji,aj->ai', potential.reshape(2, 2, 2), z)
        return energy, gradient.ravel()

    def fast(self, z, *, conversion=True):
        z = np.asarray(z, dtype=complex)
        p = abs(z)**2
        energy, gradient = 0., np.zeros(4, dtype=complex)
        for a, (c0, c01, c1) in enumerate(self.contact):
            i, j = 2*a, 2*a+1
            energy -= c0*p[i]**2+4*c01*p[i]*p[j]+c1*p[j]**2
            gradient[i] -= (2*c0*p[i]+4*c01*p[j])*z[i]
            gradient[j] -= (2*c1*p[j]+4*c01*p[i])*z[j]
        if conversion:
            a0, a1, b0, b1 = z
            k0, k1 = self.conversion
            energy -= 2*(k0*a0*a0*b0.conjugate()*b1.conjugate()
                         +k1*a0*a1*b1.conjugate()**2).real
            gradient -= np.array([
                2*k0*a0.conjugate()*b0*b1+k1*a1.conjugate()*b1*b1,
                k1*a0.conjugate()*b1*b1,
                k0*a0*a0*b1.conjugate(),
                k0*a0*a0*b0.conjugate()+2*k1*a0*a1*b1.conjugate()])
        return float(energy), gradient

    def energy_gradient(self, z, detuning, *, fast=True):
        """Hamiltonian per initial population squared; time is f*E_B*t.

        Detuning is relative to the initial ordinary composition frequency.
        """
        ordinary, gradient = self.ordinary(z)
        linear = self.bare+(detuning-self.reference)*RADIAL
        energy = ordinary+float(linear@abs(z)**2)
        gradient += linear*z
        if fast:
            contact, force = self.fast(z)
            energy += self.alpha**2*contact
            gradient += self.alpha**2*force
        return energy, gradient

    def dark_guess(self, excitation, sign=-1):
        """Equal-orbital orthogonal field vectors at fixed N=1 and Q-N_B/2."""
        q, beta = excitation, self.beta
        x = (1-q)*(1-beta-3*q)/(1-2*q)
        populations = np.array([x, 1-beta-2*q-x, 1-q-x, x+3*q+beta-1])
        if np.min(populations) < -1e-14 or sign not in (-1, 1):
            raise ValueError('Excitation outside the orthogonal branch')
        z = np.sqrt(np.maximum(populations, 0.))
        z[1] *= -sign
        z[3] *= sign
        return z

    def branch(self, excitation, *, previous=None, sign=-1, number=1., invariant=None):
        if invariant is None:
            invariant = -self.beta/2
        if excitation <= 0 or number <= excitation:
            raise ValueError('Require an interior excited population')
        if previous is None:
            z = self.dark_guess(excitation, sign)
            detuning = 0.
            gradient = self.energy_gradient(z, detuning)[1].real
            multipliers = np.linalg.lstsq(np.array([z, INVARIANT*z]).T, gradient, rcond=None)[0]
            initial = np.r_[z, multipliers, detuning]
        else:
            initial = np.asarray(previous, dtype=float).copy()
        def equations(x):
            z, lam, nu, detuning = x[:4], x[4], x[5], x[6]
            gradient = self.energy_gradient(z, detuning)[1].real
            return np.r_[gradient-(lam+nu*INVARIANT)*z,
                         sum(z*z)-number, INVARIANT@(z*z)-invariant,
                         RADIAL@(z*z)-excitation]
        solved = root(equations, initial, tol=2e-11)
        residual = float(np.max(abs(equations(solved.x))))
        if residual > 2e-10:
            raise ArithmeticError(f'Nonlinear branch failed: {solved.message}; residual={residual}')
        return dict(solution=solved.x, residual=residual, evaluations=solved.nfev)

    def reduced_generator(self, solution, step=1e-5):
        z, lam, nu, detuning = solution[:4], solution[4], solution[5], solution[6]
        real, imaginary = np.zeros((4, 4)), np.zeros((4, 4))
        for i in range(4):
            displacement = np.eye(4)[i]*step
            real[:, i] = (self.energy_gradient(z+displacement, detuning)[1]
                          -self.energy_gradient(z-displacement, detuning)[1]).real/(2*step)
            imaginary[:, i] = self.energy_gradient(z+1j*displacement, detuning)[1].imag/step
        real -= np.diag(lam+nu*INVARIANT)
        imaginary -= np.diag(lam+nu*INVARIANT)
        tangent = null_space(np.array([z, INVARIANT*z]))
        real, imaginary = tangent.T@real@tangent, tangent.T@imaginary@tangent
        generator = np.block([[np.zeros((2, 2)), imaginary], [-real, np.zeros((2, 2))]])
        return generator, tangent, real, imaginary

    def stability(self, solution, step=1e-5):
        generator, _, real, imaginary = self.reduced_generator(solution, step)
        values = np.linalg.eigvals(generator)
        return dict(maximum_growth=float(np.max(values.real)),
            frequencies=sorted(float(v.imag) for v in values if v.imag > 0),
            real_hessian_eigenvalues=np.linalg.eigvalsh(real).tolist(),
            imaginary_hessian_eigenvalues=np.linalg.eigvalsh(imaginary).tolist(), step=step)

    def oscillation_check(self, result, *, amplitude=2e-6, tolerance=2e-10, step_scale=.3):
        """Direct conservative evolution for one slow libration near a center."""
        solution = result['solution']
        z, lam, nu, detuning = solution[:4], solution[4], solution[5], solution[6]
        generator, tangent, _, _ = self.reduced_generator(solution, step=3e-6)
        values, vectors = np.linalg.eig(generator)
        positive = np.flatnonzero(values.imag > 0)
        index = positive[np.argmin(values[positive].imag)]
        frequency = values[index].imag
        vector = vectors[:, index]/np.linalg.norm(vectors[:, index].real)
        displacement = tangent@vector.real[:2]+1j*(tangent@vector.real[2:])
        initial = z.astype(complex)+amplitude*displacement
        initial_energy = self.energy_gradient(initial, detuning)[0]
        initial_number, initial_invariant = sum(abs(initial)**2), INVARIANT@abs(initial)**2
        def rhs(t, wave):
            gradient = self.energy_gradient(wave, detuning)[1]
            return -1j*(gradient-(lam+nu*INVARIANT)*wave)
        times = np.linspace(0., 2*math.pi/frequency, 257)
        solved = solve_ivp(rhs, (times[0], times[-1]), initial, method='DOP853',
            t_eval=times, rtol=tolerance, atol=tolerance*amplitude/100,
            max_step=step_scale/max(abs(values)))
        if not solved.success:
            raise ArithmeticError(solved.message)
        measured = np.r_[tangent.T@(solved.y.real-z[:, None]), tangent.T@solved.y.imag]
        expected = amplitude*(vector[:, None]*np.exp(1j*frequency*times)).real
        return dict(frequency=float(frequency), period=float(times[-1]), amplitude=amplitude,
            tolerance=tolerance, step_scale=step_scale, evaluations=solved.nfev,
            relative_linearized_error=float(np.max(np.linalg.norm(measured-expected, axis=0))/amplitude),
            maximum_number_error=float(np.max(abs(np.sum(abs(solved.y)**2, axis=0)-initial_number))),
            maximum_invariant_error=float(np.max(abs(INVARIANT@abs(solved.y)**2-initial_invariant))),
            maximum_energy_error=float(max(abs(self.energy_gradient(w, detuning)[0]-initial_energy)
                                            for w in solved.y.T)))

    def branch_derivatives(self, solution, step=1e-5):
        """Implicit derivatives of detuning with respect to N, K, and Q."""
        z, lam, nu, detuning = solution[:4], solution[4], solution[5], solution[6]
        jacobian = np.zeros((7, 7))
        for i in range(4):
            displacement = np.eye(4)[i]*step
            jacobian[:4, i] = (self.energy_gradient(z+displacement, detuning)[1]
                               -self.energy_gradient(z-displacement, detuning)[1]).real/(2*step)
        jacobian[:4, :4] -= np.diag(lam+nu*INVARIANT)
        jacobian[:4, 4] = -z
        jacobian[:4, 5] = -INVARIANT*z
        jacobian[:4, 6] = RADIAL*z
        jacobian[4:, :4] = 2*np.array([z, INVARIANT*z, RADIAL*z])
        forcing = np.zeros((7, 3))
        forcing[4:, :] = np.eye(3)
        return np.linalg.solve(jacobian, forcing)[-1]

    def adiabatic_loss_drift(self, result, groups):
        """Local drift of an assumed locked center under escape alone.

        Fixed BH and fixed bare detuning. This is a conditional adiabatic
        projection, not evidence of capture or of dissipative attraction.
        """
        solution = result['solution']
        z = solution[:4]
        derivatives = self.branch_derivatives(solution)
        loss = self.loss(z, groups)
        dp = 2*self.fraction*z*loss['drift'].real
        dn, dk, direct_dq = float(sum(dp)), float(INVARIANT@dp), float(RADIAL@dp)
        dq = -(derivatives[0]*dn+derivatives[1]*dk)/derivatives[2]
        return dict(detuning_derivatives_N_K_Q=derivatives.tolist(),
            number_rate=dn, invariant_rate=dk, direct_radial_rate=direct_dq,
            locked_radial_rate=float(dq), required_conversion_rate=float(dq-direct_dq),
            radial_change_per_escaped_particle=float(-dq/dn),
            B_change_per_escaped_particle=float(-(2*dq-2*dk)/dn))

    def outgoing_coefficients(self, *, tolerance=2e-11):
        """Bare Coulomb escape at the common Bohr gap, with actual masses.

        This omits the cloud's frequency and outgoing potential corrections.
        They are resolved in the independent small-amplitude EI calculation.
        """
        groups = {}
        grid = self.background.grid
        for a, qa in enumerate(self.masses):
            energy = qa**3/72
            waves = coulomb_waves(grid, (1, 3), qa*energy, qa**2, tolerance=tolerance)
            for b, qb in enumerate(self.masses):
                source = contraction(grid, self.fields[b][1], self.fields[a][1], self.fields[b][0], (1, 3))
                amplitudes = continuum_projection(grid, source, waves)
                for ell, amplitude in amplitudes.items():
                    coefficient = math.sqrt(2*math.pi*qa)*qa*qb*amplitude.real
                    if abs(amplitude.imag) > 1e-12:
                        raise ArithmeticError('Bare real-axis overlap acquired an imaginary part')
                    groups.setdefault((a, ell), []).append((2*a+1, 2*b+1, 2*b, coefficient))
        return groups

    @staticmethod
    def loss(z, groups):
        """Amplitude reaction from coherent outgoing channels, without f.

        In units f*E_B*t, multiply this drift and its flux by f.
        The bare source removes two radial quanta per escaped particle.
        """
        z = np.asarray(z, dtype=complex)
        drift = np.zeros(4, dtype=complex)
        species_flux = np.zeros(2)
        for (species, _), terms in groups.items():
            amplitude = 0j
            derivative, conjugate = np.zeros(4, dtype=complex), np.zeros(4, dtype=complex)
            for i, j, f, coefficient in terms:
                amplitude += coefficient*z[i]*z[j]*z[f].conjugate()
                derivative[i] += coefficient*z[j]*z[f].conjugate()
                derivative[j] += coefficient*z[i]*z[f].conjugate()
                conjugate[f] += coefficient*z[i]*z[j]
            drift += .5*(amplitude.conjugate()*conjugate-amplitude*derivative.conjugate())
            species_flux[species] += abs(amplitude)**2
        return dict(drift=drift, flux=float(sum(species_flux)), species_flux=species_flux)

    def branch_summary(self, result, groups=None):
        x = result['solution']
        z, detuning = x[:4], x[-1]
        q = float(RADIAL@(z*z))
        ground, excited = z[[0, 2]], z[[1, 3]]
        k0, k1 = self.conversion
        capacity = 2*self.alpha**2*(abs(k0*z[0]**2*z[2]*z[3])
                                   +abs(k1*z[0]*z[1]*z[3]**2))
        row = dict(excitation=q, detuning=float(detuning), populations=(z*z).tolist(),
            amplitudes=z.tolist(), stationary_residual=result['residual'],
            species_overlap=float(ground@excited), stability=self.stability(x),
            radial_drive_bound=float(capacity))
        if groups is not None:
            loss = self.loss(z, groups)
            dp = 2*z*loss['drift'].real
            row['escape'] = dict(flux=loss['flux'], species_flux=loss['species_flux'].tolist(),
                number_balance_error=float(sum(dp)+loss['flux']),
                radial_balance_error=float(RADIAL@dp+2*loss['flux']),
                excitation_loss_over_drive_bound=float(2*self.fraction*loss['flux']/capacity),
                escape_over_prescribed_loss=float(loss['flux']/(2.3753*self.alpha**6)))
        return row
