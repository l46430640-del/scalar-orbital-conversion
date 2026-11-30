"""Gravitational 211_h + 211_l <-> 322_h + 100_l conversion.

Lengths and binding energies use the heavy species' a_B and E_B. All actions
are p=mu_h*N/M, including those of the light species. Its mass ratio is r.
The projected Hamiltonian keeps direct gravity, same-species exchange,
central recoil, and the one resonant interspecies quartet. It has no local
scalar coupling. This module describes a short conversion window, not formation.
"""
import math
import numpy as np
from boson_ep.models import State
from boson_ep.spectrum import detweiler_coefficient, horizon_omega_M
from .research_collective_mode import RadialGrid, angular
from .research_competing_levels import hydrogen_polynomial
RESONANT_RATIO = (5/27)**(1/3)


class CircularFields:
    """Hydrogenic levels of two independently conserved scalar fields.

    The original circular-level interface also accepts radial excitations.
    """

    def __init__(self, states, species, ratio=RESONANT_RATIO, order=40):
        if not .3 < ratio < 1.02:
            raise ValueError('Hydrogenic field basis requires .3 < mu_l/mu_h < 1.02')
        if len(states) != len(species) or any(s not in (0, 1) for s in species):
            raise ValueError('Require a binary species label for each radial level')
        self.states, self.species = tuple(states), tuple(species)
        self.ratio = ratio
        self.grid = grid = RadialGrid(order)
        self.masses = np.array([1. if s == 0 else ratio for s in species])
        self.bohr = np.array([-mass**3/(2*n*n) for (n, _, _), mass in zip(states, self.masses)])
        self.radials, self.derivatives = [], []
        for state, mass in zip(states, self.masses):
            n = state[0]
            radius = mass**2*grid.r
            polynomial = hydrogen_polynomial(state)
            power = sum(float(value)*radius**p for p, value in polynomial.items())
            derivative = sum(p*float(value)*radius**(p-1)
                             for p, value in polynomial.items() if p)
            radial = mass**3*power*np.exp(-radius/n)
            self.radials.append(radial)
            self.derivatives.append(mass**5*(derivative-power/n)*np.exp(-radius/n))
        self.radials, self.derivatives = map(np.array, (self.radials, self.derivatives))
        self.weights = grid.w*grid.r**2
        self.interactions = self.diagonal_interactions()

    def momentum(self, i, j):
        """Cartesian <i|-i grad|j> from radial derivatives, in 1/a_B units."""
        _, li, mi = self.states[i]
        _, lj, mj = self.states[j]
        minus = angular(li, mi, lj, mj, 1, -1)
        plus = angular(li, mi, lj, mj, 1, 1)
        zero = angular(li, mi, lj, mj, 1, 0)
        angles = np.array([math.sqrt(2*math.pi/3)*(minus-plus),
                           1j*math.sqrt(2*math.pi/3)*(minus+plus),
                           math.sqrt(4*math.pi/3)*zero])
        gradient = (self.derivatives[j]
                    +(lj*(lj+1)+2-li*(li+1))/2*self.radials[j]/self.grid.r)
        return -1j*np.dot(self.weights*self.radials[i], gradient)*angles

    def diagonal_interactions(self):
        matrix = np.zeros((len(self.states), len(self.states)))
        for i, (_, li, mi) in enumerate(self.states):
            for j, (_, lj, mj) in enumerate(self.states):
                direct, exchange = 0., 0.
                for rank in range(2*max(li, lj)+1):
                    factor = 4*math.pi/(2*rank+1)
                    a = angular(li, mi, li, mi, rank, 0)
                    b = angular(lj, mj, lj, mj, rank, 0)
                    if a*b:
                        direct += factor*a*b*np.dot(self.weights*self.radials[i]**2,
                            self.grid.potential(self.radials[j]**2, rank))
                    if i != j and self.species[i] == self.species[j]:
                        a = angular(li, mi, lj, mj, rank, mi-mj)
                        if a:
                            density = self.radials[i]*self.radials[j]
                            exchange += factor*a*a*np.dot(self.weights*density,
                                                        self.grid.potential(density, rank))
                recoil = (np.vdot(self.momentum(i, j), self.momentum(i, j)).real
                          if i != j and self.species[i] == self.species[j] else 0.)
                matrix[i, j] = -self.masses[i]*self.masses[j]*(direct+exchange)+recoil
        if np.max(abs(matrix-matrix.T)) > 2e-12:
            raise ArithmeticError('Reciprocity failure in the diagonal gravitational energy')
        return (matrix+matrix.T)/2

    def full_energy(self, amplitudes):
        """Unaveraged two-field energy, for independent quartet checks."""
        z = np.asarray(amplitudes, dtype=complex)
        gravity = 0.
        for rank in range(2*max(s[1] for s in self.states)+1):
            for order in range(-rank, rank+1):
                density = np.zeros(len(self.grid.r), dtype=complex)
                for i, (_, li, mi) in enumerate(self.states):
                    for j, (_, lj, mj) in enumerate(self.states):
                        if self.species[i] != self.species[j]:
                            continue
                        angle = (-1)**order*angular(lj, mj, li, mi, rank, -order)
                        density += (self.masses[i]*angle*z[i]*z[j].conjugate()
                                    *self.radials[i]*self.radials[j])
                gravity -= (2*math.pi/(2*rank+1)
                            *np.vdot(density, self.weights*self.grid.potential(density, rank)).real)
        momentum = sum((z[i].conjugate()*z[j]*self.momentum(i, j)
                        for i in range(len(self.states)) for j in range(len(self.states))
                        if self.species[i] == self.species[j]),
                       np.zeros(3, dtype=complex))
        if np.max(abs(momentum.imag)) > 1e-12:
            raise ArithmeticError('Total momentum must be real')
        return float(self.bohr@abs(z)**2+gravity+.5*np.dot(momentum.real, momentum.real))

    def normal_matrix(self, indices, pump):
        """Quadratic interaction on same-m states, per unit pump action."""
        _, lb, mb = self.states[pump]
        if pump in indices:
            raise ValueError('The normal subspace must exclude the occupied pump')
        if len({self.states[i][2] for i in indices}) != 1:
            raise ValueError('Normal mixing requires a common magnetic number')
        matrix = np.zeros((len(indices), len(indices)))
        for row, i in enumerate(indices):
            _, li, mi = self.states[i]
            for column, j in enumerate(indices):
                _, lj, mj = self.states[j]
                if self.species[i] != self.species[j]:
                    continue
                direct, exchange = 0., 0.
                for rank in range(2*max(li, lj, lb)+1):
                    factor = 4*math.pi/(2*rank+1)
                    angle = (angular(li, mi, lj, mj, rank, 0)
                             *angular(lb, mb, lb, mb, rank, 0))
                    if angle:
                        direct += factor*angle*np.dot(self.weights*self.radials[i]*self.radials[j],
                            self.grid.potential(self.radials[pump]**2, rank))
                    if self.species[i] == self.species[pump]:
                        angle = (angular(li, mi, lb, mb, rank, mi-mb)
                                 *angular(lj, mj, lb, mb, rank, mj-mb))
                        if angle:
                            exchange += factor*angle*np.dot(self.weights*self.radials[i]*self.radials[pump],
                                self.grid.potential(self.radials[j]*self.radials[pump], rank))
                recoil = (np.vdot(self.momentum(j, pump), self.momentum(i, pump)).real
                          if self.species[i] == self.species[pump] else 0.)
                matrix[row, column] = (-self.masses[i]*self.masses[pump]*(direct+exchange)
                                       +recoil)
        return (matrix+matrix.T)/2

    def levels(self, alpha, spin, *, fine=True):
        energies = self.bohr.copy()
        if fine:
            for i, ((n, ell, m), ratio) in enumerate(zip(self.states, self.masses)):
                correction = -1/(8*n**4)+(2*ell-3*n+1)/(n**4*(ell+.5))
                hyper = 2*m/(n**3*ell*(ell+.5)*(ell+1)) if ell else 0.
                energies[i] += ratio**5*alpha**2*correction+ratio**6*alpha**3*spin*hyper
        return energies

    def horizon_rates(self, alpha, spin):
        """Leading signed occupation rates divided by the heavy E_B."""
        rates = []
        rplus = 1+math.sqrt(1-spin**2)
        for (n, ell, m), ratio in zip(self.states, self.masses):
            coupling = alpha*ratio
            if ell == 0:
                rates.append(-8*rplus*coupling**6/(alpha**3*n**3))
            else:
                coefficient = detweiler_coefficient(coupling, spin, State(n, ell, m))
                rates.append(4*rplus*coefficient*(m*horizon_omega_M(spin)
                    -coupling*(1-coupling**2/(2*n*n)))*coupling**(4*ell+5)/alpha**3)
        return np.array(rates)
