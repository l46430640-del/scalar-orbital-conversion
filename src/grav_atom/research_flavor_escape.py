"""Coherent escape from the retained n=2,3 interspecies shell model.

The bath is a bare Coulomb continuum evaluated at a common frequency for
each secular carrier. Cloud scattering, memory and principal-value shifts
are not included. Frequency diagnostics test this local approximation.
"""
import math
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import gammaln, lpmv
from .research_cloud_scattering import Field, contraction, continuum_projection, coulomb_waves


class CubicChannels:
    """Shared amplitude and flux algebra for resolved three-leg sources."""
    def compile_terms(self, terms):
        self.groups = sorted({key[0] for key in terms})
        self.slots = sorted({key[1] for key in terms})
        group_map, slot_map = ({k: i for i, k in enumerate(keys)} for keys in (self.groups, self.slots))
        self.coefficients = np.zeros((3, len(self.groups), len(self.slots)))
        for (group, slot), value in terms.items():
            self.coefficients[:, group_map[group], slot_map[slot]] += value
        self.ordinary_matrix = csr_matrix(self.coefficients[0])
        self.local_matrices = (csr_matrix(self.coefficients[1]),
                               csr_matrix(self.coefficients[1]+self.coefficients[2]))
        self.i, self.j, self.k = np.array(self.slots).T
        self.species, self.shell, self.magnetic, self.ell = np.array(self.groups).T
        self.invariant = self.shell-self.species/2
        self.reference_energies = np.array([self.energies[a, shell] for a, shell, _, _ in self.groups])

    def matrix(self, mass=1., *, conversion=True, fast=True):
        if not fast:
            return self.ordinary_matrix
        return self.ordinary_matrix+(self.model.parent.alpha*mass)**2*self.local_matrices[int(conversion)]

    def loss(self, z, mass=1., *, conversion=True, fast=True):
        z = np.asarray(z, dtype=complex)
        i, j, k = self.i, self.j, self.k
        matrix = self.matrix(mass, conversion=conversion, fast=fast)
        amplitude = matrix@(z[i]*z[j]*z[k].conj())
        projection = matrix.T@amplitude.conj()
        drift = np.zeros_like(z)
        np.add.at(drift, k, .5*projection*z[i]*z[j])
        np.add.at(drift, i, -.5*projection.conj()*z[j].conj()*z[k])
        np.add.at(drift, j, -.5*projection.conj()*z[i].conj()*z[k])
        fluxes = abs(amplitude)**2
        return dict(drift=drift, amplitude=amplitude, fluxes=fluxes, flux=float(sum(fluxes)),
            species_flux=np.bincount(self.species, weights=fluxes, minlength=2),
            invariant_flux=float(self.invariant@fluxes), angular_flux=float(self.magnetic@fluxes))

    def spectrum(self, z, mass, center, *, conversion=True, fast=True, terms=None):
        """Source frequency moment at the current mass, excluding bath memory."""
        model, p = self.model, self.model.parent
        row = self.loss(z, mass, conversion=conversion, fast=fast)
        terms = model.energy_terms(z, mass, conversion=conversion) if terms is None else terms
        x = center['solution']
        dz = -1j*(terms['gradient']-(x[4]+x[5]*model.invariant)*z)
        i, j, k = self.i, self.j, self.k
        derivative = dz[i]*z[j]*z[k].conj()+z[i]*dz[j]*z[k].conj()+z[i]*z[j]*dz[k].conj()
        da = self.matrix(mass, conversion=conversion, fast=fast)@derivative
        carrier = (model.levels[0]+self.species*model.deficit/p.alpha**2+p.fraction*x[4]
            +p.fraction*(model.carrier_K+x[5])*self.invariant)
        moment = carrier*row['fluxes']-p.fraction*(row['amplitude'].conj()*da).imag
        momenta = np.divide(moment, row['fluxes'], out=np.zeros_like(moment), where=row['fluxes'] > 0)
        mismatch = np.sqrt(np.sum(abs(p.fraction*da+1j*(mass**2*self.reference_energies-carrier)
                                      *row['amplitude'])**2)/row['flux']) if row['flux'] > 0 else 0.
        binding_work = -2*p.fraction*np.vdot(terms['binding_gradient'], row['drift']).real
        changes = 2*(z.conj()*row['drift']).real
        rest_excess = -(np.array(model.fields.masses)@changes
                        +np.array([1., p.ratio])@row['species_flux'])/p.alpha**2
        reference_moment = row['fluxes']@(mass**2*self.reference_energies)
        return dict(mean_energy=float(sum(moment)/row['flux']) if row['flux'] > 0 else 0.,
            mean_relative_shift=float(sum(moment)/reference_moment-1) if reference_moment != 0 else 0.,
            relative_source_bandwidth=float(mismatch/np.min(abs(mass**2*self.reference_energies))),
            energy_moment=float(sum(moment)), work_energy_moment=float(binding_work+rest_excess),
            channel_energies=momenta, channel_fluxes=row['fluxes'])


class ShellEscape(CubicChannels):
    def __init__(self, model, center, *, frequency='center', energy_scale=1.):
        if frequency not in ('center', 'bohr') or not np.isfinite(energy_scale) or energy_scale <= 0:
            raise ValueError('Require a positive continuum energy and a supported carrier')
        self.model, self.frequency, self.energy_scale = model, frequency, energy_scale
        f, p = model.fields, model.parent
        species = np.array(f.species)
        fields = [Field(m, {ell: f.radials[i]}, {ell: f.derivatives[i]})
                  for i, (_, ell, m) in enumerate(model.states)]
        self.energies = {}
        waves = {}
        for a, qa in enumerate((1., p.ratio)):
            for shell in (2, 3):
                x = center['solution']
                energy = (model.levels[0]+a*model.deficit/p.alpha**2+p.fraction*x[4]
                    +p.fraction*(model.carrier_K+x[5])*(shell-a/2))
                if frequency == 'bohr':
                    energy = qa**3*(-1/8+shell*5/72)
                energy *= energy_scale
                self.energies[a, shell] = energy
                waves[a, shell] = coulomb_waves(f.grid, tuple(range(7)), qa*energy, qa*qa)
        terms = {}
        def add(a, shell, magnetic, ell, i, j, k, coefficient, kind):
            if abs(coefficient.imag) > 1e-11:
                raise ArithmeticError('Real profiles produced a complex Coulomb overlap')
            if abs(coefficient.real) < 1e-15:
                return
            key = (a, shell, magnetic, ell), (min(i, j), max(i, j), k)
            terms.setdefault(key, np.zeros(3))[kind] += coefficient.real
        for j in np.flatnonzero(model.shell):
            a, qa = species[j], f.masses[j]
            for i in np.flatnonzero(model.shell):
                b, qb = species[i], f.masses[i]
                for k in np.flatnonzero((model.shell == 0) & (species == b)):
                    magnetic = model.magnetic[i]+model.magnetic[j]-model.magnetic[k]
                    maximum = sum(model.states[v][1] for v in (i, j, k))
                    ls = tuple(ell for ell in range(abs(magnetic), maximum+1)
                               if (ell-maximum) % 2 == 0)
                    source = contraction(f.grid, fields[i], fields[j], fields[k], ls,
                                         mass_product=qa*qb)
                    for ell, value in continuum_projection(f.grid, source, waves[a, 2]).items():
                        add(a, 2, magnetic, ell, i, j, k, math.sqrt(2*math.pi*qa)*value, 0)
        # The same local GR vertex as the bound Hamiltonian. Distinct carrier
        # shells remain separate even when they share species and multipoles.
        for i in range(model.size):
            for j in range(i, model.size):
                if species[j] != species[i]:
                    continue
                for k in range(model.size):
                    a, qa = species[k], f.masses[k]
                    shell = int(model.shell[i]+model.shell[j]-model.shell[k]+a-species[i])
                    if shell < 2:
                        continue
                    magnetic = model.magnetic[i]+model.magnetic[j]-model.magnetic[k]
                    maximum = sum(model.states[v][1] for v in (i, j, k))
                    source = {}
                    for ell in range(abs(magnetic), maximum+1):
                        if (ell-maximum) % 2:
                            continue
                        angle = math.sqrt((2*ell+1)/(4*math.pi)*math.exp(
                            gammaln(ell-magnetic+1)-gammaln(ell+magnetic+1)))
                        harmonic = angle*lpmv(magnetic, ell, model.polar)
                        products = model.waves[i]*model.waves[j]*model.waves[k]
                        source[ell] = (-3*math.pi/2)*(1 if i == j else 2)*(
                            products@(model.polar_weights*harmonic))
                    for ell, value in continuum_projection(f.grid, source, waves[a, shell]).items():
                        add(a, shell, magnetic, ell, i, j, k,
                            math.sqrt(2*math.pi*qa)*value, 1 if a == species[i] else 2)
        self.compile_terms(terms)
