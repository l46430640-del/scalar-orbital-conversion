"""Nonresonant monopole absorption in the interspecies n=2,3 model.

Negative carrier shells -1 and -2 are distinct from the explicit bound
200/300 orbitals. The response is bare Coulomb, with leading horizon loss;
its conservative principal value and cloud-induced propagation are omitted.
"""
import math
import numpy as np
from scipy.special import gamma, hyperu
from .research_cloud_scattering import Field, contraction
from .research_flavor_escape import CubicChannels


class ShellHorizon(CubicChannels):
    def __init__(self, model, center, *, frequency='center', energy_scale=1.):
        if frequency not in ('center', 'bohr') or energy_scale <= 0:
            raise ValueError('Require a supported carrier and positive binding-energy scale')
        self.model, self.frequency, self.energy_scale = model, frequency, energy_scale
        f, p = model.fields, model.parent
        species = np.array(f.species)
        fields = [Field(m, {ell: f.radials[i]}, {ell: f.derivatives[i]})
                  for i, (_, ell, m) in enumerate(model.states)]
        self.energies, kernels = {}, {}
        for a, qa in enumerate((1., p.ratio)):
            for shell in (-2, -1):
                x = center['solution']
                energy = (model.levels[0]+a*model.deficit/p.alpha**2+p.fraction*x[4]
                    +p.fraction*(model.carrier_K+x[5])*(shell-a/2))
                if frequency == 'bohr':
                    energy = qa**3*(-1/8+shell*5/72)
                energy *= energy_scale
                if energy >= 0:
                    raise ValueError('A nonresonant horizon carrier must have negative binding energy')
                kappa = math.sqrt(-2*qa*energy)
                nu = qa*qa/kappa
                if abs(nu-round(nu)) < 1e-4:
                    raise ValueError('A bound pole needs an explicit mode rather than this response')
                radial = 2*kappa*f.grid.r
                whittaker = np.exp(-radial/2)*radial*hyperu(1-nu, 2., radial)
                kernels[a, shell] = -2*qa*gamma(1-nu)*f.grid.w*f.grid.r*whittaker
                self.energies[a, shell] = energy
        terms = {}
        def add(a, shell, i, j, k, coefficient, kind):
            if abs(coefficient.imag) > 1e-11:
                raise ArithmeticError('Real monopole source produced a complex origin response')
            if abs(coefficient.real) < 1e-15:
                return
            key = (a, shell, 0, 0), (min(i, j), max(i, j), k)
            terms.setdefault(key, np.zeros(3))[kind] += coefficient.real
        for j in np.flatnonzero(model.shell == 0):
            a, qa = species[j], f.masses[j]
            for i in np.flatnonzero(model.shell == 0):
                b, qb = species[i], f.masses[i]
                for k in np.flatnonzero((model.shell == 1) & (species == b)):
                    if model.magnetic[i]+model.magnetic[j] != model.magnetic[k]:
                        continue
                    source = contraction(f.grid, fields[i], fields[j], fields[k], (0,), mass_product=qa*qb)[0]
                    add(a, -1, i, j, k, kernels[a, -1]@source, 0)
        for i in range(model.size):
            for j in range(i, model.size):
                if species[i] != species[j]:
                    continue
                for k in range(model.size):
                    a = species[k]
                    shell = int(model.shell[i]+model.shell[j]-model.shell[k]+a-species[i])
                    if shell not in (-2, -1) or model.magnetic[i]+model.magnetic[j] != model.magnetic[k]:
                        continue
                    products = model.waves[i]*model.waves[j]*model.waves[k]
                    source = (-3*math.pi/2)*(1 if i == j else 2)*(
                        products@(model.polar_weights/math.sqrt(4*math.pi)))
                    add(a, shell, i, j, k, kernels[a, shell]@source, 1 if a == species[i] else 2)
        self.compile_terms(terms)

    def matrix(self, mass=1., **options):
        p = self.model.parent
        spin = p.spin/mass**2
        factor = math.sqrt(2*(1+math.sqrt(1-spin*spin))*p.alpha**3*mass**3)
        return factor*super().matrix(mass, **options)
