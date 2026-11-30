"""Bare conservative response of off-shell n=2,3 cubic sources.

Carrier shells -2, -1, 2 and 3 include all allowed multipoles. Optional
dressing at shells 0 and 1 projects out the entire resonant principal
shell. Resonant angular modes must be retained explicitly; scattering
by the cloud potential is not solved.
"""
import math
from functools import lru_cache
import numpy as np
from scipy.sparse import coo_matrix
from scipy.special import gammaln, lpmv
from .research_cloud_scattering import Field, contraction, coulomb_waves, regular_origin_integral
from .research_collective_mode import make_sector


def off_shell_sources(model, *, retained_response=False):
    """Radial coefficients of each z_i z_j z_k* source, before propagation."""
    f = model.fields
    species = np.asarray(f.species)
    fields = [Field(m, {ell: f.radials[i]}, {ell: f.derivatives[i]})
              for i, (_, ell, m) in enumerate(model.states)]
    groups = {}
    def add(a, shell, magnetic, ell, i, j, k, source, kind):
        if np.max(abs(np.asarray(source).imag)) > 1e-12:
            raise ArithmeticError('Real profiles gave a complex radial source')
        if not np.any(source):
            return
        key = (a, shell, magnetic, ell)
        slot = min(i, j), max(i, j), k
        groups.setdefault(key, {}).setdefault(slot, np.zeros((3, len(f.grid.r))))[kind] += source.real
    for j in range(model.size):
        a, qa = species[j], f.masses[j]
        for i in range(model.size):
            b, qb = species[i], f.masses[i]
            for k in np.flatnonzero(species == b):
                shell = int(model.shell[i]+model.shell[j]-model.shell[k])
                if shell not in ((-1, 0, 1, 2) if retained_response else (-1, 2)):
                    continue
                magnetic = model.magnetic[i]+model.magnetic[j]-model.magnetic[k]
                maximum = sum(model.states[v][1] for v in (i, j, k))
                ls = tuple(ell for ell in range(abs(magnetic), maximum+1)
                           if (ell-maximum) % 2 == 0)
                source = contraction(f.grid, fields[i], fields[j], fields[k], ls, mass_product=qa*qb)
                for ell, value in source.items():
                    add(a, shell, magnetic, ell, i, j, k, value, 0)
    for i in range(model.size):
        for j in range(i, model.size):
            if species[i] != species[j]:
                continue
            for k in range(model.size):
                a = species[k]
                shell = int(model.shell[i]+model.shell[j]-model.shell[k]+a-species[i])
                if shell not in (range(-2, 4) if retained_response else (-2, -1, 2, 3)):
                    continue
                magnetic = model.magnetic[i]+model.magnetic[j]-model.magnetic[k]
                maximum = sum(model.states[v][1] for v in (i, j, k))
                for ell in range(abs(magnetic), maximum+1):
                    if (ell-maximum) % 2:
                        continue
                    angle = math.sqrt((2*ell+1)/(4*math.pi)*math.exp(
                        gammaln(ell-magnetic+1)-gammaln(ell+magnetic+1)))
                    harmonic = angle*lpmv(magnetic, ell, model.polar)
                    products = model.waves[i]*model.waves[j]*model.waves[k]
                    source = (-3*math.pi/2)*(1 if i == j else 2)*(
                        products@(model.polar_weights*harmonic))
                    add(a, shell, magnetic, ell, i, j, k, source, 1 if a == species[i] else 2)
    return groups


@lru_cache(maxsize=32)
def _closed_basis(grid, ell, size, decay):
    sector = make_sector(grid, 0, (ell,), size, decay)
    functions = sector.functions[ell]
    potential = functions.T@((grid.w*grid.r)[:, None]*functions)
    return functions, sector.h0, potential


def closed_response(grid, source, ell, energy, mass=1., *, size=28, decay=.5, exclude_n=None):
    """Regular, decaying Coulomb resolvent in the existing Laguerre basis."""
    if energy >= 0 or mass <= 0:
        raise ValueError('Require negative energy and positive constituent mass')
    k = math.sqrt(-2*mass*energy)
    nu = mass*mass/k
    if nu >= ell+1-1e-4 and abs(nu-round(nu)) < 1e-4 and round(nu) != exclude_n:
        raise ValueError('A bound pole cannot be eliminated with this resolvent')
    scalar = np.ndim(source) == 1
    s = np.asarray(source)[:, None] if scalar else np.asarray(source)
    functions, h0, potential = _closed_basis(grid, ell, size, decay)
    h = h0/mass+(1/mass-mass)*potential
    projected = functions.T@((grid.w*grid.r**2)[:, None]*s)
    if exclude_n is not None and ell < exclude_n:
        values, vectors = np.linalg.eigh(h)
        pole = int(np.argmin(abs(values+mass**3/(2*exclude_n**2))))
        if abs(values[pole]+mass**3/(2*exclude_n**2)) > 1e-8:
            raise ArithmeticError('The excluded Coulomb pole is not resolved')
        keep = np.arange(size) != pole
        coefficients = vectors[:, keep]@((vectors[:, keep].T@projected)/(energy-values[keep, None]))
    else:
        coefficients = np.linalg.solve(energy*np.eye(size)-h, projected)
    response = functions@coefficients
    if not np.isfinite(response).all():
        raise ArithmeticError('Nonfinite closed Coulomb response')
    return response[:, 0] if scalar else response


def open_response(grid, source, ell, energy, mass=1., *, waves=None):
    """Vectorized outgoing response with the constituent-mass normalization."""
    if waves is None:
        waves = coulomb_waves(grid, (ell,), mass*energy, mass*mass, outgoing=True)
    f, o = waves[ell]['regular'], waves[ell]['outgoing']
    scalar = np.ndim(source) == 1
    s = np.asarray(source)[:, None] if scalar else np.asarray(source)
    integrand = (f*grid.r)[:, None]*s
    below = grid.cumulative(integrand)[0]
    below[:grid.order] = (2*grid.half[0]*regular_origin_integral(grid.order, 2*ell+1)
                         @integrand[:grid.order])
    above = grid.cumulative((o*grid.r)[:, None]*s)[1]
    response = -2*mass/math.sqrt(2*mass*energy)*(
        o[:, None]*below+f[:, None]*above)/grid.r[:, None]
    return response[:, 0] if scalar else response


class ShellDispersion:
    @property
    def matrix(self):
        return self._matrix

    @matrix.setter
    def matrix(self, value):
        # Avoid recasting all real sparse coefficients at every complex matvec.
        self._matrix = value.astype(complex).tocsr()
        self._factor = self._factor_transpose = None
        self.compression = None

    def __init__(self, model, center, *, frequency='center', open_scale=1., closed_scale=1.,
                 tolerance=2e-11, closed_size=28, closed_decay=.5, retained_response=False,
                 compression_tolerance=None, open_energy_scale=1.):
        if frequency not in ('center', 'bohr') or min(open_scale, closed_scale) < 0:
            raise ValueError('Require supported carriers and nonnegative response scales')
        if not np.isfinite(open_energy_scale) or open_energy_scale <= 0:
            raise ValueError('Require a finite positive open-channel energy scale')
        self.model = model
        self.frequency = frequency
        self.scales = dict(open=open_scale, closed=closed_scale)
        self.configuration = dict(frequency=frequency, open_scale=open_scale, closed_scale=closed_scale,
            tolerance=tolerance, closed_size=closed_size, closed_decay=closed_decay,
            retained_response=retained_response, open_energy_scale=open_energy_scale)
        if compression_tolerance is not None:
            if not 0 < compression_tolerance < 1e-6:
                raise ValueError('Require a small positive source compression tolerance')
            self.configuration['compression_tolerance'] = compression_tolerance
        self.sources = groups = off_shell_sources(model, retained_response=retained_response)
        self.slots = sorted({slot for group in groups.values() for slot in group})
        self.i, self.j, self.k = np.array(self.slots).T
        slot_map = {slot: index for index, slot in enumerate(self.slots)}
        n = len(self.slots)
        grid, p = model.fields.grid, model.parent
        weights = grid.w*grid.r**2
        entries = {name: [[], [], []] for name in (
            'open', 'closed', 'closed_monopole', 'closed_other', 'retained', 'flux', 'closed_norm')}
        self.groups, self.energies = [], {}
        factor_rows, factor_cols, factor_values, signs = [], [], [], []
        error_rows = np.zeros(3*n)
        waves = {}
        for key, group in sorted(groups.items()):
            a, shell, magnetic, ell = key
            qa = (1., p.ratio)[a]
            x = center['solution']
            energy = (model.levels[0]+a*model.deficit/p.alpha**2+p.fraction*x[4]
                +p.fraction*(model.carrier_K+x[5])*(shell-a/2))
            if frequency == 'bohr':
                energy = qa**3*(-1/8+shell*5/72)
            if shell > 1:
                energy *= open_energy_scale
            self.energies[a, shell] = energy
            columns, indices = [], []
            for slot, sources in sorted(group.items()):
                for kind, source in enumerate(sources):
                    if np.any(source):
                        columns.append(source)
                        indices.append(kind*n+slot_map[slot])
            sources = np.array(columns).T
            if shell > 1:
                wave_key = a, shell, ell
                if wave_key not in waves:
                    waves[wave_key] = coulomb_waves(grid, (ell,), qa*energy, qa*qa,
                                                   outgoing=True, tolerance=tolerance)
                response = open_response(grid, sources, ell, energy, qa, waves=waves[wave_key])
                kind = 'open'
                wronskian_error = waves[wave_key][ell]['wronskian_relative_error']
            else:
                response = closed_response(grid, sources, ell, energy, qa,
                    size=closed_size, decay=closed_decay, exclude_n=shell+2 if shell in (0, 1) else None)
                kind, wronskian_error = ('retained' if shell in (0, 1) else 'closed'), 0.
            work = sources.T@(weights[:, None]*response)
            asymmetry = float(np.max(abs(work-work.T)))
            self.groups.append(dict(species=int(a), shell=int(shell), magnetic=int(magnetic), ell=int(ell),
                columns=len(indices), maximum_work=float(np.max(abs(work))),
                reciprocity_error=asymmetry, wronskian_error=wronskian_error))
            matrices = {kind: (work.real+work.real.T)/2}
            if compression_tolerance is not None:
                local = matrices[kind]
                eigenvalues, eigenvectors = np.linalg.eigh(local)
                keep = abs(eigenvalues) > compression_tolerance*max(abs(eigenvalues))
                values, vectors = eigenvalues[keep], eigenvectors[:, keep]
                scale = dict(open=open_scale, closed=closed_scale, retained=1.)[kind]
                error_rows[indices] += scale*np.sum(abs(local-(vectors*values)@vectors.T), axis=1)
                factors = np.sqrt(scale*abs(values))[:, None]*vectors.T
                rr, cc = np.meshgrid(np.arange(len(signs), len(signs)+len(values)), indices, indexing='ij')
                factor_rows.extend(rr.ravel())
                factor_cols.extend(cc.ravel())
                factor_values.extend(factors.ravel())
                signs.extend(np.sign(values))
            if kind == 'open':
                matrices['flux'] = -(work.imag+work.imag.T)
            else:
                matrices['closed_norm'] = response.T@(weights[:, None]*response)
                if kind == 'closed':
                    matrices['closed_monopole' if ell == 0 else 'closed_other'] = matrices['closed']
            rows, cols = np.meshgrid(indices, indices, indexing='ij')
            for name, values in matrices.items():
                entries[name][0].extend(rows.ravel())
                entries[name][1].extend(cols.ravel())
                entries[name][2].extend(values.ravel())
        self.matrices = {name: coo_matrix((data, (rows, cols)), shape=(3*n, 3*n)).tocsr()
                         for name, (rows, cols, data) in entries.items()}
        self.matrix = (open_scale*self.matrices['open']+closed_scale*self.matrices['closed']
                       +self.matrices['retained'])
        self.compression = None
        if compression_tolerance is not None:
            self._factor = coo_matrix((np.asarray(factor_values, dtype=complex), (factor_rows, factor_cols)),
                                      shape=(len(signs), 3*n)).tocsr()
            self._factor_transpose = self._factor.T.tocsr()
            self._factor_signs = np.array(signs)
            self.compression = dict(rows=len(signs), nonzeros=self._factor.nnz,
                matrix_nonzeros=self.matrix.nnz, operator_error_bound=float(max(error_rows)))

    def energy_gradient(self, z, mass=1., *, conversion=True):
        """Return D, dD/dz* and partial_M D; the rotating Hamiltonian adds f D.

        Ordinary two-vertex dressing has no explicit BH-mass power: each
        vertex scales as M and its off-shell denominator scales as M^2.
        Fast vertices contribute an additional (alpha*M)^2 per insertion.
        """
        z = np.asarray(z, dtype=complex)
        i, j, k = self.i, self.j, self.k
        monomials = z[i]*z[j]*z[k].conj()
        scales = np.array([1., (self.model.parent.alpha*mass)**2,
                           (self.model.parent.alpha*mass)**2 if conversion else 0.])
        vector = (scales[:, None]*monomials).ravel()
        projected = (self.matrix@vector if self._factor is None else
                     self._factor_transpose@(self._factor_signs*(self._factor@vector)))
        projection = scales@projected.reshape(3, -1)
        gradient = np.zeros(self.model.size, dtype=complex)
        np.add.at(gradient, i, projection*z[j].conj()*z[k])
        np.add.at(gradient, j, projection*z[i].conj()*z[k])
        np.add.at(gradient, k, projection.conj()*z[i]*z[j])
        n = len(self.slots)
        return dict(energy=float(np.vdot(vector, projected).real), gradient=gradient,
            mass_derivative=float(4*np.vdot(vector[n:], projected[n:]).real/mass))

    def diagnostics(self, z, mass=1., *, conversion=True):
        monomials = z[self.i]*z[self.j]*z[self.k].conj()
        fast = (self.model.parent.alpha*mass)**2
        vector = (np.array([1., fast, fast if conversion else 0.])[:, None]*monomials).ravel()
        return {name: float(np.vdot(vector, matrix@vector).real)
                for name, matrix in self.matrices.items()}
