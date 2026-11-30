"""Compiled arithmetic for the complete twelve-orbital spin-feedback equations.

All coefficients come from the reference model. The default retains the
complete equations. An explicit option truncates only the dispersion
energy at quadratic order in angular amplitudes; no time averaging is used.
Numba is optional and only loaded when this research path is requested.
"""
import numpy as np
from numba import njit
from scipy.sparse import csr_matrix


def sparse(matrix):
    matrix = csr_matrix(matrix)
    if np.any(matrix.data.imag):
        raise ValueError('The compiled source coefficients must be real')
    return (np.ascontiguousarray(matrix.data.real), matrix.indices.astype(np.int64),
            matrix.indptr.astype(np.int64))


@njit(cache=True)
def multiply(matrix, vector):
    data, indices, pointers = matrix
    result = np.zeros(len(pointers)-1, dtype=np.complex128)
    for row in range(len(result)):
        for k in range(pointers[row], pointers[row+1]):
            result[row] += data[k]*vector[indices[k]]
    return result


@njit(cache=True)
def polynomial(x, y, coefficients):
    nx, ny, n = coefficients.shape
    tx, ty = np.ones(nx), np.ones(ny)
    if nx > 1:
        tx[1] = x
    if ny > 1:
        ty[1] = y
    for k in range(2, nx):
        tx[k] = 2*x*tx[k-1]-tx[k-2]
    for k in range(2, ny):
        ty[k] = 2*y*ty[k-1]-ty[k-2]
    result = np.zeros(n)
    for i in range(nx):
        for j in range(ny):
            for k in range(n):
                result[k] += tx[i]*ty[j]*coefficients[i, j, k]
    return result


@njit(cache=True)
def sources(z, mass, alpha, conversion, pack):
    i, j, k, matrix, transpose, species, invariant, magnetic = pack
    n = len(i)
    scale = np.array([1., (alpha*mass)**2, (alpha*mass)**2*conversion])
    vector = np.empty(3*n, dtype=np.complex128)
    for a in range(3):
        for t in range(n):
            vector[a*n+t] = scale[a]*z[i[t]]*z[j[t]]*z[k[t]].conjugate()
    amplitudes = multiply(matrix, vector)
    projected = multiply(transpose, amplitudes.conjugate())
    drift = np.zeros(len(z), dtype=np.complex128)
    for t in range(n):
        v = scale[0]*projected[t]+scale[1]*projected[n+t]+scale[2]*projected[2*n+t]
        drift[k[t]] += .5*v*z[i[t]]*z[j[t]]
        drift[i[t]] -= .5*v.conjugate()*z[j[t]].conjugate()*z[k[t]]
        drift[j[t]] -= .5*v.conjugate()*z[i[t]].conjugate()*z[k[t]]
    flux = np.zeros(4)
    for a in range(len(amplitudes)):
        value = abs(amplitudes[a])**2
        flux[species[a]] += value
        flux[2] += invariant[a]*value
        flux[3] += magnetic[a]*value
    return drift, flux


@njit(cache=True)
def rates(z, mass, angular, conversion, direct_scale, geometry, interaction, poles, escaping, absorbing,
          fixed_hole=False):
    (alpha, fraction, spin0, bohr, fine, hyper, linear, masses, magnetic, invariant,
     ells, prefactors, lower, widths0, pn4, pn6, rotating) = geometry
    (kernel, pair_i, pair_j, multiplicity, contact, same_contact,
     di, dj, dk, factor, transpose, signs) = interaction
    center, half, coefficient, derivative_m, derivative_j, width_coefficient, monopoles, mobility = poles
    x, y = (mass-center[0])/half[0], (angular-center[1])/half[1]
    spin = angular/mass**2
    if abs(x) > 1 or abs(y) > 1 or not 0 <= spin < 1 or direct_scale < 0:
        raise ValueError('Outside the Kerr calibration or allowed horizon parameters')
    correction = polynomial(x, y, coefficient)
    corr_m = polynomial(x, y, derivative_m)
    corr_j = polynomial(x, y, derivative_j)
    widths = polynomial(x, y, width_coefficient)
    size, stride = len(z), len(z)//2
    density = np.empty(2*stride*stride, dtype=np.complex128)
    for a in range(2):
        for i in range(stride):
            for j in range(stride):
                density[a*stride*stride+i*stride+j] = z[a*stride+i].conjugate()*z[a*stride+j]
    potential = multiply(kernel, density)
    ordinary = -.5*np.vdot(density, potential).real
    ordinary_gradient = np.zeros(size, dtype=np.complex128)
    for a in range(2):
        for i in range(stride):
            for j in range(stride):
                ordinary_gradient[a*stride+i] -= potential[a*stride*stride+j*stride+i]*z[a*stride+j]
    pairs = multiplicity*z[pair_i]*z[pair_j]
    potential = multiply(contact if conversion else same_contact, pairs)
    fast = -np.vdot(pairs, potential).real
    fast_gradient = np.zeros(size, dtype=np.complex128)
    for t in range(len(pair_i)):
        i, j = pair_i[t], pair_j[t]
        fast_gradient[i] -= multiplicity[t]*z[j].conjugate()*potential[t]
        fast_gradient[j] -= multiplicity[t]*z[i].conjugate()*potential[t]

    n = len(di)
    scale = np.array([1., (alpha*mass)**2, (alpha*mass)**2*conversion])
    vector = np.empty(3*n, dtype=np.complex128)
    for a in range(3):
        for t in range(n):
            vector[a*n+t] = scale[a]*z[di[t]]*z[dj[t]]*z[dk[t]].conjugate()
    projected = multiply(transpose, signs*multiply(factor, vector))
    disp_m = 4*np.vdot(vector[n:], projected[n:]).real/mass
    disp_gradient = np.zeros(size, dtype=np.complex128)
    for t in range(n):
        v = scale[0]*projected[t]+scale[1]*projected[n+t]+scale[2]*projected[2*n+t]
        i, j, k = di[t], dj[t], dk[t]
        disp_gradient[i] += v*z[j].conjugate()*z[k]
        disp_gradient[j] += v*z[i].conjugate()*z[k]
        disp_gradient[k] += v.conjugate()*z[i]*z[j]

    population = np.abs(z)**2
    levels = mass**2*bohr+mass**4*fine+mass**3*hyper*angular/spin0+correction
    level_m = 2*mass*bohr+4*mass**3*fine+3*mass**2*hyper*angular/spin0+corr_m
    level_j = mass**3*hyper/spin0+corr_j
    difference = ((mass-1)*(mass+1)*bohr+(mass-1)*(mass+1)*(mass*mass+1)*fine
        +(mass-1)*(mass*mass+mass+1)*hyper+mass**3*hyper*(angular/spin0-1)+correction)
    force = mass*ordinary_gradient+alpha**2*mass**3*fast_gradient+fraction*disp_gradient
    n0, n1 = abs(z[0])**2+abs(z[stride])**2, abs(z[1])**2+abs(z[stride+1])**2
    q = z[0].conjugate()*z[1]+z[stride].conjugate()*z[stride+1]
    s = abs(q)**2
    a, b, c, d = pn4
    e, f, g, h, i, j = pn6
    e4 = a*n0*n0+b*n0*n1+c*n1*n1+d*s
    e6 = e*n0**3+f*n0*n0*n1+g*n0*n1*n1+h*n1**3+(i*n0+j*n1)*s
    f4, f6 = alpha**2*mass**3, alpha**2*fraction*mass**2
    d0 = f4*(2*a*n0+b*n1)+f6*(3*e*n0*n0+2*f*n0*n1+g*n1*n1+i*s)
    d1 = f4*(b*n0+2*c*n1)+f6*(f*n0*n0+2*g*n0*n1+3*h*n1*n1+j*s)
    ds = f4*d+f6*(i*n0+j*n1)
    for offset in (0, stride):
        force[offset] += d0*z[offset]+ds*q.conjugate()*z[offset+1]
        force[offset+1] += d1*z[offset+1]+ds*q*z[offset]
    gradient = (linear+difference/fraction)*z+force
    binding = levels/fraction*z+force
    clock = (1+fraction*alpha**2*(level_m@population)
        +fraction**2*alpha**2*(ordinary+3*alpha**2*mass**2*fast)+fraction**3*alpha**2*disp_m)
    clock += fraction**2*alpha**2*(3*f4*e4+2*f6*e6)/mass
    spin_energy = fraction*alpha**2*(level_j@population)
    if clock <= 0:
        raise ArithmeticError('Cloud left the positive mass-derivative regime')
    wave = alpha*masses*z+fraction*alpha**3*binding
    rp = 1+np.sqrt(1-spin*spin)
    omega = spin/(2*rp*mass)
    coupling = alpha*mass*masses
    direct = np.zeros(size, dtype=np.complex128)
    factors = polynomial(x, y, mobility) if mobility.shape[0] > 1 else mobility[0, 0]
    for i in range(size):
        coefficient_i = prefactors[i]*factors[i]
        for j in range(1, ells[i]+1):
            coefficient_i *= j*j*(1-spin*spin)+(spin*magnetic[i]-2*rp*coupling[i])**2
        slope = direct_scale*4*rp*coefficient_i*coupling[i]**(4*ells[i]+5)/(fraction*alpha**3)
        direct[i] = -.5*slope*(wave[i]-magnetic[i]*(spin_energy+clock*omega)*z[i])
    changes = 2*(z.conjugate()*direct).real
    angular_rate = -fraction/alpha*np.sum(magnetic*changes)
    direct_species = np.zeros(2)
    for i in range(size):
        direct_species[i//stride] -= changes[i]
    horizon_species = direct_species.copy()
    horizon_k = -(invariant@changes)
    explicit = np.zeros(size, dtype=np.complex128)
    rp0 = 1+np.sqrt(1-spin0*spin0)
    index = 0
    for t in range(len(lower)):
        i = lower[t]
        width = widths0[t]*mass**5*rp/rp0
        if monopoles[i]:
            width = widths[index]
            index += 1
        explicit[i] = -.5*width*z[i]
        flow = width*population[i]
        horizon_species[i//stride] += flow
        horizon_k += invariant[i]*flow
    outgoing, outgoing_flux = sources(z, mass, alpha, conversion, escaping)
    ingoing, ingoing_flux = sources(z, mass, alpha, conversion, absorbing)
    outgoing *= fraction
    outgoing_flux *= fraction
    horizon_factor = fraction*2*rp*alpha**3*mass**3
    ingoing *= horizon_factor
    ingoing_flux *= horizon_factor
    horizon_species += ingoing_flux[:2]
    horizon_k += ingoing_flux[2]
    horizon_drift = direct+explicit+ingoing
    work = -2*fraction/alpha*np.vdot(wave, horizon_drift).real
    mass_rate = (work-spin_energy*angular_rate)/clock
    escaped_energy = -2*fraction/alpha*np.vdot(wave, outgoing).real
    result = np.empty(size+14+2*fixed_hole, dtype=np.complex128)
    result[:size] = -1j*(gradient-rotating*z)+horizon_drift+outgoing
    result[size:size+2] = np.array([mass_rate, angular_rate])
    result[size+2:size+4] = horizon_species
    result[size+4] = horizon_k
    result[size+5:size+9] = outgoing_flux
    result[size+9] = escaped_energy
    result[size+10:size+12] = direct_species
    result[size+12:size+14] = ingoing_flux[:2]
    if fixed_hole:
        result[size:size+2] = 0.
        result[size+14] = work
        result[size+15] = angular_rate
    return result


def channel_pack(channel):
    matrix = csr_matrix(np.concatenate(channel.coefficients, axis=1))
    return (channel.i, channel.j, channel.k, sparse(matrix), sparse(matrix.T),
            channel.species, channel.invariant, channel.magnetic)


class CompiledSpinRates:
    def __init__(self, model, center, escape, horizon, *, wave_scale=None, conversion=True,
                 direct_scale=1., quadratic_transverse=False, frame_shift=None, fixed_hole=False):
        if model.size != 12 or model.kerr_surface is None or model.dispersion is None:
            raise ValueError('Require the calibrated twelve-orbital dispersion model')
        p, d, k = model.parent, model.dispersion, model.kerr_surface
        if d._factor is None:
            raise ValueError('Use the existing compressed dispersion factorization')
        self.size, self.conversion, self.direct_scale = model.size, conversion, direct_scale
        self.scale = np.ones(model.size) if wave_scale is None else np.asarray(wave_scale, dtype=float)
        if self.scale.shape != (model.size,) or np.any(self.scale <= 0) or not np.isfinite(self.scale).all():
            raise ValueError('Require finite positive orbital scales')
        self.geometry = (p.alpha, p.fraction, p.spin, model.bohr, model.fine_piece, model.hyper_piece,
            model.linear, model.fields.masses, model.magnetic, model.invariant, model.ells,
            model.direct_prefactors, model.lower, model.widths0,
            np.zeros(4) if model.radial_pn is None else model.radial_pn.quartic,
            np.zeros(6) if model.radial_pn is None else model.radial_pn.sextic,
            center['solution'][4]+center['solution'][5]*model.invariant)
        if frame_shift is not None:
            self.geometry = self.geometry[:-1]+(self.geometry[-1]+np.asarray(frame_shift),)
        self.interaction = (sparse(model.kernel), model.pair_i, model.pair_j, model.multiplicity,
            sparse(model.contact), sparse(model.same_species_contact), d.i, d.j, d.k,
            sparse(d._factor), sparse(d._factor_transpose), d._factor_signs)
        self.transverse_diagnostics = None
        if quadratic_transverse:
            from .research_flavor_transverse import quadratic_dispersion
            reduced = quadratic_dispersion(model)
            self.interaction = self.interaction[:6]+(reduced['i'], reduced['j'], reduced['k'],
                sparse(reduced['factor']), sparse(reduced['factor'].T), reduced['signs'])
            self.transverse_diagnostics = reduced['diagnostics']
        self.poles = (k.center, k.half_range, k.coefficients, k.mass_derivative,
                      k.angular_derivative, k.width_coefficients, k.monopoles, k.mobility_coefficients)
        self.escaping, self.absorbing = channel_pack(escape), channel_pack(horizon)
        geometry, interaction, poles = self.geometry, self.interaction, self.poles
        escaping, absorbing, scale = self.escaping, self.absorbing, self.scale
        size = self.size
        # Capture read-only coefficients once rather than unboxing every sparse
        # array and nested tuple on every ODE call.
        @njit
        def evaluate(t, state):
            z = state[:size]*scale
            result = rates(z, state[size].real, state[size+1].real,
                conversion, direct_scale, geometry, interaction, poles, escaping, absorbing, fixed_hole)
            result[:size] /= scale
            return result
        self.evaluate = evaluate

    def __call__(self, t, state):
        return self.evaluate(t, state)
