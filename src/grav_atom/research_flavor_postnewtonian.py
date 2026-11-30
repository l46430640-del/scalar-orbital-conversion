"""Radial diagnostics for ordinary scalar gravity at first PN order.

The canonical flat-norm Schwarzschild orbitals follow Schwartz and Giulini
(arXiv:1812.05181). The interaction terms implement a candidate EIH plus
scalar-contact matching, with its elastic on-shell tree checks kept
separate. The time-dependent scalar bulk check is implemented in
research_flavor_slow_matching. Horizon sources and a complete two-field
GR evolution are outside this diagnostic. Fast conversion is NOT included here.
"""
import math
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import root
from scipy.special import digamma, eval_genlaguerre, gammaln, sph_harm_y
from .research_collective_mode import RadialGrid, angular, make_sector
from .research_competing_levels import hydrogen_polynomial
from .research_flavor_passage_reduction import PARENT_CHANGES


def analytic_schwarzschild_correction(r, n):
    """Derivative of the normalized flat-norm l=1 KG wave at alpha^2=0.

    The stationary KG equation is Coulomb with l'= -2 and Z'= -2/n^2.
    The flat-norm transformation contributes 2*(1/r-<1/r>)*R. Only n=2,3
    are needed, so the generalized Laguerre derivative is explicit.
    """
    if n not in (2, 3):
        raise ValueError('This analytic derivative is implemented for 211 and 311')
    k, ell, dl, dz = n-2, 1., -2., -2/n**2
    x = 2*r/n
    scale = dz-dl/n
    prefactor = (2/n)**1.5*np.exp(.5*(gammaln(k+1)-np.log(2*n)-gammaln(k+4)))
    prefactor *= x*np.exp(-x/2)
    lag = np.ones_like(r) if k == 0 else 4-x
    dlag = np.zeros_like(r) if k == 0 else 2*dl-x*scale
    amplitude = 1.5*dz-2*dl/n-dl*digamma(k+4)
    derivative = prefactor*(lag*(amplitude-x*scale/2+dl*np.log(x)+ell*scale)+dlag)
    return derivative+2*(1/r-1/n**2)*prefactor*lag


def schwarzschild_profiles(grid, *, size=32, decay=.5):
    """Coulomb profiles and their alpha^2 derivatives in isotropic radius.

    The l=1 point-source Darwin matrix element vanishes. The derivative
    is orthogonal to the reference state and includes all pseudostates.
    No additional one-body energy correction should be added to Kerr poles.
    """
    sector = make_sector(grid, 1, (1,), size=size, decay=decay)
    r, w = grid.r, grid.w
    f, df = sector.functions[1], sector.derivatives[1]
    x = 2*decay*r
    norm = (2*decay)**1.5*np.exp(.5*(gammaln(np.arange(size)+1)-gammaln(np.arange(size)+5)))
    lag = np.column_stack([eval_genlaguerre(n, 4, x) for n in range(size)])
    dlag = np.column_stack([np.zeros_like(x) if n < 1 else -eval_genlaguerre(n-1, 5, x)
                           for n in range(size)])
    ddlag = np.column_stack([np.zeros_like(x) if n < 2 else eval_genlaguerre(n-2, 6, x)
                            for n in range(size)])
    lap = (x[:, None]*np.exp(-x[:, None]/2)*norm[None, :]
           *((2*decay)**2*ddlag+4*decay*(2/r[:, None]-decay)*dlag
             +(decay**2-4*decay/r[:, None])*lag))
    h1 = (-lap.T@((w*r*r)[:, None]*lap)/8
          -1.5*(df.T@((w*r)[:, None]*df)+2*f.T@((w/r)[:, None]*f))
          +.5*f.T@(w[:, None]*f))
    energies, vectors = eigh(sector.h0)
    profiles, derivatives, corrections, reports, analytic = [], [], [], [], []
    for index, n in enumerate((2, 3)):
        polynomial = hydrogen_polynomial((n, 1, 1))
        exact = np.exp(-r/n)*sum(float(c)*r**p for p, c in polynomial.items())
        exact_derivative = np.exp(-r/n)*sum(float(c)*(p*r**(p-1)-r**p/n)
                                           for p, c in polynomial.items())
        v = vectors[:, index].copy()
        if np.dot(w*r*r*exact, f@v) < 0:
            v *= -1
        source = vectors.T@h1@v
        denominators = energies[index]-energies
        denominators[index] = 1.
        source[index] = 0.
        correction = f@(vectors@(source/denominators))
        expectation = float(v@h1@v)
        # Independent stationary KG expansion, before the flat-norm change.
        # phi = [1-alpha^2(2/r+E/2)] chi, up to normalization.
        inverse_r = f.T@((w*r)[:, None]*f)
        inverse_r2 = f.T@(w[:, None]*f)
        kg_source = -3*inverse_r2@v-4*energies[index]*inverse_r@v
        kg_source -= .5*energies[index]**2*v
        projected = vectors.T@kg_source
        projected[index] = 0.
        kg_correction = vectors@(projected/denominators)+2*inverse_r@v
        kg_correction -= v*np.dot(v, kg_correction)
        exact_correction = analytic_schwarzschild_correction(r, n)
        correction_derivative = analytic_schwarzschild_correction(r+1e-25j, n).imag/1e-25
        exact_lap = -2*(-1/(2*n*n)+1/r)*exact
        fine_exact = 15/(8*n**4)-2/n**3
        weak_residual = (.5*df.T@(w*r*r*correction_derivative)
            +f.T@(w*(1-r+r*r/(2*n*n))*exact_correction)
            -lap.T@(w*r*r*exact_lap)/8
            -1.5*df.T@(w*r*exact_derivative)-3*f.T@(w/r*exact)
            +.5*f.T@(w*exact)-fine_exact*f.T@(w*r*r*exact))
        profiles.append(exact)
        derivatives.append(exact_derivative)
        corrections.append(correction)
        analytic.append(exact_correction)
        reports.append(dict(n=n, energy=float(energies[index]),
            energy_error=float(energies[index]+1/(2*n*n)),
            fine_coefficient=expectation, fine_exact=15/(8*n**4)-2/n**3,
            fine_error=float(expectation-(15/(8*n**4)-2/n**3)),
            projected_residual=float(np.linalg.norm(
                (sector.h0-energies[index]*np.eye(size))@(vectors@(source/denominators))
                +(h1-expectation*np.eye(size))@v)),
            profile_norm=float(np.sqrt(np.dot(w*r*r, correction**2))),
            orthogonality=float(np.dot(w*r*r*exact, correction)),
            coulomb_wave_error=float(np.sqrt(np.dot(w*r*r, (f@v-exact)**2))),
            kg_correction_difference=float(np.linalg.norm(kg_correction-vectors@(source/denominators))),
            analytic_correction_difference=float(np.sqrt(np.dot(w*r*r, (correction-exact_correction)**2))),
            analytic_orthogonality=float(np.dot(w*r*r*exact, exact_correction)),
            analytic_weak_residual=float(np.max(abs(weak_residual)))))
    return dict(radial=np.array(profiles), derivative=np.array(derivatives),
        correction=np.array(analytic), projected_correction=np.array(corrections), reports=reports,
        overlap_error=sector.overlap_error, size=size, decay=decay)


def breit_exchange_ratio(ka, kb, q, mass=1.):
    """Exact tensor numerator and external normalization / Newton exchange.

    Each average momentum must be perpendicular to q, so the energy
    transfer vanishes. The overall attractive Newton prefactor cancels.
    """
    ka, kb, q = [np.asarray(v, dtype=float) for v in (ka, kb, q)]
    if mass <= 0 or any(v.shape != (3,) for v in (ka, kb, q)) or np.dot(q, q) == 0:
        raise ValueError('Require positive mass and three-vector momenta with nonzero transfer')
    if max(abs(np.dot(ka, q)), abs(np.dot(kb, q))) > 1e-13:
        raise ValueError('This check requires a static Breit momentum transfer')
    return elastic_exchange_ratio(ka, kb, q, mass)


def elastic_exchange_ratio(ka, kb, q, mass=1.):
    """Normalized scalar one-graviton exchange, including energy transfer.

    The supplied average momenta must obey exact elastic energy conservation.
    This permits an independent check of the longitudinal current term.
    """
    ka, kb, q = [np.asarray(v, dtype=float) for v in (ka, kb, q)]
    if (mass <= 0 or any(v.shape != (3,) for v in (ka, kb, q))
            or np.dot(q, q) == 0 or not np.isfinite(np.r_[ka, kb, q, mass]).all()):
        raise ValueError('Require finite momenta, positive mass and nonzero transfer')
    metric = np.diag([1., -1., -1., -1.])
    def vertex(k, transfer):
        momentum, other = k-transfer/2, k+transfer/2
        energy = math.sqrt(mass**2+np.dot(momentum, momentum))
        final = math.sqrt(mass**2+np.dot(other, other))
        p, pp = np.r_[energy, momentum], np.r_[final, other]
        tensor = np.outer(p, pp)+np.outer(pp, p)-metric*(p@metric@pp-mass**2)
        return energy, final, tensor
    ea, eap, ta = vertex(ka, q)
    eb, ebp, tb = vertex(kb, -q)
    if abs(ea+eb-eap-ebp) > 2e-13*mass:
        raise ValueError('Momenta do not conserve the elastic energy')
    q0 = eap-ea
    propagator = np.dot(q, q)/(np.dot(q, q)-q0*q0)
    contraction = np.sum(ta*(metric@tb@metric))-.5*np.trace(metric@ta)*np.trace(metric@tb)
    return float(propagator*contraction/(2*mass**2*np.sqrt(ea*eap*eb*ebp)))


def breit_pn_ratio(ka, kb, q, mass=1.):
    ka, kb, q = [np.asarray(v) for v in (ka, kb, q)]
    return float(1+(1.5*(np.dot(ka, ka)+np.dot(kb, kb))
                    -4*np.dot(ka, kb)+.75*np.dot(q, q))/mass**2)


def elastic_pn_ratio(ka, kb, q, mass=1.):
    return float(breit_pn_ratio(ka, kb, q, mass)+np.dot(ka, q)*np.dot(kb, q)/(mass**2*np.dot(q, q)))


def puncture_static_energy(masses, distances, coupling):
    """Independent time-symmetric GR constraint check of the static G^2 term.

    Individual asymptotic-end masses m_a=b_a*(1+G*sum_b b_b/(2*r_ab))
    are fixed; the common ADM energy is sum_a b_a. This is a check on
    static point masses, not a scalar-cloud solution or a rotating horizon.
    """
    masses, distances = np.asarray(masses, dtype=float), np.asarray(distances, dtype=float)
    if masses.ndim != 1 or not np.all(np.isfinite(masses)) or not np.isfinite(coupling):
        raise ValueError('Require a finite vector of masses and finite coupling')
    n = len(masses)
    if (n < 2 or distances.shape != (n, n) or not np.all(np.isfinite(distances))
            or np.any(masses <= 0) or coupling <= 0
            or np.max(abs(distances-distances.T)) > 1e-13
            or np.any(distances[~np.eye(n, dtype=bool)] <= 0)):
        raise ValueError('Require positive masses and symmetric positive pair distances')
    inverse = np.zeros((n, n))
    mask = ~np.eye(n, dtype=bool)
    inverse[mask] = 1/distances[mask]
    solved = root(lambda bare: bare*(1+.5*coupling*(inverse@bare))-masses, masses, tol=1e-12)
    residual = np.max(abs(solved.x*(1+.5*coupling*(inverse@solved.x))-masses))
    if residual > 1e-12 or np.any(solved.x <= 0):
        raise ArithmeticError('Positive puncture mass solution failed')
    potential = inverse@masses
    newton = -.5*coupling*np.dot(masses, potential)
    pn = .5*coupling**2*np.dot(masses, potential**2)
    return dict(exact=float(sum(solved.x)), newton=float(sum(masses)+newton),
        postnewtonian=float(sum(masses)+newton+pn), pn_term=float(pn), residual=float(residual))


class RadialPNDiagnostic:
    """Four l=m=1 modes, common mass at PN order; raw and secular energies.

    Dimensionless coefficients multiply alpha^2 M^3 in rotating units,
    except cloud_triple, which multiplies alpha^2 f M^2. Terms are reported
    separately because an on-shell tree test does not by itself establish
    the off-shell bound-state and nonlinear gravitational matching.
    """
    def __init__(self, *, order=40, size=32, decay=.5, angular_order=12, projected_profiles=False):
        self.grid = RadialGrid(order)
        self.profiles = schwarzschild_profiles(self.grid, size=size, decay=decay)
        self.radial = self.profiles['radial']
        self.derivative = self.profiles['derivative']
        self.correction = self.profiles['projected_correction' if projected_profiles else 'correction']
        self.weights = self.grid.w*self.grid.r**2
        r = self.grid.r
        self.laplacian = -2*(np.array([-1/8, -1/18])[:, None]+1/r)*self.radial
        polar, w = np.polynomial.legendre.leggauss(angular_order)
        azimuth = 2*np.pi*np.arange(2*angular_order)/(2*angular_order)
        theta, phi = np.meshgrid(np.arccos(polar), azimuth, indexing='ij')
        weight = np.broadcast_to(w[:, None]*2*np.pi/len(azimuth), theta.shape).ravel()
        theta, phi = theta.ravel(), phi.ravel()
        density = 3/(8*np.pi)*np.sin(theta)**2
        angular_gradient = 3/(8*np.pi)*(1+np.cos(theta)**2)
        unit_r = np.array([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])
        unit_phi = np.array([-np.sin(phi), np.cos(phi), np.zeros_like(phi)])
        a = unit_r*density
        b = unit_phi*(3/(8*np.pi)*np.sin(theta))
        self.current = {}
        for rank in (1, 3):
            harmonics = np.array([sph_harm_y(rank, m, theta, phi) for m in range(-rank, rank+1)])
            ap = (a*weight)@harmonics.conj().T
            bp = (b*weight)@harmonics.conj().T
            self.current[rank] = (float(np.sum(abs(ap)**2)), float(np.sum(abs(bp)**2)),
                                  float(np.sum(ap.conj()*bp).real))
        self.gaunt = np.array([angular(1, 1, 1, 1, rank, 0) for rank in (0, 2)])
        zonal = np.array([sph_harm_y(rank, 0, theta, phi).real for rank in (0, 2)])
        self.gradient_gaunt = zonal@(weight*angular_gradient)
        self.triple_gaunt = (zonal*(weight*density))@zonal.T
        self.contact_angular = float(np.dot(weight, density**2))

    def raw(self, state):
        z = np.asarray(state, dtype=complex).reshape(2, 2)
        if not np.isfinite(z).all():
            raise ValueError('Require finite amplitudes')
        d = np.einsum('ai,aj->ij', z.conj(), z)
        def bilinear(left, right):
            return np.einsum('ij,ir,jr->r', d, left, right)
        r, w = self.grid.r, self.weights
        density = bilinear(self.radial, self.radial).real
        radial_kinetic = bilinear(self.derivative, self.derivative).real
        shape = 2*bilinear(self.radial, self.correction).real
        potential = np.array([4*np.pi/(2*rank+1)*g*self.grid.potential(density, rank)
                              for g, rank in zip(self.gaunt, (0, 2))])
        averaged = self.gaunt@potential
        kinetic = -1.5*np.dot(w, np.sum(potential*(self.gaunt[:, None]*radial_kinetic
                              +self.gradient_gaunt[:, None]*density/r**2), axis=0))
        contact = -3*np.pi*self.contact_angular*np.dot(w, density**2)
        black_hole = np.dot(w, density*averaged/r)+.5*np.dot(w, density/r)**2
        cloud = .5*np.dot(w*density, np.einsum('ir,ij,jr->r', potential, self.triple_gaunt, potential))
        profile = -np.dot(w, shape*averaged)
        jr = bilinear(self.radial, self.derivative).imag
        divergence = bilinear(self.radial, self.laplacian).imag
        c = 0.
        for rank, (aa, bb, ab) in self.current.items():
            pa, pb = self.grid.potential(jr, rank), self.grid.potential(density/r, rank)
            c += 4*np.pi/(2*rank+1)*np.dot(w, aa*jr*pa+bb*density/r*pb+ab*(jr*pb+density/r*pa))
        longitudinal = 0.
        for g, rank in zip(self.gaunt, (0, 2)):
            v = 4*np.pi/(2*rank+1)*g*self.grid.potential(divergence, rank)
            longitudinal += np.dot(w, v*v)/(4*np.pi)
            moment = np.dot(self.grid.w*r**(rank+2), divergence)*g
            if rank == 0 and abs(moment) > 1e-11:
                raise ArithmeticError('Divergence monopole must vanish')
            if rank > 0:
                tail = 4*np.pi/(2*rank+1)*moment
                outer = 2*sum(self.grid.half)
                longitudinal += tail*tail/(4*np.pi*(2*rank-1)*outer**(2*rank-1))
        return dict(profile=float(profile), kinetic=float(kinetic), contact=float(contact),
            black_hole_cross=float(black_hole), current=float(2*c-.5*longitudinal),
            cloud_triple=float(cloud))

    def secular(self, state, *, phases=7):
        if not isinstance(phases, int) or phases < 4:
            raise ValueError('At least four phases resolve the sextic energy average')
        state = np.asarray(state, dtype=complex).reshape(2, 2)
        rows = [self.raw(state*np.array([1., np.exp(2j*np.pi*k/phases)])) for k in range(phases)]
        return {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}

    def reduced_coefficients(self, population, vector, *, actions=(1e-5, 3e-5, 1e-4, 3e-4, 1e-3), phases=7):
        """Differentiate each secular energy at fixed N and K, before PN scaling."""
        population, vector = np.asarray(population), np.asarray(vector, dtype=complex)
        actions = np.asarray(actions)
        if population.shape != (2,) or vector.shape != (2,) or abs(np.vdot(vector, vector)-1) > 1e-10:
            raise ValueError('Require two populations and a unit radial vector')
        if (actions.ndim != 1 or len(actions) < 4 or np.any(actions <= 0)
                or np.any(population <= 0) or not np.isfinite(np.r_[population, vector, actions]).all()):
            raise ValueError('Require positive populations and at least four finite positive actions')
        zero = self.secular(np.array([[np.sqrt(population[0]), 0], [np.sqrt(population[1]), 0]]), phases=phases)
        rows = []
        for action in actions:
            q = np.sqrt(action)*vector
            remaining = population+PARENT_CHANGES@abs(q)**2
            if np.min(remaining) <= 0:
                raise ValueError('Radial displacement exhausts a parent')
            rows.append(self.secular(np.column_stack([np.sqrt(remaining), q]), phases=phases))
        scale = max(actions)
        result = {}
        for name in zero:
            slopes = np.array([(row[name]-zero[name])/action for action, row in zip(actions, rows)])
            fit = np.polynomial.polynomial.polyfit(actions/scale, slopes, 3)
            result[name] = dict(energy=zero[name], frequency=float(fit[0]), cubic=float(2*fit[1]/scale),
                               finite_action_slopes=slopes.tolist())
        return result


class RadialPNHamiltonian:
    """Secular radial PN sensitivity model with an analytic complex gradient.

    'leading' keeps the correction linear in cloud mass in the mode
    frequencies. 'with_cloud_triple' additionally keeps the static cubic
    density term, without claiming a complete mixed alpha^2*f correction
    to the already eliminated virtual response or to dissipative sources.
    """
    def __init__(self, *, mode='leading', order=40):
        if mode not in ('profile', 'leading', 'with_cloud_triple'):
            raise ValueError('Unsupported radial PN sensitivity model')
        self.mode = mode
        diagnostic = RadialPNDiagnostic(order=order)
        states = [np.array(v, dtype=complex) for v in (
            [1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 1], [1, 1, 0, 0],
            [np.sqrt(2), 0, 0, 1], [np.sqrt(2), 1, 0, 0])]
        rows = [diagnostic.secular(z) for z in states]
        self.components = {}
        for name in rows[0]:
            values = np.array([row[name] for row in rows])
            a, c = values[:2]
            if name != 'cloud_triple':
                b = values[2]-a-c
                d = values[3]-values[2]
                self.components[name] = np.array([a, b, c, d])
            else:
                s1, s2 = values[2]-a-c, values[4]-8*a-c
                b, e = (s2-2*s1)/2, (4*s1-s2)/2
                t1, t2 = values[3]-values[2], values[5]-values[4]
                g, h = (t2-2*t1)/2, (4*t1-t2)/2
                self.components[name] = np.array([a, b, e, c, g, h])
        self.quartic = (self.components['profile'].copy() if mode == 'profile' else
            sum(v for k, v in self.components.items() if k != 'cloud_triple'))
        self.sextic = self.components['cloud_triple'].copy() if mode == 'with_cloud_triple' else np.zeros(6)

    @staticmethod
    def invariants(state):
        z = np.asarray(state, dtype=complex).reshape(2, 2)
        n0, n1 = np.sum(abs(z)**2, axis=0)
        q = np.vdot(z[:, 0], z[:, 1])
        return n0, n1, q

    def energy_gradient(self, state, mass, alpha, fraction):
        z = np.asarray(state, dtype=complex).reshape(2, 2)
        n0, n1, q = self.invariants(z)
        s = abs(q)**2
        a, b, c, d = self.quartic
        e, f, g, h, i, j = self.sextic
        e4 = a*n0*n0+b*n0*n1+c*n1*n1+d*s
        e6 = e*n0**3+f*n0*n0*n1+g*n0*n1*n1+h*n1**3+(i*n0+j*n1)*s
        f4, f6 = alpha**2*mass**3, alpha**2*fraction*mass**2
        d0 = f4*(2*a*n0+b*n1)+f6*(3*e*n0*n0+2*f*n0*n1+g*n1*n1+i*s)
        d1 = f4*(b*n0+2*c*n1)+f6*(f*n0*n0+2*g*n0*n1+3*h*n1*n1+j*s)
        ds = f4*d+f6*(i*n0+j*n1)
        gradient = np.column_stack([d0*z[:, 0]+ds*q.conjugate()*z[:, 1],
                                    d1*z[:, 1]+ds*q*z[:, 0]])
        return dict(energy=float(f4*e4+f6*e6), gradient=gradient.ravel(),
            mass_derivative=float((3*f4*e4+2*f6*e6)/mass))

    def to_dict(self):
        return dict(mode=self.mode, quartic=self.quartic.tolist(), sextic=self.sextic.tolist(),
            components={k: v.tolist() for k, v in self.components.items()},
            limitations=['Only the four l=m=1 radial states receive the additional conservative energy',
                'Common constituent mass at PN order; no spin-dependent cloud profiles',
                'No PN correction to eliminated virtual states or horizon and escape source functions'])
