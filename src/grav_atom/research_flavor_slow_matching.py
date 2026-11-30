"""Independent dynamical slow-field check of the ordinary scalar PN energy.

The input equations are Salehian et al., arXiv:2104.10128, (3.8)-(3.10),
with no expansion, external matter or scalar self-interaction. A spherical
complex radial profile permits nonzero time-dependent longitudinal current.
This checks the scalar bulk terms, not a Kerr horizon or its flux sources.
"""
import numpy as np

from .research_collective_mode import RadialGrid


def transverse_gaussian_check(*, order=40, width=3.):
    """Compare the production angular current kernel to a Fourier integral.

    The normalized wave is (x+i*y)*exp(-r^2/(2*s^2))/(pi^(3/4)*s^(5/2)).
    Its divergence-free current has Coulomb norm sqrt(2)/(6*sqrt(pi)*s^3).
    """
    from .research_flavor_postnewtonian import RadialPNDiagnostic
    if not np.isfinite(width) or width <= 0:
        raise ValueError('Require a positive finite Gaussian width')
    diagnostic = RadialPNDiagnostic(order=order)
    r, w = diagnostic.grid.r, diagnostic.weights
    radial = np.sqrt(8*np.pi/3)*r*np.exp(-r*r/(2*width**2))/(np.pi**.75*width**2.5)
    current_radial = radial*radial/r
    value = sum(4*np.pi/(2*rank+1)*bb*np.dot(w, current_radial
                *diagnostic.grid.potential(current_radial, rank))
                for rank, (_, bb, _) in diagnostic.current.items())
    exact = np.sqrt(2)/(6*np.sqrt(np.pi)*width**3)
    return dict(width=width, norm=float(np.dot(w, radial*radial)),
        coulomb_current=float(value), fourier_exact=float(exact),
        relative_error=float(value/exact-1), longitudinal_current=0.)


class RadialSlowMatching:
    def __init__(self, *, order=40, widths=(2., 3.5, 6.), mass=1., gravity=.1):
        if mass <= 0 or gravity <= 0 or not np.isfinite([mass, gravity]).all():
            raise ValueError('Require positive finite mass and gravitational coupling')
        widths = np.asarray(widths, dtype=float)
        if widths.ndim != 1 or len(widths) < 2 or np.any(widths <= 0) or not np.isfinite(widths).all():
            raise ValueError('Require at least two positive Gaussian widths')
        self.grid = RadialGrid(order)
        self.mass, self.gravity = mass, gravity
        self.widths = widths
        r = self.grid.r[:, None]
        s = widths[None, :]**2
        self.basis = np.exp(-r*r/(2*s))/(np.pi*s)**.75
        self.derivative = -r/s*self.basis
        self.laplacian = (r*r/s**2-3/s)*self.basis
        self.bilaplacian = (r**4/s**4-10*r*r/s**3+15/s**2)*self.basis
        self.weights = 4*np.pi*self.grid.w*self.grid.r**2

    def poisson(self, source):
        """Regular inverse Laplacian, with zero potential at spatial infinity."""
        return -self.grid.potential(np.asarray(source), 0)

    def fields(self, coefficients):
        coefficients = np.asarray(coefficients, dtype=complex)
        if coefficients.shape != self.widths.shape or not np.isfinite(coefficients).all():
            raise ValueError('Require one finite complex coefficient per Gaussian')
        wave = self.basis@coefficients
        derivative = self.derivative@coefficients
        lap = self.laplacian@coefficients
        lap2 = self.bilaplacian@coefficients
        density = abs(wave)**2
        current = (wave.conj()*derivative).imag
        m, g, r = self.mass, self.gravity, self.grid.r
        u = self.poisson(4*np.pi*g*m*density)
        du = 4*np.pi*g*m*self.grid.cumulative(r*r*density)[0]/r**2
        lapu = 4*np.pi*g*m*density
        flow = -1j*(-lap/(2*m)+m*u*wave)
        ndot = 2*(wave.conj()*flow).real
        udot = self.poisson(4*np.pi*g*m*ndot)
        lapflow = -1j*(-lap2/(2*m)+m*(lapu*wave+2*du*derivative+u*lap))
        acceleration = -1j*(-lapflow/(2*m)+m*u*flow+m*udot*wave)
        nddot = 2*abs(flow)**2+2*(wave.conj()*acceleration).real
        uddot = self.poisson(4*np.pi*g*m*nddot)
        phase = 3*m*self.poisson(udot)
        phase_dot = 3*m*self.poisson(uddot)
        phase_prime = 3*m*self.grid.cumulative(r*r*udot)[0]/r**2
        phase_lap = 3*m*udot
        vector = 4*np.pi/3*self.grid.potential(current, 1)
        vector_divergence = 4*np.pi*self.grid.cumulative(current)[1]
        return dict(wave=wave, derivative=derivative, lap=lap, lap2=lap2,
            density=density, current=current, u=u, du=du, lapu=lapu,
            flow=flow, ndot=ndot, udot=udot, nddot=nddot, uddot=uddot,
            phase=phase, phase_dot=phase_dot, phase_prime=phase_prime,
            phase_lap=phase_lap, vector=vector, vector_divergence=vector_divergence)

    def transformed_eft(self, coefficients, *, normalize=True, phase=True):
        """First-order push-forward, with both Frechet terms retained.

        psi_s = v + epsilon*(2 U + i chi)*v, chi=3 m Delta^-1 Udot.
        F_v,1 = F_psi,1 + D F_0[T] - D T[F_0]. Time derivatives of U
        come from the leading Schrodinger-Poisson field, including its
        acceleration, rather than a prescribed stationary frequency.
        """
        f = self.fields(coefficients)
        v, dv, lap, n, u = [f[k] for k in ('wave', 'derivative', 'lap', 'density', 'u')]
        m, g = self.mass, self.gravity
        phi1 = self.poisson(-3*f['uddot']-12*np.pi*g*m*n*u
                           -6*np.pi*g/m*(v.conj()*lap).real)
        force = ((m*phi1-np.pi*g*n/2+m*u*u/2+2j*f['udot'])*v
                 -f['lap2']/(8*m**3)-3*u*lap/(2*m)+f['du']*dv/(2*m))
        multiplier = (2*u if normalize else 0.)+(1j*f['phase'] if phase else 0.)
        prime = (2*f['du'] if normalize else 0.)+(1j*f['phase_prime'] if phase else 0.)
        lap_multiplier = (2*f['lapu'] if normalize else 0.)+(1j*f['phase_lap'] if phase else 0.)
        transform = multiplier*v
        lap_transform = multiplier*lap+2*prime*dv+lap_multiplier*v
        delta_u = self.poisson(4*np.pi*g*m*2*(v.conj()*transform).real)
        d_flow = -1j*(-lap_transform/(2*m)+m*u*transform+m*delta_u*v)
        d_transform = (((2*f['udot'] if normalize else 0.)
                        +(1j*f['phase_dot'] if phase else 0.))*v+multiplier*f['flow'])
        return force+1j*(d_flow-d_transform)

    def canonical(self, coefficients):
        """Independent variation of the candidate energy, including real-field fast self term."""
        f = self.fields(coefficients)
        v, dv, lap, n, u = [f[k] for k in ('wave', 'derivative', 'lap', 'density', 'u')]
        m, g, w = self.mass, self.gravity, self.weights
        kinetic_density = abs(dv)**2
        components = dict(free=float(-np.dot(w, abs(lap)**2)/(8*m**3)),
            kinetic=float(1.5/m*np.dot(w, u*kinetic_density)),
            ordinary_contact=float(-3*np.pi*g*np.dot(w, n*n)),
            cloud_triple=float(.5*m*np.dot(w, n*u*u)),
            longitudinal=float(1.5*g*np.dot(w, f['current']*f['vector'])),
            fast_self=float(-.75*np.pi*g*np.dot(w, n*n)))
        source_kinetic = self.poisson(6*np.pi*g*kinetic_density)
        source_nonlinear = self.poisson(4*np.pi*g*m*m*n*u)
        force = (-f['lap2']/(8*m**3)-1.5/m*(u*lap+f['du']*dv)
            +(source_kinetic-7.5*np.pi*g*n+.5*m*u*u+source_nonlinear)*v
            -3j*g*f['vector']*dv-1.5j*g*f['vector_divergence']*v)
        return dict(energy=sum(components.values()), components=components, force=force)

    def diagnostics(self, coefficients):
        f = self.fields(coefficients)
        canonical = self.canonical(coefficients)
        force = canonical['force']
        def norm(value):
            return float(np.sqrt(np.dot(self.weights, abs(value)**2)))
        scale = norm(force)
        errors = {name: norm(self.transformed_eft(coefficients, **flags)-force) for name, flags in (
            ('complete', {}), ('omit_flat_norm', dict(normalize=False)),
            ('omit_retardation_phase', dict(phase=False)))}
        gradient = self.basis.T@(self.weights*force)
        checks = []
        coefficients = np.asarray(coefficients, dtype=complex)
        for step in (2e-5, 1e-5):
            differences = []
            for index in range(len(coefficients)):
                for phase in (1., 1j):
                    delta = np.eye(len(coefficients))[index]*phase*step
                    actual = (8*(self.canonical(coefficients+delta/2)['energy']
                                -self.canonical(coefficients-delta/2)['energy'])
                              -(self.canonical(coefficients+delta)['energy']
                                -self.canonical(coefficients-delta)['energy']))/(6*step)
                    differences.append(actual-2*(phase.conjugate()*gradient[index]).real)
            checks.append(dict(step=step, maximum_absolute_error=float(max(abs(np.array(differences))))))
        return dict(mass=self.mass, gravity=self.gravity, widths=self.widths.tolist(),
            coefficients_real=coefficients.real.tolist(), coefficients_imag=coefficients.imag.tolist(),
            number=float(np.dot(self.weights, f['density'])),
            number_derivative=float(np.dot(self.weights, f['ndot'])),
            number_acceleration=float(np.dot(self.weights, f['nddot'])),
            force_norm=scale, absolute_force_errors=errors,
            relative_force_errors={k: v/scale for k, v in errors.items()},
            phase_current_identity_error=norm(f['phase_prime']-3*self.gravity*self.mass*f['vector']),
            energy_components=canonical['components'], energy_gradient_checks=checks)
