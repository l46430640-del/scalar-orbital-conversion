"""Common-energy horizon exchange with evolving scalar-cloud BH spin.

The frequency-linear direct response retains the full complex energy
gradient, following the existing molecular feedback model. Isolated Kerr
poles are calibrated in mass and angular momentum. Cloud profiles and
nonresonant propagation remain Coulomb approximations.
"""
import math
from types import SimpleNamespace
import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy.integrate import solve_ivp
from boson_ep.spectrum import horizon_omega_M
from .research_flavor_feedback import AbsorbingHole
from .research_flavor_kerr import KerrPoleCorrection


class KerrPoleSurface:
    def __init__(self, model, *, mass_range=(.9998, 1.003), angular_range=None,
                 nodes=5, degree=3, angular_nodes=4, angular_degree=3,
                 truncation=3200, angular_lmax=12, radial_mobility=False):
        if angular_range is None:
            angular_range = (model.parent.spin-.0015, model.parent.spin+.0001)
        if not 1 <= angular_degree < angular_nodes or not 0 <= angular_range[0] < angular_range[1]:
            raise ValueError('Require ordered angular momenta and supported polynomial degrees')
        self.mass_range, self.angular_range = tuple(mass_range), tuple(angular_range)
        self.center = np.array([np.mean(mass_range), np.mean(angular_range)])
        self.half_range = np.array([np.ptp(mass_range), np.ptp(angular_range)])/2
        points = np.cos(np.pi*np.arange(angular_nodes)/(angular_nodes-1))
        momenta = self.center[1]+self.half_range[1]*points
        self.curves = []
        for angular in momenta:
            proxy = SimpleNamespace(states=model.states, fields=model.fields,
                parent=SimpleNamespace(alpha=model.parent.alpha, fraction=model.parent.fraction, spin=float(angular)))
            self.curves.append(KerrPoleCorrection(proxy, nodes=nodes, degree=degree,
                mass_range=mass_range, truncation=truncation, angular_lmax=angular_lmax))
        def fit(name):
            values = np.array([getattr(curve, name) for curve in self.curves])
            coefficients = cheb.chebfit(points, values.reshape(angular_nodes, -1), angular_degree)
            return coefficients.reshape(angular_degree+1, *values.shape[1:]).transpose(1, 0, 2)
        self.coefficients = fit('coefficients')
        self.width_coefficients = fit('width_coefficients')
        self.mobility_coefficients = np.ones((1, 1, len(model.states)))
        self.radial_mobility = radial_mobility
        if radial_mobility:
            for curve in self.curves:
                ratios = [self.mobility_ratios(row, model.states) for row in curve.records]
                masses = [(row['mass']-curve.center)/curve.half_range for row in curve.records]
                curve.mobility_coefficients = cheb.chebfit(masses, ratios, degree)
            self.mobility_coefficients = fit('mobility_coefficients')
        self.mass_derivative = cheb.chebder(self.coefficients, axis=0)/self.half_range[0]
        self.angular_derivative = cheb.chebder(self.coefficients, axis=1)/self.half_range[1]
        self.monopoles = self.curves[0].monopoles
        self.configuration = dict(mass_range=list(mass_range), angular_range=list(angular_range),
            nodes=nodes, degree=degree, angular_nodes=angular_nodes, angular_degree=angular_degree,
            truncation=truncation, angular_lmax=angular_lmax, radial_mobility=radial_mobility)

    @staticmethod
    def mobility_ratios(row, states):
        spin = row['spin']
        rp = 1+math.sqrt(1-spin**2)
        factors = np.ones(len(states))
        for i, ((n, ell, m), pole) in enumerate(zip(states, row['poles'], strict=True)):
            if (ell, m) != (1, 1):
                continue
            a = pole['alpha']
            detuning = spin/(2*rp)-pole['omega_real_M']
            if abs(detuning) < 1e-9:
                raise ArithmeticError('Calibration node too close to the isolated threshold')
            prefactor = 32*math.factorial(n+1)/(144*n**6*math.factorial(n-2))
            leading = 4*rp*prefactor*a**9*(1-spin**2+(spin-2*rp*a)**2)*detuning
            factors[i] = 2*pole['gamma_M']/leading
        if not np.isfinite(factors).all() or min(factors) <= 0:
            raise ArithmeticError('Nonpositive isolated horizon mobility')
        return factors

    def evaluate(self, mass, angular):
        if not (self.mass_range[0] <= mass <= self.mass_range[1]
                and self.angular_range[0] <= angular <= self.angular_range[1]):
            raise ValueError('BH left the calibrated mass and angular-momentum rectangle')
        x, y = (np.array([mass, angular])-self.center)/self.half_range
        return dict(correction=cheb.chebval2d(x, y, self.coefficients),
            mass_derivative=cheb.chebval2d(x, y, self.mass_derivative),
            angular_derivative=cheb.chebval2d(x, y, self.angular_derivative),
            monopole_widths=cheb.chebval2d(x, y, self.width_coefficients))

    def direct(self, mass, angular, *, truncation=None):
        return self.curves[0].direct(mass, angular=angular, truncation=truncation)

    def validate(self, *, truncation=None):
        rows = []
        for point in ((-.73, .47), (.21, -.31), (.61, .13)):
            mass, angular = self.center+self.half_range*np.array(point)
            direct = self.direct(float(mass), float(angular), truncation=truncation)
            fitted = self.evaluate(mass, angular)
            rows.append(dict(mass=float(mass), angular=float(angular), direct=direct,
                maximum_correction_error=float(max(abs(fitted['correction']-direct['correction']))),
                maximum_relative_width_error=float(max(abs(
                    fitted['monopole_widths']/np.array(direct['monopole_widths'])-1)))))
            if self.radial_mobility:
                actual = self.mobility_ratios(direct, self.curves[0].states)
                fit = cheb.chebval2d(*point, self.mobility_coefficients)
                rows[-1]['maximum_relative_mobility_error'] = float(max(abs(fit/actual-1)))
        return rows

    def to_dict(self):
        return dict(configuration=self.configuration, coefficients=self.coefficients.tolist(),
            width_coefficients=self.width_coefficients.tolist(),
            curves=[curve.to_dict() for curve in self.curves])


class SpinningHole(AbsorbingHole):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.kerr_surface = None
        self.ells = np.array([ell for _, ell, _ in self.states])
        self.direct_prefactors = np.array([
            2**(4*ell+1)*math.factorial(n+ell)/(n**(2*ell+4)*math.factorial(n-ell-1))
            *(math.factorial(ell)/(math.factorial(2*ell)*math.factorial(2*ell+1)))**2
            if ell else 0. for n, ell, _ in self.states])

    def energy_terms(self, z, mass, *, conversion=True, angular=None):
        angular = self.parent.spin if angular is None else angular
        row = super().energy_terms(z, mass, conversion=conversion)
        p, population = self.parent, abs(z)**2
        delta = mass**3*self.hyper_piece*(angular/p.spin-1)
        dm = 3*mass**2*self.hyper_piece*(angular/p.spin-1)
        dj = mass**3*self.hyper_piece/p.spin
        if self.kerr_surface is not None:
            pole = self.kerr_surface.evaluate(mass, angular)
            row['kerr_poles'] = pole
            delta = delta+pole['correction']
            dm = dm+pole['mass_derivative']
            dj = dj+pole['angular_derivative']
        shift = float(delta@population)
        row['rotating'] += shift/p.fraction
        row['gradient'] += delta*z/p.fraction
        row['binding_gradient'] += delta*z/p.fraction
        row['energy'] += p.fraction*p.alpha**2*shift
        row['mass_derivative'] += p.fraction*p.alpha**2*float(dm@population)
        row['angular_derivative'] = p.fraction*p.alpha**2*float(dj@population)
        return row

    def moving_widths(self, mass, angular=None, *, poles=None):
        angular = self.parent.spin if angular is None else angular
        spin = angular/mass**2
        if mass <= 0 or not 0 <= spin < 1:
            raise ValueError('Require a positive mass and subextremal BH')
        rp = 1+math.sqrt(1-spin*spin)
        rp0 = 1+math.sqrt(1-self.parent.spin**2)
        widths = self.widths0*mass**5*rp/rp0
        if self.kerr_surface is not None:
            mask = self.kerr_surface.monopoles[self.lower]
            values = self.kerr_surface.evaluate(mass, angular) if poles is None else poles
            widths[mask] = values['monopole_widths']
        return widths

    def direct_horizon(self, z, mass, angular, terms, *, scale=1.):
        """Leading scalar mobility and common-energy, frequency-linear force."""
        if scale < 0:
            raise ValueError('Require a nonnegative direct horizon strength')
        p, spin = self.parent, angular/mass**2
        rp = 1+math.sqrt(1-spin*spin)
        omega = horizon_omega_M(spin)/mass
        coupling = p.alpha*mass*self.fields.masses
        coefficient = self.direct_prefactors.copy()
        if self.kerr_surface is not None and self.kerr_surface.radial_mobility:
            surface = self.kerr_surface
            x, y = (np.array([mass, angular])-surface.center)/surface.half_range
            coefficient *= cheb.chebval2d(x, y, surface.mobility_coefficients)
        for j in range(1, max(self.ells)+1):
            coefficient *= np.where(self.ells >= j,
                j*j*(1-spin*spin)+(spin*self.magnetic-2*rp*coupling)**2, 1.)
        slope = scale*4*rp*coefficient*coupling**(4*self.ells+5)/(p.fraction*p.alpha**3)
        clock, spin_energy = terms['mass_derivative'], terms['angular_derivative']
        if clock <= 0:
            raise ArithmeticError('Cloud left the positive mass-derivative regime')
        frequency_wave = p.alpha*self.fields.masses*z+p.fraction*p.alpha**3*terms['binding_gradient']
        local_wave = (frequency_wave-self.magnetic*spin_energy*z)/clock
        force = local_wave-self.magnetic*omega*z
        drift = -.5*slope*clock*force
        changes = 2*(z.conj()*drift).real
        dj = -p.fraction/p.alpha*float(self.magnetic@changes)
        work = -2*p.fraction/p.alpha*float(np.vdot(frequency_wave, drift).real)
        dm = (work-spin_energy*dj)/clock
        return dict(drift=drift, changes=changes, dm=dm, dj=dj, work=work,
            omega=omega, effective_omega=clock*omega+spin_energy, slope=slope,
            area_driver=dm-omega*dj,
            expected_area_driver=p.fraction/p.alpha*float(np.sum(slope*clock*abs(force)**2)),
            frequency_wave=frequency_wave)


def spin_rates(model, center, escape, horizon, z, mass, angular, *, conversion=True, direct_scale=1.,
               fixed_hole=False):
    terms = model.energy_terms(z, mass, angular=angular, conversion=conversion)
    direct = model.direct_horizon(z, mass, angular, terms, scale=direct_scale)
    p = model.parent
    widths = model.moving_widths(mass, angular, poles=terms.get('kerr_poles'))
    explicit = np.zeros(model.size, dtype=complex)
    explicit[model.lower] = -.5*widths*z[model.lower]
    explicit_number = widths*abs(z[model.lower])**2
    absorbed_species = np.bincount(np.array(model.fields.species)[model.lower],
                                  weights=explicit_number, minlength=2)
    absorbed_k = float(model.invariant[model.lower]@explicit_number)
    loss = escape.loss(z, mass, conversion=conversion)
    outgoing = p.fraction*loss['drift']
    ingoing = horizon.loss(z, mass, conversion=conversion)
    rp = 1+math.sqrt(1-(angular/mass**2)**2)
    rp_ref = 1+math.sqrt(1-(p.spin/mass**2)**2)
    factor = p.fraction*rp/rp_ref
    nonresonant = factor*ingoing['drift']
    horizon_drift = explicit+nonresonant+direct['drift']
    absorbed_species += factor*ingoing['species_flux']
    absorbed_k += factor*ingoing['invariant_flux']
    direct_species = -np.bincount(model.fields.species, weights=direct['changes'], minlength=2)
    absorbed_species += direct_species
    absorbed_k -= float(model.invariant@direct['changes'])
    horizon_work = -2*p.fraction/p.alpha*float(np.vdot(direct['frequency_wave'], horizon_drift).real)
    dm = (horizon_work-terms['angular_derivative']*direct['dj'])/terms['mass_derivative']
    escaping_energy = -2*p.fraction/p.alpha*float(np.vdot(direct['frequency_wave'], outgoing).real)
    x = center['solution']
    dz = -1j*(terms['gradient']-(x[4]+x[5]*model.invariant)*z)+horizon_drift+outgoing
    return dict(terms=terms, dz=dz, dm=0. if fixed_hole else dm,
        dj=0. if fixed_hole else direct['dj'], direct=direct,
        external_energy=horizon_work if fixed_hole else 0.,
        external_angular=direct['dj'] if fixed_hole else 0.,
        horizon_species=absorbed_species, horizon_invariant=absorbed_k,
        escaped_species=p.fraction*loss['species_flux'],
        escaped_invariant=p.fraction*loss['invariant_flux'],
        escaped_angular=p.fraction*loss['angular_flux'], escaped_energy=escaping_energy,
        direct_species=direct_species, nonresonant_species=factor*ingoing['species_flux'],
        horizon_area_driver=dm-direct['omega']*direct['dj'])


def evolve_spin(model, center, escape, horizon, initial_wave, *, duration=500000., direct_scale=1.,
                conversion=True, tolerance=2e-9, step_factor=2., samples=1025,
                wave_scale=None, progress=None, compiled=False, initial_state=None,
                initial_time=0., initial_conversion=0., quadratic_transverse=False,
                transverse_limit=1e-8, frame_shift=None, fixed_hole=False):
    size, p = model.size, model.parent
    scale = np.ones(size) if wave_scale is None else np.asarray(wave_scale, dtype=float)
    if scale.shape != (size,) or np.any(scale <= 0) or not np.all(np.isfinite(scale)):
        raise ValueError('Require finite positive orbital scales')
    initial = np.zeros(size+14+2*fixed_hole, dtype=complex)
    initial[:size] = np.asarray(initial_wave)/scale
    initial[size:size+2] = [1., p.spin]
    if initial_state is not None:
        physical = np.asarray(initial_state, dtype=complex)
        if fixed_hole and physical.shape == (size+14,):
            physical = np.r_[physical, 0., 0.]
        if physical.shape != initial.shape or not np.isfinite(physical).all() or np.any(physical[size:].imag):
            raise ValueError('Require a complete physical state and real BH/reservoir variables')
        if not np.array_equal(physical[:size], initial_wave):
            raise ValueError('The initial wave must match the physical continuation state')
        initial = physical.copy()
        initial[:size] /= scale
    options = dict(conversion=conversion, direct_scale=direct_scale, fixed_hole=fixed_hole)
    shift = np.zeros(size) if frame_shift is None else np.asarray(frame_shift, dtype=float)
    charges = np.column_stack([np.ones(size), model.invariant, model.magnetic])
    if shift.shape != (size,) or not np.isfinite(shift).all():
        raise ValueError('Require one finite phase frequency per orbital')
    if max(abs(shift-charges@np.linalg.lstsq(charges, shift, rcond=None)[0])) > 1e-12:
        raise ValueError('The phase frame must be generated by conserved charges')
    if quadratic_transverse and not compiled:
        raise ValueError('The quadratic transverse dispersion requires the compiled implementation')
    angular_slots = np.r_[model.upper, model.lower]
    if quadratic_transverse and (not 0 < transverse_limit <= 1e-6
            or sum(abs(initial[:size][angular_slots]*scale[angular_slots])**2) >= transverse_limit):
        raise ValueError('Start below a dilute transverse limit, at most 1e-6')
    fast_rhs = None
    if compiled:
        from .research_flavor_compiled import CompiledSpinRates
        fast_rhs = CompiledSpinRates(model, center, escape, horizon, wave_scale=scale,
            quadratic_transverse=quadratic_transverse, frame_shift=shift, **options)
    evaluations = 0
    def rhs(t, y):
        nonlocal evaluations
        evaluations += 1
        if progress is not None and evaluations % 20000 == 0:
            progress(float(t))
        if fast_rhs is not None:
            return fast_rhs(t, y)
        r = spin_rates(model, center, escape, horizon, y[:size]*scale,
                       float(y[size].real), float(y[size+1].real), **options)
        result = np.r_[r['dz']/scale+1j*shift*y[:size], r['dm'], r['dj'], r['horizon_species'], r['horizon_invariant'],
            r['escaped_species'], r['escaped_invariant'], r['escaped_angular'], r['escaped_energy'],
            r['direct_species'], r['nonresonant_species']]
        return np.r_[result, r['external_energy'], r['external_angular']] if fixed_hole else result
    eigenvalues = np.linalg.eigvals(model.operator(center)['matrix'])
    times = np.linspace(initial_time, initial_time+duration, samples)
    def dilute_boundary(t, y):
        return transverse_limit-sum(abs(y[angular_slots]*scale[angular_slots])**2)
    dilute_boundary.terminal = True
    dilute_boundary.direction = -1
    solved = solve_ivp(rhs, (initial_time, initial_time+duration), initial, method='DOP853', t_eval=times,
        rtol=tolerance, atol=1e-13, max_step=step_factor/max(abs(eigenvalues)),
        events=dilute_boundary if quadratic_transverse else None)
    if not solved.success:
        raise ArithmeticError(solved.message)
    if solved.status == 1 and solved.t[-1] != solved.t_events[0][-1]:
        solved.t = np.r_[solved.t, solved.t_events[0][-1]]
        solved.y = np.column_stack([solved.y, solved.y_events[0][-1]])
    times = solved.t
    z, mass, angular = scale[:, None]*solved.y[:size], solved.y[size].real, solved.y[size+1].real
    z *= np.exp(-1j*shift[:, None]*(times-initial_time))
    reservoir, population = solved.y[size+2:].real, abs(z)**2
    rows = [spin_rates(model, center, escape, horizon, w, m, j, **options)
            for w, m, j in zip(z.T, mass, angular)]
    energy = np.array([r['terms']['energy'] for r in rows])+reservoir[7]
    number = np.sum(population, axis=0)+np.sum(reservoir[[0, 1, 3, 4]], axis=0)
    invariant = model.invariant@population+reservoir[2]+reservoir[5]
    total_angular = angular+p.fraction/p.alpha*(model.magnetic@population+reservoir[6])
    external_energy = reservoir[12] if fixed_hole else np.zeros(len(times))
    external_angular = reservoir[13] if fixed_hole else np.zeros(len(times))
    energy += external_energy
    total_angular += external_angular
    inclusive_b = sum(population[model.stride:])+reservoir[1]+reservoir[4]
    conversion_amount = initial_conversion+inclusive_b-inclusive_b[0]
    upper = population[model.upper].sum(axis=0)
    return dict(**options, compiled=compiled, quadratic_transverse=quadratic_transverse,
        transverse_diagnostics=fast_rhs.transverse_diagnostics if fast_rhs is not None else None,
        transverse_limit=transverse_limit if quadratic_transverse else None,
        stop_reason='transverse_limit' if solved.status == 1 else 'requested_time',
        actual_duration=float(times[-1]-initial_time),
        duration=duration, initial_time=initial_time, frame_shift=shift.tolist(),
        initial_conversion=initial_conversion, tolerance=tolerance, step_factor=step_factor,
        samples=len(times), requested_samples=samples, evaluations=solved.nfev, wave_scale=scale.tolist(),
        final_state_real=np.r_[z[:, -1], solved.y[size:, -1]].real.tolist(),
        final_state_imag=np.r_[z[:, -1], solved.y[size:, -1]].imag.tolist(),
        initial_number=float(sum(population[:, 0])), final_mass=float(mass[-1]),
        final_angular=float(angular[-1]), final_spin=float(angular[-1]/mass[-1]**2),
        final_upper=float(upper[-1]), final_circular_gain=float(upper[-1]/upper[0]) if upper[0] else 0.,
        net_conversion_to_B=float(conversion_amount[-1]), maximum_conversion_to_B=float(max(conversion_amount)),
        final_horizon_species=reservoir[:2, -1].tolist(), final_direct_species=reservoir[8:10, -1].tolist(),
        final_external_energy=float(external_energy[-1]), final_external_angular=float(external_angular[-1]),
        maximum_energy_balance_error=float(max(abs(energy-energy[0]))),
        maximum_number_balance_error=float(max(abs(number-number[0]))),
        maximum_invariant_balance_error=float(max(abs(invariant-invariant[0]))),
        maximum_angular_balance_error=float(max(abs(total_angular-total_angular[0]))),
        minimum_direct_area_driver=min(r['direct']['area_driver'] for r in rows),
        maximum_direct_area_identity_error=max(abs(r['direct']['area_driver']-r['direct']['expected_area_driver']) for r in rows),
        minimum_horizon_area_driver=min(r['horizon_area_driver'] for r in rows),
        history=dict(time=times.tolist(), amplitudes_real=z.real.T.tolist(), amplitudes_imag=z.imag.T.tolist(),
            population=population.T.tolist(), mass=mass.tolist(), angular=angular.tolist(),
            horizon_species=reservoir[:2].T.tolist(), escaped_species=reservoir[3:5].T.tolist(),
            reservoirs=reservoir.T.tolist(),
            direct_species=reservoir[8:10].T.tolist(), nonresonant_species=reservoir[10:12].T.tolist(),
            conversion_to_B=conversion_amount.tolist(), energy_balance=energy.tolist(),
            external_energy=external_energy.tolist(), external_angular=external_angular.tolist(),
            horizon_omega=[r['direct']['omega'] for r in rows],
            effective_horizon_omega=[r['direct']['effective_omega'] for r in rows],
            horizon_area_driver=[r['horizon_area_driver'] for r in rows]))
