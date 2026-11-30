"""Fixed-action radial reduction of the scalar conversion Hamiltonian.

The two 211 phases are removed with the N and K symmetries. The remaining
311 amplitudes are canonical coordinates, as follows by reducing the
original sum of occupation times phase differentials at fixed N and K.
This construction freezes the hole and omits dissipative reservoirs.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
PARENT_CHANGES = np.array([[-3., -2.], [2., 1.]])


def cubic_orbit_action(amplitude, frequency, cubic, source, *, order=96):
    """Frozen orbit area/pi after a downward chirp, when it encloses the origin.

    For frequency <= 0 and cubic <= 0, negative energy gives exactly one
    positive contour radius per polar angle. This avoids selecting among
    the multiple contours that can exist before the fold.
    """
    energy = (frequency*abs(amplitude)**2+.5*cubic*abs(amplitude)**4
              +2*(np.conj(source)*amplitude).real)
    if (frequency > 0 or cubic > 0 or frequency == cubic == 0 or energy >= 0
            or order < 8 or not np.isfinite([energy, frequency, cubic, source]).all()):
        raise ValueError('Require a negative-energy orbit after the downward crossing')
    nodes, weights = leggauss(order)
    phases = np.exp(1j*np.pi*(nodes+1))
    radii = []
    for phase in phases:
        forcing = 2*(np.conj(source)*phase).real
        def residual(radius):
            return frequency*radius**2+.5*cubic*radius**4+forcing*radius-energy
        upper = max(2*abs(amplitude), 1e-8)
        while residual(upper) > 0:
            upper *= 2
        radii.append(brentq(residual, 0., upper, xtol=1e-14))
    return float(np.dot(weights, np.square(radii))/2)


def radial_state(model, population, radial):
    population, radial = np.asarray(population), np.asarray(radial, dtype=complex)
    if population.shape != (2,) or radial.shape != (2,):
        raise ValueError('Require two parent populations and two radial amplitudes')
    remaining = population+PARENT_CHANGES@abs(radial)**2
    if not np.isfinite(remaining).all() or np.any(remaining <= 0):
        raise ValueError('The reduced coordinate exhausts a parent')
    state = np.zeros(model.size, dtype=complex)
    state[[0, model.stride]] = np.sqrt(remaining)
    state[[1, model.stride+1]] = radial
    return state


def reduced_radial_energy(model, population, radial, mass, angular, *, conversion=True):
    """Pull back the rotating energy and its complex canonical gradient."""
    state = radial_state(model, population, radial)
    parents = np.array([0, model.stride])
    terms = model.energy_terms(state, mass, angular=angular, conversion=conversion)
    gradient = terms['gradient']
    chemical = (gradient[parents]/state[parents]).real
    reduced = gradient[parents+1]+radial*(PARENT_CHANGES.T@chemical)
    return terms['rotating'], reduced


def bright_coefficients(model, population, mass, angular, *, radii=(1e-6, 3e-6, 1e-5, 3e-5, 1e-4),
                        step=1e-4, phases=8):
    """Extract an unfit-to-history local driven cubic-oscillator model.

    Phase averaging removes the forcing harmonics from the nonlinear
    frequency. The cubic coefficient is extrapolated to zero action;
    finite-action values are retained to expose the truncation error.
    """
    radii = np.asarray(radii, dtype=float)
    if not np.isfinite(step) or step <= 0 or phases < 4 or len(radii) < 2 or np.any(radii <= 0) or not np.isfinite(radii).all():
        raise ValueError('Require a positive derivative step, phases and finite positive actions')
    def gradient(q):
        return reduced_radial_energy(model, population, q, mass, angular)[1]
    eye = np.eye(2)*step
    def derivative(q):
        return (8*(gradient(q/2)-gradient(-q/2))-(gradient(q)-gradient(-q)))/(6*step)
    real = np.column_stack([derivative(q) for q in eye])
    imaginary = np.column_stack([derivative(1j*q)/1j for q in eye])
    normal, anomalous = (real+imaginary)/2, (real-imaginary)/2
    values, vectors = np.linalg.eigh((normal+normal.conj().T)/2)
    index = int(np.argmin(abs(values)))
    vector = vectors[:, index]
    vector *= np.exp(-1j*np.angle(vector[np.argmax(abs(vector))]))
    source = np.vdot(vector, gradient(np.zeros(2, dtype=complex)))
    angles = np.exp(2j*np.pi*np.arange(phases)/phases)
    rows = []
    for radius in radii:
        amplitude = np.sqrt(radius)
        frequencies = [np.vdot(vector, gradient(vector*amplitude*phase))/phase/amplitude
                       for phase in angles]
        mean = np.mean(frequencies)
        rows.append(dict(action=float(radius), frequency=float(mean.real),
            imaginary_residual=float(mean.imag), cubic_estimate=float((mean.real-values[index])/radius)))
    actions = np.array([r['action'] for r in rows])
    frequencies = np.array([r['frequency'] for r in rows])
    fit = np.polynomial.polynomial.polyfit(actions, (frequencies-values[index])/actions, 1)
    return dict(frequency=float(values[index]), cubic=float(fit[0]), quintic=float(fit[1]),
        source_real=float(source.real), source_imag=float(source.imag),
        vector_real=vector.real.tolist(), vector_imag=vector.imag.tolist(),
        other_frequency=float(values[1-index]), anomalous_norm=float(np.linalg.norm(anomalous)),
        hermiticity_error=float(np.linalg.norm(normal-normal.conj().T)),
        frequency_samples=rows, step=step, phases=phases)
