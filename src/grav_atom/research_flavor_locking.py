"""Fast gravitational pair vertex at threshold and its orbital normalization."""
import math

import numpy as np
from scipy.integrate import quad


METRIC = np.diag([1., -1., -1., -1.])
I211 = 3/(1024*math.pi)


def annihilation_vertex(p, k, mass):
    """Two incoming on-shell scalars; the overall vertex is -i*kappa*B/2."""
    p, k = np.asarray(p), np.asarray(k)
    return np.outer(p, k)+np.outer(k, p)-METRIC*(p@METRIC@k+mass**2)


def graviton_contraction(left, right):
    return float(np.sum(left*(METRIC@right@METRIC))
                 -.5*np.trace(METRIC@left)*np.trace(METRIC@right))


def threshold_matching(mass=1., gravity=1.):
    p = np.array([mass, 0., 0., 0.])
    vertex = annihilation_vertex(p, p, mass)
    contraction = graviton_contraction(vertex, vertex)
    amplitude = -32*math.pi*gravity*contraction/(16*mass**2)
    # Four external NR normalization factors, then the 2!*2! vertex factor.
    contact = amplitude/(16*mass**2)
    return dict(contraction=contraction, amplitude=amplitude,
                lagrangian_coefficient=contact,
                ward_residual=float(np.max(np.abs((2*p)@METRIC@vertex))))


def orbital_overlap():
    """Independent radial and polar integrals, with a_B=1."""
    radial = quad(lambda r: r**6*math.exp(-2*r)/576, 0., np.inf,
                  epsabs=2e-13)[0]
    angular = 2*math.pi*quad(lambda x: (3/(8*math.pi))**2*(1-x*x)**2,
                            -1., 1., epsabs=2e-13)[0]
    return radial*angular


def classical_fast_matching(mass=1., gravity=1.):
    """Eliminate the homogeneous spatial metric at frequency 2*mass.

    L_grav=-3*dot(Psi)^2/(8*pi*G), L_int=-3*Psi*pressure.
    pressure_-2m=-mass*S/2 and Psi_-2m=pi*G*S/(2*mass).
    Half the averaged source coupling is the on-shell effective Lagrangian.
    """
    pressure = -mass/2
    metric = 4*math.pi*gravity*pressure/(-(2*mass)**2)
    return dict(metric_per_pair=metric, lagrangian_coefficient=-3*metric*pressure)
