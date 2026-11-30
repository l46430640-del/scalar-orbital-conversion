"""Scalar escape from a dressed 211 cloud and its cloud-mass derivative.

The emitted wave uses a Coulomb charge 1+epsilon. Only the short-range
normal interaction is treated in the Born derivative. A separate
iteration includes the closed conjugate partner for finite fractions.
Both calculations use the same conservative Newtonian energy functional.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
import mpmath as mp
import numpy as np
from scipy.integrate import solve_ivp
from .research_collective_mode import angular


@dataclass
class Field:
    m: int
    values: dict
    derivatives: dict | None


def vector_angle(left_l, left_m, right_l, right_m):
    root = math.sqrt(2*math.pi/3)
    minus = angular(left_l, left_m, right_l, right_m, 1, -1)
    plus = angular(left_l, left_m, right_l, right_m, 1, 1)
    zero = angular(left_l, left_m, right_l, right_m, 1, 0)
    return np.array([root*(minus-plus), 1j*root*(minus+plus),
                     math.sqrt(4*math.pi/3)*zero])


def momentum(grid, left, right):
    """Cartesian matrix element <left|p|right>, with an adjoint fallback."""
    if right.derivatives is None:
        if left.derivatives is None:
            raise ValueError('One momentum leg must have a radial derivative')
        return momentum(grid, right, left).conj()
    value = np.zeros(3, dtype=complex)
    for l, wave in left.values.items():
        for a, radial in right.values.items():
            angle = vector_angle(l, left.m, a, right.m)
            if not np.any(angle):
                continue
            gradient = right.derivatives[a]+(a*(a+1)+2-l*(l+1))/2*radial/grid.r
            value += -1j*angle*np.vdot(wave, grid.w*grid.r**2*gradient)
    return value


def contraction(grid, i, j, final, output_ls, *, mass_product=1.):
    """One ordered canonical gravitational contraction, linear in i,j,final*.

    The constituent mass product multiplies gravity, not central recoil.
    """
    output_m = i.m+j.m-final.m
    result = {l: np.zeros(len(grid.r), dtype=complex) for l in output_ls}
    order = i.m-final.m
    for rank in range(abs(order), max(i.values)+max(final.values)+1):
        density = np.zeros(len(grid.r), dtype=complex)
        for li, vi in i.values.items():
            for lk, vk in final.values.items():
                density += angular(li, i.m, lk, final.m, rank, order)*vi*vk.conj()
        if not np.any(density):
            continue
        lower_integrand = grid.r**(rank+2)*density
        below = grid.cumulative(lower_integrand)[0]
        below[:grid.order] = (2*grid.half[0]*regular_origin_integral(grid.order, 2*rank+2)
                               @lower_integrand[:grid.order])
        above = grid.cumulative(grid.r**(1-rank)*density)[1]
        potential = -4*math.pi/(2*rank+1)*(below/grid.r**(rank+1)+grid.r**rank*above)
        for l in output_ls:
            for lj, vj in j.values.items():
                result[l] += mass_product*angular(l, output_m, lj, j.m, rank, order)*potential*vj
    dipole = momentum(grid, final, i)
    if np.any(dipole):
        if j.derivatives is None:
            raise ValueError('The local recoil leg needs a derivative')
        for l in output_ls:
            for lj, vj in j.values.items():
                coefficient = -1j*np.dot(dipole, vector_angle(l, output_m, lj, j.m))
                if coefficient:
                    gradient = j.derivatives[lj]+(lj*(lj+1)+2-l*(l+1))/2*vj/grid.r
                    result[l] += coefficient*gradient
    return result


@lru_cache(maxsize=160)
def _regular_coulomb_solution(l, energy, charge, inner, outer, tolerance):
    """Reuse a bounded set of regular waves on different source grids."""
    k = math.sqrt(2*energy)
    def equation(r, y):
        return np.array([y[1], (l*(l+1)/r**2-2*charge/r-k*k)*y[0]])
    with mp.workdps(30):
        regular = lambda r: mp.coulombf(l, -charge/k, k*r)
        initial = float(regular(inner))
        slope = float(mp.diff(regular, inner)/regular(inner))
    solution = solve_ivp(equation, (inner, outer), [1., slope], method='DOP853',
        rtol=tolerance, atol=tolerance/100, dense_output=True)
    if not solution.success:
        raise ArithmeticError(solution.message)
    return initial, solution.sol


def coulomb_waves(grid, ls, energy, charge=1., *, outgoing=False, tolerance=2e-11):
    """Coulomb waves from endpoint special functions and a real radial ODE."""
    if energy <= 0 or charge <= 0:
        raise ValueError('This diagnostic requires an open attractive Coulomb channel')
    k = math.sqrt(2*energy)
    result = {}
    inner, outer = min(1e-5, grid.r[0]/2), float(2*np.sum(grid.half))
    for l in ls:
        def equation(r, y):
            return np.array([y[1], (l*(l+1)/r**2-2*charge/r-k*k)*y[0]])
        initial, solution = _regular_coulomb_solution(l, energy, charge, inner, outer, tolerance)
        f, df = initial*solution(grid.r)
        row = dict(regular=f, normalized=math.sqrt(2/(math.pi*k))*f/grid.r)
        if outgoing:
            with mp.workdps(30):
                irregular = lambda r: mp.coulombg(l, -charge/k, k*r)
                right, slope = float(irregular(outer)), float(mp.diff(irregular, outer))
            back = solve_ivp(equation, (outer, inner), [right, slope], method='DOP853',
                rtol=tolerance, atol=tolerance/100, dense_output=True)
            if not back.success:
                raise ArithmeticError(back.message)
            g, dg = back.sol(grid.r)
            # Propagating F inward would mix roundoff into the singular solution.
            o, do = g+1j*f, dg+1j*df
            row.update(outgoing=o,
                wronskian_relative_error=float(np.max(np.abs((f*do-df*o)/(-k)-1))))
        result[l] = row
    return result


@lru_cache(maxsize=32)
def regular_origin_integral(order, power):
    """Integrate x**power times a Gauss interpolant without endpoint cancellation."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    x, w = (nodes+1)/2, weights/2
    barycentric = (-1.)**np.arange(order)*np.sqrt((1-nodes**2)*weights)
    matrix = np.empty((order, order))
    for i, upper in enumerate(x):
        sample = upper*x
        cardinal = barycentric[None, :]/(sample[:, None]-x[None, :])
        cardinal /= np.sum(cardinal, axis=1)[:, None]
        matrix[i] = upper*(w*sample**power)@cardinal/x**power
    return matrix


def continuum_projection(grid, source, waves):
    return {l: np.dot(grid.w*grid.r**2*waves[l]['normalized'], s)
            for l, s in source.items()}
