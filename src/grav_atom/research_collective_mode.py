"""Projected Schrodinger-Poisson modes with central recoil.

The conservative background and Bogoliubov operator follow the same
Newtonian energy functional. Horizon absorption is a first-order flux
functional, not a resolved Kerr inner region. Length/time units are a_B
and 1/E_B. The cloud mass fraction is the nonlinear coupling.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np
from scipy.linalg import eigh
from scipy.special import eval_genlaguerre, gammaln
from sympy.physics.wigner import gaunt


@lru_cache(maxsize=None)
def angular(left_l, left_m, right_l, right_m, rank, order):
    """Integral Y_left* Y_right Y_rank, in Condon-Shortley convention."""
    if left_m != right_m+order:
        return 0.
    return float((-1)**left_m*gaunt(
        left_l, right_l, rank, -left_m, right_m, order))


class RadialGrid:
    def __init__(self, order=40):
        if not isinstance(order, int) or not 12 <= order <= 128:
            raise ValueError('Require 12 to 128 Gauss points per radial panel')
        nodes, weights = np.polynomial.legendre.leggauss(order)
        vandermonde = np.polynomial.legendre.legvander(nodes, order)
        integral = np.empty((order, order))
        integral[:, 0] = nodes+1
        for k in range(1, order):
            integral[:, k] = (vandermonde[:, k+1]-vandermonde[:, k-1])/(2*k+1)
        cardinal = vandermonde[:, :order].T*((2*np.arange(order)+1)/2)[:, None]
        self.local_lower = integral@(cardinal*weights[None, :])
        self.local_upper = weights[None, :]-self.local_lower
        edges = np.array([0., .5, 1., 2., 4., 8., 16., 32., 64., 128., 256., 512.])
        self.half = np.diff(edges)/2
        self.r = ((edges[:-1]+edges[1:])[:, None]/2
                  +self.half[:, None]*nodes).ravel()
        self.w = (self.half[:, None]*weights).ravel()
        self.order = order
        self.panels = len(self.half)
        self.weights = weights

    def cumulative(self, values):
        """Spectral partial integrals within each Gauss panel."""
        values = np.asarray(values)
        scalar = values.ndim == 1
        values = values[:, None] if scalar else values
        panels = values.reshape(self.panels, self.order, -1)
        totals = np.einsum('i,pij,p->pj', self.weights, panels, self.half)
        below = np.vstack([np.zeros_like(totals[:1]), np.cumsum(totals, axis=0)[:-1]])
        above = np.vstack([np.cumsum(totals[::-1], axis=0)[::-1][1:],
                           np.zeros_like(totals[:1])])
        lower = (np.einsum('ik,pkj,p->pij', self.local_lower, panels, self.half)
                 +below[:, None, :]).reshape(len(self.r), -1)
        upper = (np.einsum('ik,pkj,p->pij', self.local_upper, panels, self.half)
                 +above[:, None, :]).reshape(len(self.r), -1)
        return (lower[:, 0], upper[:, 0]) if scalar else (lower, upper)

    def potential(self, density, rank):
        scalar = density.ndim == 1
        radius = self.r if scalar else self.r[:, None]
        lower = self.cumulative(radius**(rank+2)*density)[0]
        upper = self.cumulative(radius**(1-rank)*density)[1]
        return lower/radius**(rank+1)+radius**rank*upper


@dataclass
class Sector:
    m: int
    ls: tuple
    size: int
    functions: dict
    derivatives: dict
    h0: np.ndarray
    overlap_error: float
    origin: np.ndarray

    def block(self, index):
        return slice(index*self.size, (index+1)*self.size)


def make_sector(grid, m, ls, size=20, decay=.5):
    if (not isinstance(size, int) or not 4 <= size <= 48
            or not np.isfinite(decay) or decay <= 0
            or not ls or len(set(ls)) != len(ls)
            or any(not isinstance(l, int) or l < abs(m) for l in ls)):
        raise ValueError('Invalid radial basis or angular sector')
    radius, weights = grid.r, grid.w
    functions, derivatives = {}, {}
    h0 = np.zeros((len(ls)*size, len(ls)*size))
    origin = np.zeros(len(ls)*size)
    error = 0.
    x = 2*decay*radius
    for index, l in enumerate(ls):
        norm = (2*decay)**1.5*np.exp(
            .5*(gammaln(np.arange(size)+1)-gammaln(np.arange(size)+2*l+3)))
        lag = np.column_stack([eval_genlaguerre(n, 2*l+2, x) for n in range(size)])
        dlag = np.column_stack([np.zeros_like(x) if n == 0 else
            -eval_genlaguerre(n-1, 2*l+3, x) for n in range(size)])
        prefactor = x[:, None]**l*np.exp(-x[:, None]/2)*norm[None, :]
        functions[l] = f = prefactor*lag
        derivatives[l] = df = prefactor*(2*decay*dlag
                                       +(l/radius[:, None]-decay)*lag)
        overlap = f.T@((weights*radius**2)[:, None]*f)
        error = max(error, float(np.max(np.abs(overlap-np.eye(size)))))
        block = slice(index*size, (index+1)*size)
        h0[block, block] = (.5*df.T@((weights*radius**2)[:, None]*df)
            +f.T@((weights*(l*(l+1)/2-radius))[:, None]*f))
        if l == 0:
            origin[block] = norm*np.exp(gammaln(np.arange(size)+3)
                                      -gammaln(np.arange(size)+1)-gammaln(3))
    return Sector(m, tuple(ls), size, functions, derivatives, h0, error, origin)


def background_fields(sector, coefficients):
    return {l: sector.functions[l]@coefficients[sector.block(i)]
            for i, l in enumerate(sector.ls)}


def density_potential(grid, parent, fields, contact=0.):
    """Gravity plus contact*density in units of the cloud coupling times E_B."""
    result = {}
    for rank in range(0, 2*max(parent.ls)+1, 2):
        density = np.zeros_like(grid.r)
        for left in parent.ls:
            for right in parent.ls:
                coefficient = angular(left, parent.m, right, parent.m, rank, 0)
                if coefficient:
                    density += coefficient*fields[left]*fields[right]
        result[rank] = (-4*math.pi/(2*rank+1)*grid.potential(density, rank)
                        +contact*density)
    return result


def hartree(grid, sector, potentials):
    result = np.zeros_like(sector.h0)
    weights = grid.w*grid.r**2
    for i, left in enumerate(sector.ls):
        for j, right in enumerate(sector.ls):
            potential = sum(angular(left, sector.m, right, sector.m, rank, 0)*value
                            for rank, value in potentials.items())
            result[sector.block(i), sector.block(j)] = (
                sector.functions[left].T@((weights*potential)[:, None]
                                         *sector.functions[right]))
    return (result+result.T)/2


def stationary_parent(grid, sector, fraction, tolerance=2e-13, max_iterations=80,
                      *, contact=0.):
    if not np.isfinite(fraction) or not 0 <= fraction <= .2:
        raise ValueError('Require cloud mass fraction between zero and 0.2')
    if not np.isfinite(contact):
        raise ValueError('Require a finite contact coupling')
    _, vectors = eigh(sector.h0)
    coefficients = vectors[:, 0]
    for iteration in range(max_iterations):
        fields = background_fields(sector, coefficients)
        potential = density_potential(grid, sector, fields, contact)
        operator = sector.h0+fraction*hartree(grid, sector, potential)
        values, vectors = eigh(operator)
        new = vectors[:, 0]
        if np.dot(new, coefficients) < 0:
            new *= -1
        difference = np.linalg.norm(new-coefficients)
        coefficients = new
        if difference < tolerance:
            break
    else:
        raise ArithmeticError('The projected parent did not converge')
    fields = background_fields(sector, coefficients)
    potential = density_potential(grid, sector, fields, contact)
    interaction = hartree(grid, sector, potential)
    chemical = float(coefficients@(sector.h0+fraction*interaction)@coefficients)
    return dict(coefficients=coefficients, fields=fields, potential=potential,
                chemical=chemical, iterations=iteration+1,
                residual=float(np.linalg.norm(
                    (sector.h0+fraction*interaction)@coefficients-chemical*coefficients)),
                energy=float(coefficients@(sector.h0+.5*fraction*interaction)@coefficients))
