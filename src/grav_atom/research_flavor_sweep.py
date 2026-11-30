"""Stationary 211 background and radial overlap integrals for pair conversion."""
import math
import numpy as np
from scipy.linalg import eigh
from scipy.special import eval_legendre, gammaln, lpmv
from .research_collective_mode import (
    RadialGrid, make_sector, stationary_parent, hartree, background_fields)


class PairBackground:
    def __init__(self, size=24, order=40, angular_order=24, ells=(1, 3), outer=512.):
        if not ells or ells[0] != 1 or any(ell % 2 != 1 for ell in ells):
            raise ValueError('Require the odd-parity m=1 sector including ell=1')
        self.grid = RadialGrid(order)
        if outer not in (256., 512., 1024.):
            raise ValueError('Require an outer radial panel boundary')
        if outer == 1024.:
            nodes, radial_weights = np.polynomial.legendre.leggauss(order)
            self.grid.half = np.append(self.grid.half, 256.)
            self.grid.r = np.r_[self.grid.r, 768.+256.*nodes]
            self.grid.w = np.r_[self.grid.w, 256.*radial_weights]
        panels = int(np.sum(np.cumsum(2*self.grid.half) <= outer))
        self.grid.panels = panels
        self.grid.half = self.grid.half[:panels]
        self.grid.r, self.grid.w = self.grid.r[:panels*order], self.grid.w[:panels*order]
        self.sector = make_sector(self.grid, 1, ells, size=size)
        polar, weights = np.polynomial.legendre.leggauss(angular_order)
        self.polar_weights = 2*math.pi*weights
        self.zonal = {rank: math.sqrt((2*rank+1)/(4*math.pi))*eval_legendre(rank, polar)
                      for rank in range(0, 2*max(ells)+1, 2)}
        self.angular = {ell: math.sqrt((2*ell+1)/(4*math.pi)*
            math.exp(gammaln(ell)-gammaln(ell+2)))*lpmv(1, ell, polar)
            for ell in self.sector.ls}
        self.weights = np.outer(self.grid.w*self.grid.r**2, 2*math.pi*weights)

    def wave(self, fields):
        return sum(np.outer(fields[ell], self.angular[ell]) for ell in self.sector.ls)

    def gravitational_products(self, modes):
        """Direct and exchange energy coefficients in the same projected basis."""
        weights = self.grid.w*self.grid.r**2
        direct = np.zeros((2, 2))
        exchange = 0.
        for rank, zonal in self.zonal.items():
            projected = [(mode*mode)@(self.polar_weights*zonal) for mode in modes]
            potentials = [self.grid.potential(density, rank) for density in projected]
            factor = 4*math.pi/(2*rank+1)
            for i in (0, 1):
                for j in (0, 1):
                    direct[i, j] += factor*np.dot(weights*projected[i], potentials[j])
            mixed = (modes[0]*modes[1])@(self.polar_weights*zonal)
            exchange += factor*np.dot(weights*mixed, self.grid.potential(mixed, rank))
        j0, j1, j2 = direct[0, 0], .5*(direct[0, 1]+direct[1, 0]), direct[1, 1]
        matrix = -np.array([[j0, j0, j1], [j0, j0, j1+exchange], [j1, j1+exchange, j2]])
        reaction = np.array([-2., 1., 1.])
        return dict(direct=direct.tolist(), exchange=float(exchange), matrix=matrix.tolist(),
            reciprocity_error=float(abs(direct[0, 1]-direct[1, 0])),
            reaction_detuning_derivative=float(reaction@matrix@reaction),
            positive_density_distance=float(j0+j2-2*j1))

    def calculate(self, fraction):
        parent = stationary_parent(self.grid, self.sector, fraction)
        operator = self.sector.h0+fraction*hartree(self.grid, self.sector, parent['potential'])
        energies, vectors = eigh(operator)
        modes = [self.wave(background_fields(self.sector, vectors[:, j])) for j in (0, 1)]
        pump = self.wave(parent['fields'])
        overlap = float(np.sum(self.weights*pump*pump*modes[0]*modes[1]))
        self_overlap = float(np.sum(self.weights*pump**4))
        return dict(fraction=fraction, parent_energy=parent['chemical'],
            daughter_energies=energies[:2].tolist(),
            binding_gap=float(energies[0]+energies[1]-2*parent['chemical']),
            pair_overlap=overlap, pair_coefficient=1.5*math.pi*abs(overlap),
            self_coefficient=1.5*math.pi*self_overlap,
            gravitational_products=self.gravitational_products(modes),
            norm=float(np.sum(self.weights*pump*pump)), residual=parent['residual'],
            ground_frequency_difference=float(energies[0]-parent['chemical']),
            basis_overlap_error=self.sector.overlap_error)
