"""Inclusive species currents and invariant conversion phases on saved states."""
import numpy as np
from .research_flavor_spin import spin_rates


def conversion_current(model, center, escape, horizon, z, mass, angular, *, conversion=True):
    row = spin_rates(model, center, escape, horizon, z, mass, angular, conversion=conversion)
    p, b = model.parent, slice(model.stride, model.size)
    ordinary = mass*model.ordinary(z)[1]
    if model.radial_pn is not None:
        slots = np.array([0, 1, model.stride, model.stride+1])
        ordinary[slots] += model.radial_pn.energy_gradient(z[slots], mass, p.alpha, p.fraction)['gradient']
    fast = p.alpha**2*mass**3*model.fast(z, conversion=conversion)[1]
    dispersion = (p.fraction*model.dispersion.energy_gradient(z, mass, conversion=conversion)['gradient']
                  if model.dispersion is not None else np.zeros_like(z))
    h = horizon.loss(z, mass, conversion=conversion)
    e = escape.loss(z, mass, conversion=conversion)
    horizon_scale = p.fraction*(1+np.sqrt(1-(angular/mass**2)**2))/(
        1+np.sqrt(1-(p.spin/mass**2)**2))
    def hamiltonian_current(gradient):
        return float(2*np.vdot(z[b], gradient[b]).imag)
    def reservoir_current(channel, scale):
        return float(scale*(2*np.vdot(z[b], channel['drift'][b]).real+channel['species_flux'][1]))
    components = dict(ordinary=hamiltonian_current(ordinary), fast=hamiltonian_current(fast),
        dispersion=hamiltonian_current(dispersion),
        horizon=reservoir_current(h, horizon_scale), escape=reservoir_current(e, p.fraction))
    total = float(2*np.vdot(z[b], row['dz'][b]).real
                  +row['horizon_species'][1]+row['escaped_species'][1])
    # Each pair in the B block contributes two B particles. The opposite
    # orientation is its Hermitian conjugate and is not counted again.
    i, j = model.pair_i, model.pair_j
    pairs = model.multiplicity*z[i]*z[j]
    species = np.asarray(model.fields.species)[i]
    contact = model.contact if conversion else model.same_species_contact
    channels = []
    for m in np.flatnonzero(species == 1):
        for n in np.flatnonzero(species == 0):
            if contact[m, n] != 0:
                value = -4*p.alpha**2*mass**3*float((pairs[m].conjugate()*contact[m, n]*pairs[n]).imag)
                channels.append(dict(a_pair=[int(i[n]), int(j[n])], b_pair=[int(i[m]), int(j[m])],
                                     current_to_b=value))
    slots = np.array([0, model.stride, model.stride+1])
    powers = np.array([2., -1., -1.])
    if np.any(z[slots] == 0):
        phase, phase_rate = None, None
    else:
        phase = float(np.angle(z[slots[0]]**2*z[slots[1]].conjugate()*z[slots[2]].conjugate()))
        phase_rate = float(powers@(row['dz'][slots]/z[slots]).imag)
    return dict(current_to_b=total, components=components,
        current_identity_error=total-sum(components.values()),
        pair_current_identity_error=components['fast']-sum(c['current_to_b'] for c in channels),
        fast_channels=channels, conversion_phase=phase, conversion_phase_rate=phase_rate,
        b311_population=float(abs(z[model.stride+1])**2),
        b311_population_rate=float(2*(z[model.stride+1].conjugate()*row['dz'][model.stride+1]).real))
