from pathlib import Path
import os
import sys
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
from grav_atom.research_flavor_current import conversion_current


def snapshot_diagnostics(model, center, escape, horizon, history, conversion):
    population = np.array(history['population'])
    radial = population[:, [1, 7]].sum(axis=1)
    snapshots = []
    for index in np.unique(np.r_[np.linspace(0, len(population)-1, 17, dtype=int), np.argmax(radial)]):
        wave = np.array(history['amplitudes_real'][index])+1j*np.array(history['amplitudes_imag'][index])
        m, j = history['mass'][index], history['angular'][index]
        terms = model.energy_terms(wave, m, angular=j, conversion=conversion)
        spectrum = escape.spectrum(wave, m, center, terms=terms, conversion=conversion)
        snapshots.append(dict(time=history['time'][index],
            current=conversion_current(model, center, escape, horizon, wave, m, j, conversion=conversion),
            escaping_number_flux=float(model.parent.fraction*sum(spectrum['channel_fluxes'])),
            escaping_spectrum={key: spectrum[key] for key in (
                'mean_energy', 'mean_relative_shift', 'relative_source_bandwidth')}))
    return snapshots
