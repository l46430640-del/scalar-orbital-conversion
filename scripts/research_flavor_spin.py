from pathlib import Path
import os
import sys
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from grav_atom.research_flavor_dispersion import ShellDispersion
from grav_atom.research_flavor_escape import ShellEscape
from grav_atom.research_flavor_feedback import prepare_center
from grav_atom.research_flavor_horizon import ShellHorizon
from grav_atom.research_flavor_spin import SpinningHole, KerrPoleSurface
from grav_atom.research_flavor_sweep import PairBackground


def saved_kerr_ranges(entry):
    configuration = entry.get('correction', {}).get('configuration', {})
    return dict(alpha=entry.get('alpha', .08), fraction=entry.get('fraction', .032),
        **{key: configuration[key] for key in ('mass_range', 'angular_range', 'radial_mobility')
           if key in configuration})


def build_model(*, refined=False, deficit=None, open_energy_scale=1.,
                mass_range=(.9998, 1.003), angular_range=None, postnewtonian='off',
                alpha=.08, fraction=.032, radial_mobility=False):
    background = PairBackground(order=64 if refined else 40, angular_order=40 if refined else 24)
    original, center = prepare_center(background, alpha, fraction, .01)
    model = SpinningHole(background, alpha, fraction, original.deficit+1.06e-7 if deficit is None else deficit)
    if postnewtonian != 'off':
        from grav_atom.research_flavor_postnewtonian import RadialPNHamiltonian
        model.radial_pn = RadialPNHamiltonian(mode=postnewtonian, order=64 if refined else 40)
    model.kerr_surface = KerrPoleSurface(model, truncation=6400 if refined else 3200,
        mass_range=mass_range, angular_range=angular_range,
        nodes=7 if refined else 5, degree=4 if refined else 3,
        angular_nodes=6 if refined else 4, angular_degree=4 if refined else 3,
        angular_lmax=16 if refined else 12, radial_mobility=radial_mobility)
    validation = model.kerr_surface.validate(truncation=12800 if refined else 6400)
    model.dispersion = ShellDispersion(model, center, retained_response=True,
        closed_size=40 if refined else 28, tolerance=3e-12 if refined else 2e-11,
        compression_tolerance=1e-14, open_energy_scale=open_energy_scale)
    escape = ShellEscape(model, center, energy_scale=open_energy_scale)
    horizon = ShellHorizon(model, center)
    return model, center, escape, horizon, validation
