"""Self-consistent two-species Newtonian radial spectroscopy about populated 211 states."""

import numpy as np
from scipy.linalg import block_diag, eigh
from .research_collective_mode import (
    angular,
    background_fields,
    density_potential,
    hartree,
)


def collective_frequencies(grid, sector, charges, cloud, *, tolerance=2e-12):
    """Bohr energy units at the instantaneous hole mass; cloud = f*N_a/M."""
    q, cloud = np.asarray(charges), np.asarray(cloud)
    if q.shape != (2,) or cloud.shape != (2,) or min(q) <= 0 or min(cloud) < 0:
        raise ValueError(
            "Require two species with positive masses and nonnegative densities"
        )
    weights = grid.w * grid.r**2
    v = block_diag(
        *[s.T @ ((grid.w * grid.r)[:, None] * s) for s in sector.functions.values()]
    )
    h0 = [sector.h0 / a + (1 / a - a) * v for a in q]
    parent = [eigh(h)[1][:, 0] for h in h0]
    for iteration in range(64):
        fields = [background_fields(sector, p) for p in parent]
        potentials = [density_potential(grid, sector, u) for u in fields]
        total = {
            L: sum(q[a] * cloud[a] * potentials[a][L] for a in range(2))
            for L in potentials[0]
        }
        V = hartree(grid, sector, total)
        modes = [eigh(h + a * V) for h, a in zip(h0, q)]
        new = [s[:, 0] * np.sign(s[:, 0] @ p) for (_, s), p in zip(modes, parent)]
        error = max(np.linalg.norm(x - y) for x, y in zip(parent, new))
        parent = new
        if error < tolerance:
            break
    else:
        raise ArithmeticError("Two-species parent did not converge")
    mu = np.array([m[0][0] for m in modes])
    gaps = np.concatenate([m[0][1:] - v for m, v in zip(modes, mu)])
    K = np.zeros((len(gaps), len(gaps)))
    # Columns are transition densities projected orthogonally to each parent.
    for L in potentials[0]:
        columns = []
        for a in range(2):
            parts = []
            for ell in sector.ls:
                u = sum(
                    angular(ell, sector.m, j, sector.m, L, 0) * fields[a][j]
                    for j in sector.ls
                )
                parts.append(u[:, None] * sector.functions[ell])
            columns.append(
                q[a] * np.sqrt(cloud[a]) * (np.hstack(parts) @ modes[a][1][:, 1:])
            )
        D = np.hstack(columns)
        K -= 4 * np.pi / (2 * L + 1) * D.T @ ((weights[:, None]) * grid.potential(D, L))
    op = np.diag(gaps**2) + 2 * np.sqrt(gaps[:, None] * gaps[None, :]) * K
    squared = eigh((op + op.T) / 2, eigvals_only=True)[:2]
    if min(squared) <= 0:
        raise ArithmeticError("Unstable or unresolved radial mode")
    return mu, np.sqrt(squared), error


def projected_frequencies(model, pop, mass):
    """Ordinary n=2,3 Hessian including its retained bare-Coulomb resolvents, in tau units."""
    from .research_flavor_passage_reduction import PARENT_CHANGES

    p, d = model.parent, model.dispersion
    parents = np.array([0, model.stride])
    radial = parents + 1
    z = np.zeros(model.size, complex)
    z[parents] = np.sqrt(pop)
    delta = (np.asarray(model.fields.masses) - 1) / (
        p.fraction * p.alpha**2
    ) + mass**2 * model.bohr / p.fraction
    i, j, k = d.i, d.j, d.k

    def grad(w):
        mono = w[i] * w[j] * w[k].conj()
        v = np.r_[mono, np.zeros(2 * len(mono))]
        projected = (d._factor_transpose @ (d._factor_signs * (d._factor @ v)))[
            : len(mono)
        ]
        g = np.zeros_like(w)
        np.add.at(g, i, projected * w[j].conj() * w[k])
        np.add.at(g, j, projected * w[i].conj() * w[k])
        np.add.at(g, k, projected.conj() * w[i] * w[j])
        return delta * w + mass * model.ordinary(w)[1] + p.fraction * g

    chem = (grad(z)[parents] / z[parents]).real
    cols = []
    for idx in radial:
        step = np.zeros_like(z)
        step[idx] = 1e-5

        def derivative(h):
            return ((grad(z + h * step) - grad(z - h * step)) / (2 * h * 1e-5))[
                radial
            ].real

        cols.append((4 * derivative(0.5) - derivative(1.0)) / 3)
    H = np.array(cols).T + np.diag(PARENT_CHANGES.T @ chem)
    return np.linalg.eigvalsh((H + H.T) / 2)
