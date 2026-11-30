"""Quadratic transverse expansion of the off-shell conservative energy.

The four radial amplitudes retain their full nonlinear evolution. Only
dispersion-energy monomials with more than two angular amplitudes are
removed. This preserves the complete radial flow and its angular Hessian.
Other interactions and all loss channels remain in the full equations.
"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components


def quadratic_dispersion(model, *, tolerance=1e-14):
    d = model.dispersion
    angular = np.ones(model.size, dtype=int)
    angular[model.occupied] = 0
    degree = np.tile(angular[d.i]+angular[d.j]+angular[d.k], 3)
    matrix = d.matrix.real.tocoo()
    odd = (degree[matrix.row]+degree[matrix.col]) % 2 != 0
    if np.any(matrix.data[odd] != 0):
        raise ValueError('The radial background must have the transverse reflection symmetry')
    keep = degree[matrix.row]+degree[matrix.col] <= 2
    slots = np.unique(np.r_[matrix.row[keep], matrix.col[keep]] % len(d.i))
    indices = np.concatenate([slots+kind*len(d.i) for kind in range(3)])
    truncated = coo_matrix((matrix.data[keep], (matrix.row[keep], matrix.col[keep])),
                          shape=matrix.shape).tocsr()[indices][:, indices]
    truncated.eliminate_zeros()
    count, labels = connected_components(truncated, directed=False)
    rows, cols, values, signs = [], [], [], []
    for label in range(count):
        block = np.flatnonzero(labels == label)
        local = truncated[block][:, block].toarray()
        eigenvalues, eigenvectors = np.linalg.eigh(local)
        selected = abs(eigenvalues) > tolerance*max(abs(eigenvalues), default=0.)
        eigenvalues, eigenvectors = eigenvalues[selected], eigenvectors[:, selected]
        factor = np.sqrt(abs(eigenvalues))[:, None]*eigenvectors.T
        rr, cc = np.meshgrid(np.arange(len(signs), len(signs)+len(eigenvalues)), block, indexing='ij')
        rows.extend(rr.ravel())
        cols.extend(cc.ravel())
        values.extend(factor.ravel())
        signs.extend(np.sign(eigenvalues))
    factor = coo_matrix((values, (rows, cols)), shape=(len(signs), len(indices))).tocsr()
    factor.eliminate_zeros()
    signs = np.array(signs)
    difference = truncated-factor.T@diags(signs)@factor
    error = float(np.max(np.asarray(abs(difference).sum(axis=1))))
    return dict(i=d.i[slots], j=d.j[slots], k=d.k[slots], factor=factor,
        signs=signs, matrix=truncated,
        diagnostics=dict(angular_energy_degree=2, monomials=len(slots),
            matrix_nonzeros=truncated.nnz, rows=len(signs), nonzeros=factor.nnz,
            factorization_error_bound=error, compression_tolerance=tolerance,
            first_omitted_energy_degree=4))
