"""Leading gravitational quartic channels beyond the 211/322 truncation.

Exact hydrogenic polynomials and Coulomb Laplace moments are used. Central
recoil is canonical. Finite-cloud scattering and horizon multipoles above
the included dipole diagnostic are outside this model.
"""
from collections import defaultdict
import mpmath as mp


def hydrogen_polynomial(state):
    n, l, m = state
    if not all(isinstance(v, int) for v in state) or not 0 <= abs(m) <= l < n:
        raise ValueError('Require hydrogenic integer quantum numbers')
    norm = mp.mpf(2)/n**2*mp.sqrt(mp.factorial(n-l-1)/mp.factorial(n+l))
    return {l+t: norm*(-1)**t*mp.binomial(n+l, n-l-1-t)*(mp.mpf(2)/n)**(l+t)
            /mp.factorial(t) for t in range(n-l)}


def product(left, right):
    result = defaultdict(mp.mpf)
    for p, a in left.items():
        for q, b in right.items():
            result[p+q] += a*b
    return dict(result)
