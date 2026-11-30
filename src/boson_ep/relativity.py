from __future__ import annotations
import cmath
import math
import numpy as np
from scipy.linalg import eig
from scipy.optimize import least_squares, root
from .models import CFResult, CFSettings, State
from .spectrum import gamma_detweiler_M, omega_real_M


def _cosine_coefficient(l_value: int, m_value: int) -> float:
    if l_value <= 0 or abs(m_value) > l_value:
        return 0.0
    return math.sqrt(
        (l_value * l_value - m_value * m_value)
        / ((2 * l_value - 1) * (2 * l_value + 1))
    )


def _spheroidal_matrix(
    c_squared: complex,
    state: State,
    lmax: int,
) -> tuple[np.ndarray, np.ndarray]:
    if lmax < state.l + 4:
        raise ValueError("lmax must include at least two same-parity couplings")
    start = abs(state.m)
    if (start - state.l) % 2:
        start += 1
    l_values = np.arange(start, lmax + 1, 2, dtype=int)
    matrix = np.zeros((len(l_values), len(l_values)), dtype=complex)
    for column, l_value in enumerate(l_values):
        a_l = _cosine_coefficient(int(l_value), state.m)
        a_lp1 = _cosine_coefficient(int(l_value) + 1, state.m)
        matrix[column, column] = (
            l_value * (l_value + 1)
            - c_squared * (a_l * a_l + a_lp1 * a_lp1)
        )
        if column + 1 < len(l_values):
            coupling = a_lp1 * _cosine_coefficient(int(l_value) + 2, state.m)
            matrix[column + 1, column] = -c_squared * coupling
            matrix[column, column + 1] = -c_squared * coupling
    return l_values, matrix


def spheroidal_eigenvalue(
    c_squared: complex,
    state: State,
    lmax: int = 12,
) -> complex:
    """Return the overlap-tracked ``l`` branch from the spectral matrix."""
    value, _, _ = spheroidal_eigensystem(
        c_squared,
        state,
        lmax,
        reference_l_values=np.asarray([state.l], dtype=int),
        reference_coefficients=np.asarray([1.0 + 0.0j]),
    )
    return value


def spheroidal_eigensystem(
    c_squared: complex,
    state: State,
    lmax: int = 14,
    reference_l_values: np.ndarray | None = None,
    reference_coefficients: np.ndarray | None = None,
) -> tuple[complex, np.ndarray, np.ndarray]:
    """Return the continuously labelled scalar spheroidal angular branch.

    The angular matrix is complex symmetric, so the coefficients are
    normalized with the bilinear convention ``c.T @ c = 1`` rather than the
    Hermitian convention.  This is the angular part of the QBS bilinear
    normalization used by Cannizzaro et al.
    """
    l_values, matrix = _spheroidal_matrix(c_squared, state, lmax)
    values, vectors = eig(matrix)
    if reference_coefficients is None or reference_l_values is None:
        target_index = int(np.argmin(np.abs(values - state.l * (state.l + 1))))
    else:
        reference = np.zeros(len(l_values), dtype=complex)
        for l_value, coefficient in zip(
            reference_l_values, reference_coefficients, strict=True
        ):
            matches = np.flatnonzero(l_values == int(l_value))
            if matches.size:
                reference[int(matches[0])] = coefficient
        reference_norm = np.linalg.norm(reference)
        if reference_norm == 0.0:
            raise ValueError("reference angular branch has no overlapping basis")
        overlaps = np.abs(reference @ vectors) / (
            reference_norm * np.linalg.norm(vectors, axis=0)
        )
        target_index = int(np.argmax(overlaps))
    coefficients = vectors[:, target_index]
    bilinear = np.dot(coefficients, coefficients)
    coefficients = coefficients / cmath.sqrt(bilinear)
    target_position = int(np.where(l_values == state.l)[0][0])
    if coefficients[target_position].real < 0.0:
        coefficients = -coefficients
    return complex(values[target_index]), l_values, coefficients


def _bound_kappa(alpha: float, omega: complex) -> complex:
    value = cmath.sqrt(alpha * alpha - omega * omega)
    if value.real < 0.0:
        value = -value
    return -value


def _leaver_recurrence(
    alpha: float,
    chi: float,
    state: State,
    omega: complex,
    angular: complex,
):
    """Return Dolan's three-term recurrence and radial exponents."""
    kappa = _bound_kappa(alpha, omega)
    b_value = math.sqrt(1.0 - chi * chi)
    shifted = omega - 1j * kappa
    horizon_shift = omega - chi * state.m / 2.0
    c0 = 1.0 - 2j * omega - 2j * horizon_shift / b_value
    c1 = (
        -4.0
        + 4j * (omega - 1j * kappa * (1.0 + b_value))
        + 4j * horizon_shift / b_value
        - 2.0 * (omega * omega + kappa * kappa) / kappa
    )
    c2 = (
        3.0
        - 2j * omega
        - 2.0 * (kappa * kappa - omega * omega) / kappa
        - 2j * horizon_shift / b_value
    )
    c3 = (
        2j * shifted**3 / kappa
        + 2.0 * shifted**2 * b_value
        + kappa * kappa * chi * chi
        + 2j * kappa * chi * state.m
        - angular
        - 1.0
        - shifted**2 / kappa
        + 2.0 * kappa * b_value
        + 2j / b_value * (shifted**2 / kappa + 1.0) * horizon_shift
    )
    c4 = (
        shifted**4 / (kappa * kappa)
        + 2j * omega * shifted**2 / kappa
        - 2j / b_value * shifted**2 / kappa * horizon_shift
    )

    def alpha_n(index: int) -> complex:
        return index * index + (c0 + 1.0) * index + c0

    def beta_n(index: int) -> complex:
        return -2.0 * index * index + (c1 + 2.0) * index + c3

    def gamma_n(index: int) -> complex:
        return index * index + (c2 - 3.0) * index + c4

    return alpha_n, beta_n, gamma_n, kappa


def radial_continued_fraction_residual(
    alpha: float,
    chi: float,
    state: State,
    omega: complex,
    settings: CFSettings = CFSettings(),
) -> complex:
    """Evaluate Dolan Eqs. (35)-(48) with a finite backward fraction."""
    if not 0.0 < alpha <= 0.5:
        raise ValueError("continued-fraction calibration supports 0 < alpha <= 0.5")
    if not 0.0 <= chi < 1.0:
        raise ValueError("continued-fraction calibration requires 0 <= chi < 1")
    if settings.truncation < 20:
        raise ValueError("continued-fraction truncation must be at least 20")
    kappa = _bound_kappa(alpha, omega)
    if abs(kappa) == 0.0:
        return complex(np.inf, np.inf)
    angular = spheroidal_eigenvalue(
        chi * chi * (omega * omega - alpha * alpha),
        state,
        settings.angular_lmax,
    )
    alpha_n, beta_n, gamma_n, _ = _leaver_recurrence(
        alpha, chi, state, omega, angular
    )

    tiny = 1.0e-300
    fraction = beta_n(0)
    if abs(fraction) < tiny:
        fraction = complex(tiny, tiny)
    c_value = fraction
    d_value = 0.0 + 0.0j
    for index in range(1, settings.truncation + 1):
        numerator = -alpha_n(index - 1) * gamma_n(index)
        denominator = beta_n(index)
        d_value = denominator + numerator * d_value
        if abs(d_value) < tiny:
            d_value = complex(tiny, tiny)
        c_value = denominator + numerator / c_value
        if abs(c_value) < tiny:
            c_value = complex(tiny, tiny)
        d_value = 1.0 / d_value
        update = c_value * d_value
        fraction *= update
    return fraction


def radial_continued_fraction_residual_backward(
    alpha: float,
    chi: float,
    state: State,
    omega: complex,
    settings: CFSettings = CFSettings(),
) -> complex:
    """Evaluate the same Leaver fraction by backward finite recursion.

    This evaluator has numerical failure modes independent of modified Lentz.
    Agreement of the two is therefore part of accepting a CF root.
    """
    if not 0.0 < alpha <= 0.5:
        raise ValueError("continued-fraction calibration supports 0 < alpha <= 0.5")
    if not 0.0 <= chi < 1.0:
        raise ValueError("continued-fraction calibration requires 0 <= chi < 1")
    if settings.truncation < 20:
        raise ValueError("continued-fraction truncation must be at least 20")
    kappa = _bound_kappa(alpha, omega)
    if abs(kappa) == 0.0:
        return complex(np.inf, np.inf)
    angular = spheroidal_eigenvalue(
        chi * chi * (omega * omega - alpha * alpha),
        state,
        settings.angular_lmax,
    )
    alpha_n, beta_n, gamma_n, _ = _leaver_recurrence(
        alpha, chi, state, omega, angular
    )
    tiny = 1.0e-300
    denominator = beta_n(settings.truncation)
    if abs(denominator) < tiny:
        denominator = complex(tiny, tiny)
    for index in range(settings.truncation - 1, 0, -1):
        denominator = (
            beta_n(index)
            - alpha_n(index) * gamma_n(index + 1) / denominator
        )
        if abs(denominator) < tiny:
            denominator = complex(tiny, tiny)
    return beta_n(0) - alpha_n(0) * gamma_n(1) / denominator


def _cf_root_quality(
    alpha: float,
    chi: float,
    state: State,
    omega: complex,
    settings: CFSettings,
) -> tuple[float, float]:
    lentz = radial_continued_fraction_residual(
        alpha, chi, state, omega, settings
    )
    backward = radial_continued_fraction_residual_backward(
        alpha, chi, state, omega, settings
    )
    scale = max(1.0, abs(omega))
    residual = max(abs(lentz), abs(backward)) / scale
    evaluator_difference = abs(lentz - backward) / scale
    return float(residual), float(evaluator_difference)


def solve_quasibound_cf(
    alpha: float,
    chi: float,
    state: State,
    settings: CFSettings = CFSettings(),
    initial_guess: complex | None = None,
) -> CFResult:
    if initial_guess is None:
        if alpha <= 0.3 and chi > 0.0:
            initial_guess = complex(
                omega_real_M(alpha, chi, state),
                gamma_detweiler_M(alpha, chi, state),
            )
        else:
            bracket = 1.0 - alpha**2 / (2.0 * state.n**2)
            initial_guess = complex(alpha * bracket, 0.0)
    omega_scale = max(alpha**5, 1.0e-8)

    def unpack(values: np.ndarray) -> complex:
        return complex(
            initial_guess.real + values[0] * omega_scale,
            values[1] * omega_scale,
        )

    def equations(values: np.ndarray) -> np.ndarray:
        residual = radial_continued_fraction_residual_backward(
            alpha, chi, state, unpack(values), settings
        )
        return np.asarray([residual.real, residual.imag], dtype=float)

    start = np.asarray([0.0, initial_guess.imag / omega_scale], dtype=float)
    candidates: list[tuple[complex, float, float, str]] = []

    def record(values: np.ndarray, message: str) -> bool:
        frequency = unpack(np.asarray(values, dtype=float))
        if not (np.isfinite(frequency.real) and np.isfinite(frequency.imag)):
            return False
        try:
            residual, evaluator_difference = _cf_root_quality(
                alpha, chi, state, frequency, settings
            )
        except (ArithmeticError, ValueError, ZeroDivisionError):
            return False
        candidates.append((frequency, residual, evaluator_difference, message))
        return bool(
            0.0 < frequency.real < alpha
            and residual <= settings.residual_tolerance
            and evaluator_difference <= 1.0e-10
        )

    record(start, "initial guess")

    # A short explicit Newton stage is essential for weak high-l clouds.  In
    # scaled coordinates their root can lie only ~2e-5 from an excellent
    # multiplet seed, while generic MINPACK step selection either sees a zero
    # Jacobian or steps across the very narrow CF pole.  The centered
    # derivative below corresponds to an omega increment of alpha^5*1e-5 and
    # resolves that local root without ever scaling by the physical Gamma.
    newton = start.copy()
    best_newton = newton.copy()
    best_norm = float(np.linalg.norm(equations(newton)))
    for _ in range(12):
        value = equations(newton)
        value_norm = float(np.linalg.norm(value))
        if not np.isfinite(value_norm):
            break
        if value_norm < best_norm:
            best_norm = value_norm
            best_newton = newton.copy()
        if value_norm <= settings.residual_tolerance * 0.25:
            break
        step = 1.0e-5 * max(1.0, float(np.max(np.abs(newton))))
        columns = []
        for index in range(2):
            offset = np.zeros(2, dtype=float)
            offset[index] = step
            columns.append(
                (equations(newton + offset) - equations(newton - offset))
                / (2.0 * step)
            )
        jacobian = np.column_stack(columns)
        if not np.all(np.isfinite(jacobian)):
            break
        try:
            correction = np.linalg.solve(jacobian, -value)
        except np.linalg.LinAlgError:
            correction = np.linalg.lstsq(jacobian, -value, rcond=None)[0]
        correction_norm = float(np.linalg.norm(correction))
        if not np.isfinite(correction_norm):
            break
        if correction_norm > 10.0:
            correction *= 10.0 / correction_norm
        improved = False
        for damping in (1.0, 0.5, 0.25, 0.125, 0.0625):
            trial = newton + damping * correction
            trial_norm = float(np.linalg.norm(equations(trial)))
            if np.isfinite(trial_norm) and trial_norm < value_norm:
                newton = trial
                improved = True
                break
        if not improved:
            break
    record(best_newton, "scaled centered-Newton")
    start = best_newton
    hybr = root(
        equations,
        start,
        method="hybr",
        # The coordinates are already scaled by alpha^5.  SciPy's default
        # finite-difference increment would perturb omega by only ~1e-13 at
        # alpha=0.1 and numerically zero the high-l Jacobian.  An explicit
        # scaled-coordinate step keeps the physical perturbation near 1e-8.
        options={
            "maxfev": settings.max_function_evaluations,
            "xtol": 1.0e-11,
            "eps": 1.0e-6,
        },
    )
    accepted = record(hybr.x, f"hybr: {hybr.message}")
    best_values = hybr.x
    if candidates:
        best_frequency = min(candidates, key=lambda value: value[1])[0]
        best_values = np.asarray(
            [
                (best_frequency.real - initial_guess.real) / omega_scale,
                best_frequency.imag / omega_scale,
            ]
        )
    if not accepted:
        lm = root(
            equations,
            best_values,
            method="lm",
            options={
                "maxiter": settings.max_function_evaluations,
                "ftol": 1.0e-13,
                "eps": 1.0e-6,
            },
        )
        accepted = record(lm.x, f"lm: {lm.message}")
        best_values = lm.x
    if not accepted:
        lower = np.asarray(
            [(np.finfo(float).eps - initial_guess.real) / omega_scale, -alpha / omega_scale]
        )
        upper = np.asarray(
            [(alpha - np.finfo(float).eps - initial_guess.real) / omega_scale, alpha / omega_scale]
        )
        clipped = np.minimum(np.maximum(best_values, lower + 1.0e-14), upper - 1.0e-14)
        least = least_squares(
            equations,
            clipped,
            bounds=(lower, upper),
            xtol=1.0e-13,
            ftol=1.0e-13,
            gtol=1.0e-13,
            diff_step=1.0e-3,
            max_nfev=settings.max_function_evaluations,
        )
        record(least.x, f"least_squares: {least.message}")
    physical_candidates = [
        candidate for candidate in candidates if 0.0 < candidate[0].real < alpha
    ]
    selected = min(
        physical_candidates or candidates,
        key=lambda value: (value[1], value[2]),
    )
    frequency, residual, evaluator_difference, solver_message = selected
    bound_state = 0.0 < frequency.real < alpha
    converged = bool(
        np.isfinite(residual)
        and residual <= settings.residual_tolerance
        and evaluator_difference <= 1.0e-10
        and bound_state
    )
    return CFResult(
        alpha=alpha,
        chi=chi,
        state=state,
        frequency_M=frequency,
        residual=float(residual),
        truncation=settings.truncation,
        angular_lmax=settings.angular_lmax,
        converged=converged,
        message=(
            f"{solver_message}; backward/Lentz difference="
            f"{evaluator_difference:.3e}; scale={omega_scale:.3e}"
        ),
    )
