from __future__ import annotations
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, order=True)
class State:
    n: int
    l: int
    m: int

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError("n must be positive")
        if not 0 <= self.l < self.n:
            raise ValueError("state must satisfy 0 <= l < n")
        if abs(self.m) > self.l:
            raise ValueError("state must satisfy |m| <= l")

    @property
    def label(self) -> str:
        return f"{self.n}{self.l}{self.m:+d}"


@dataclass(frozen=True)
class CFSettings:
    truncation: int = 200
    angular_lmax: int = 12
    residual_tolerance: float = 1.0e-10
    max_function_evaluations: int = 2_000


@dataclass(frozen=True)
class CFResult:
    alpha: float
    chi: float
    state: State
    frequency_M: complex
    residual: float
    truncation: int
    angular_lmax: int
    converged: bool
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "chi": self.chi,
            "state": self.state.label,
            "omega_real_M": self.frequency_M.real,
            "gamma_M": self.frequency_M.imag,
            "residual": self.residual,
            "truncation": self.truncation,
            "angular_lmax": self.angular_lmax,
            "converged": self.converged,
            "message": self.message,
        }
