"""Reproduce the four predicted percentages from the electronic Supplement."""

import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent


def predicted_fraction(row, start, end, slope):
    drive, shift, offset = (row[k] for k in ("eta_T", "kappa_T", "delta_c_T"))
    roots = np.roots([shift, 0, offset + slope * start, drive])
    initial = min((x.real for x in roots if abs(x.imag) < 1e-12), key=abs)

    def velocity(u, a):
        return -1j * ((offset + slope*u + shift*abs(a)**2)*a + drive)

    options = dict(method="DOP853", rtol=1e-10, atol=1e-13)
    sweep = solve_ivp(velocity, (start, end), [complex(initial)], **options)
    if not sweep.success:
        raise ArithmeticError(sweep.message)
    a = sweep.y[0, -1]

    # Freeze the detuning. In one turn the integral of x dy - y dx
    # is twice the enclosed area in the complex amplitude plane.
    def orbit(t, state):
        z = complex(state[0], state[1])
        dz = velocity(end, z)
        cross = (z.conjugate()*dz).imag
        return dz.real, dz.imag, cross/abs(z)**2, cross

    def one_turn(t, state):
        return state[2] - 2*np.pi

    one_turn.terminal = True
    one_turn.direction = 1
    cycle = solve_ivp(orbit, (0., 2*np.pi), [a.real, a.imag, 0., 0.],
                      events=one_turn, **options)
    if not cycle.success or not len(cycle.y_events[0]):
        raise ArithmeticError("The frozen orbit did not complete a turn.")
    x, y, _, twice_area = cycle.y_events[0][0]
    if abs(complex(x, y) - a) > 1e-8*abs(a):
        raise ArithmeticError("The amplitude did not return to the same orbit point.")
    return twice_area/np.pi  # Two light particles per radial excitation: 2 I_out.


if __name__ == "__main__":
    data = json.loads((HERE / "passage-inputs.json").read_bytes())
    for i, row in enumerate(data["rows"], 1):
        count = predicted_fraction(row, data["u_start"], data["u_end"], data["nu_dot_T2"])
        print(f"Table S1, row {i}: {100*count:.6f}% of N_ref")
