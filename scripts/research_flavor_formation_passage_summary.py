import numpy as np
from scipy.integrate import trapezoid
SHELL = np.tile([0., 1., 1., 0., 1., 1.], 2)


def terminal_window(times, values, duration):
    times, values = np.asarray(times), np.asarray(values)
    if duration <= 0 or len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError('Require a positive window and ordered history')
    start = max(times[0], times[-1]-duration)
    mask = times > start
    return np.r_[start, times[mask]], np.r_[np.interp(start, times, values), values[mask]]


def shell_balance(case):
    h = case['history']
    p, r = np.array(h['population']), np.array(h['reservoirs'])
    bound = p@SHELL
    horizon = r[:, 2]+r[:, 1]/2
    escaped = r[:, 5]+r[:, 4]/2
    predicted = 2*(bound+horizon+escaped-bound[0]-horizon[0]-escaped[0])
    current = np.array(h['conversion_to_B'])-case['initial_conversion']
    return dict(maximum_identity_error=float(max(abs(predicted-current))),
        bound_contribution=float(2*(bound[-1]-bound[0])),
        horizon_contribution=float(2*(horizon[-1]-horizon[0])),
        escaped_contribution=float(2*(escaped[-1]-escaped[0])))


def tail(passage, width):
    case = passage['case']
    hist = case['history']
    t = np.array(hist['time'])
    if not np.all(np.diff(t) > 0) or t[-1]-t[0] < 5*width:
        raise ValueError('A five-width mean requires an ordered history covering the full interval')
    wave = np.array(hist['amplitudes_real']) + 1j*np.array(hist['amplitudes_imag'])
    reservoir = np.array(hist['reservoirs'])
    b = np.sum(abs(wave[:, 6:])**2, axis=1) + reservoir[:, 1] + reservoir[:, 4]
    net = b-b[0]+case['initial_conversion']
    np.testing.assert_allclose(net, hist['conversion_to_B'], rtol=0, atol=2e-14)
    start = t[-1]-5*width
    mask = t > start
    answer = trapezoid(np.r_[np.interp(start, t, net), net[mask]], np.r_[start, t[mask]])/(5*width)
    np.testing.assert_allclose(answer, passage['tail_mean_conversion'], rtol=0, atol=2e-13)
    return answer
