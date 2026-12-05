import numpy as np
from scipy.signal import find_peaks
from semtm0009 import find_equilibria, simulate

from equilibria import CURRENTS, GUESSES
from model import PARAMS, rhs

# the paper used forward euler at 0.1 ms in xpp so i compare with the adaptive solver
T_END = 1000


def euler(y, p, dt):
    t = np.arange(0, T_END + dt, dt)
    V = np.empty_like(t)
    for k in range(len(t)):
        V[k] = y[0]
        y = y + dt * rhs(0, y, p)
    return t, V


def summary(t, V):
    spikes = t[find_peaks(V, height=0)[0]]
    if len(spikes) < 2:
        return "no repetitive firing"
    return f"latency {spikes[0]:6.1f} ms, rate {1000 / np.diff(spikes[1:]).mean():6.1f} Hz"


rest = find_equilibria(rhs, GUESSES, {**PARAMS, "I_stim": 0.0})[0].state
for I, _ in CURRENTS[1:] + [(40.0, "")]:  
    p = {**PARAMS, "I_stim": I}
    t = np.linspace(0, T_END, 100001)
    print(f"I_stim = {I:g}")
    print(f"  lsoda         {summary(t, simulate(rhs, rest, (0, T_END), p, t_eval=t).y[0])}")
    for dt in (0.1, 0.05):
        print(f"  euler {dt:4} ms {summary(*euler(rest, p, dt))}")
