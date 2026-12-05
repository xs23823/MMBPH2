from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from semtm0009 import find_equilibria, simulate

from equilibria import CURRENTS, GUESSES
from model import PARAMS, rhs
from style import C

# step responses at the chosen currents, either side of the snic

rest = find_equilibria(rhs, GUESSES, {**PARAMS, "I_stim": 0.0})[0].state
t = np.linspace(0, 500, 50001)

fig, axes = plt.subplots(2, 4, figsize=(11, 4), sharex=True, sharey="row", layout="constrained")
for col, (I, label) in enumerate(CURRENTS):
    V, w = simulate(rhs, rest, (0, 500), {**PARAMS, "I_stim": I}, t_eval=t).y
    spikes = t[find_peaks(V, height=0)[0]]
    if len(spikes) > 1:
        print(f"I_stim = {I:g}: latency {spikes[0]:.1f} ms, rate {1000 / np.diff(spikes)[-1]:.1f} Hz, "
              f"peak {V.max():.1f} mV")
    else:
        print(f"I_stim = {I:g}: no spikes, settles at {V[-1]:.2f} mV")
    colour = C["traj"] if len(spikes) else C["fail"]  # black spiking, grey subthreshold, as in fig 2
    axes[0, col].plot(t, V, color=colour, lw=0.8)
    axes[1, col].plot(t, w, color=colour, lw=0.8)
    axes[0, col].set_title(f"{'ABCD'[col]}  $I_{{stim}}$ = {I:g}, {label}", loc="left", fontsize=9)
    axes[1, col].set_xlabel("t (ms)")
axes[0, 0].set_ylabel("V (mV)")
axes[1, 0].set_ylabel("w")

out = Path("figures")
out.mkdir(exist_ok=True)
fig.savefig(out / "fig1_timeseries.pdf")
fig.savefig(out / "fig1_timeseries.png", dpi=150)
