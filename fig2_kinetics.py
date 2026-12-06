from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from semtm0009 import find_equilibria, simulate

from equilibria import CURRENTS, GUESSES
from model import PARAMS, rhs
from style import C

# vary phi_w
FACTORS = (0.5, 1.0, 2.0)
ROWS = [(CURRENTS[2][0], 500), (CURRENTS[3][0], 60)]  # just above and well above

rest = find_equilibria(rhs, GUESSES, {**PARAMS, "I_stim": 0.0})[0].state  # phi_w doesnt move wach nullcline
t = np.linspace(0, 500, 50001)

for factor in FACTORS:
    phi = factor * PARAMS["phi_w"]
    for I, _ in CURRENTS:
        V = simulate(rhs, rest, (0, 500), {**PARAMS, "phi_w": phi, "I_stim": I}, t_eval=t).y[0]
        spikes = t[find_peaks(V, height=0)[0]]
        if len(spikes) > 1:
            print(f"phi_w = {phi:g}, I_stim = {I:g}: latency {spikes[0]:.1f} ms, "
                  f"rate {1000 / np.diff(spikes)[-1]:.1f} Hz, peak {V.max():.1f} mV")
        else:
            print(f"phi_w = {phi:g}, I_stim = {I:g}: no spikes, settles at {V[-1]:.2f} mV")

    # start on spiking cycle and drop just below rheobase
    cycle = simulate(rhs, rest, (0, 500), {**PARAMS, "phi_w": phi, "I_stim": CURRENTS[3][0]}).y[:, -1]
    V = simulate(rhs, cycle, (0, 500), {**PARAMS, "phi_w": phi, "I_stim": CURRENTS[1][0]}, t_eval=t).y[0]
    print(f"phi_w = {phi:g}: from the cycle at I_stim = {CURRENTS[1][0]:g}, "
          f"{len(find_peaks(V[t > 250], height=0)[0])} spikes after 250 ms")

fig, axes = plt.subplots(2, 3, figsize=(10, 4.2), sharey=True, layout="constrained")
for r, (I, t_end) in enumerate(ROWS):
    for c, factor in enumerate(FACTORS):
        phi = factor * PARAMS["phi_w"]
        V = simulate(rhs, rest, (0, 500), {**PARAMS, "phi_w": phi, "I_stim": I}, t_eval=t).y[0]
        ax = axes[r, c]
        ax.plot(t, V, color=C["traj"], lw=0.8)
        ax.set_xlim(0, t_end)
        ax.set_title(f"{'AB'[r]}{c + 1}  $\\phi_w$ = {phi:g} ($\\times${factor:g}), $I_{{stim}}$ = {I:g}",
                     loc="left", fontsize=9)
    axes[r, 0].set_ylabel("V (mV)")
for ax in axes[1]:
    ax.set_xlabel("t (ms)")

out = Path("figures")
out.mkdir(exist_ok=True)
fig.savefig(out / "fig2_kinetics.pdf")
fig.savefig(out / "fig2_kinetics.png", dpi=150)
