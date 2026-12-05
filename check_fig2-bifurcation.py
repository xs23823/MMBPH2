from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from semtm0009 import continue_equilibrium, d_green, d_orange, find_equilibria, simulate

from equilibria import GUESSES
from model import PARAMS, rhs

# class 1 bif in I_stim like Sejnowski fig 2b
p0 = {**PARAMS, "I_stim": 0.0}
rest, saddle, upper = (eq.state for eq in find_equilibria(rhs, GUESSES, p0))

# equilibria
opts = dict(initial_parameter_step=0.2, arclength_step=0.5, max_points=600, parameter_bounds=(-1, 80))
branches = [continue_equilibrium(rhs, y, "I_stim", p0, **opts) for y in (rest, upper)]
I_SN = branches[0].parameters[branches[0].converged].max()

# limit cycle, sweep up then down 
def sweep(currents, y):
    rows = []
    t = np.linspace(500, 1000, 10001)
    for I in currents:
        sol = simulate(rhs, y, (0, 1000), {**PARAMS, "I_stim": I}, t_eval=t)
        V = sol.y[0]
        rows.append((I, V.min(), V.max()))
        y = sol.y[:, -1]
    return np.array(rows), y

currents = np.arange(30, 80.1, 2.0)
up, y_end = sweep(currents, rest)
down, _ = sweep(currents[::-1], y_end)
spiking = up[up[:, 2] > 0]
print(f"fold from continuation: I_SN = {I_SN:.3f} uA/cm^2")
print(f"first spiking current in upward sweep: {spiking[0, 0]:g} uA/cm^2")
print(f"last spiking current in downward sweep: {down[down[:, 2] > 0][-1, 0]:g} uA/cm^2")
print(f"limit cycle V range at I_stim = 40: {up[currents == 40][0, 1]:.1f} to {up[currents == 40][0, 2]:.1f} mV")

fig, ax = plt.subplots(figsize=(4.5, 3.6), layout="constrained")
for b in branches:
    ok = b.converged
    I, V, s = b.parameters[ok], b.states[ok, 0], b.stable[ok]
    ax.plot(np.where(s, I, np.nan), V, color=d_orange, lw=2, label="stable fixed point")
    ax.plot(np.where(~s, I, np.nan), V, ":", color=d_orange, lw=2, label="unstable fixed point")
for rows, marker in ((up, dict(marker="o", mfc="none", ms=6)), (down, dict(marker="x", ms=4))):
    on = rows[:, 2] > 0
    ax.plot(rows[on, 0], rows[on, 1], ls="", color=d_green, **marker)
    ax.plot(rows[on, 0], rows[on, 2], ls="", color=d_green, **marker)
ax.axvline(I_SN, color="grey", lw=0.8)
ax.text(I_SN + 1, -90, f"SNIC, {I_SN:.1f}", color="grey", fontsize=8)
ax.set(xlim=(0, 80), ylim=(-95, 45), xlabel=r"$I_{stim}$ ($\mu$A/cm$^2$)", ylabel="V (mV)",
       title=r"class 1, $\beta_w = 0$ mV")
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles[:2] + [plt.Line2D([], [], marker="o", mfc="none", ls="", color=d_green)],
          labels[:2] + ["limit cycle max/min (o up, x down)"], fontsize=7, loc="center right")

out = Path("figures")
out.mkdir(exist_ok=True)
fig.savefig(out / "check_fig2_bifurcation.pdf")
fig.savefig(out / "check_fig2_bifurcation.png", dpi=150)
