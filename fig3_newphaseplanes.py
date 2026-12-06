from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.signal import find_peaks
from semtm0009 import evaluate_vector_field, find_equilibria, simulate, state_grid

from equilibria import CURRENTS, GUESSES, voltage_nullcline, w_nullcline
from manifolds import manifold
from model import PARAMS, rhs
from style import C, plot_fixed_points

# phase planes at the chosen currents
FULL = ((-90, 45), (-0.02, 0.3))
ZOOM = ((-62, -18), (-0.002, 0.03))

rest = find_equilibria(rhs, GUESSES, {**PARAMS, "I_stim": 0.0})[0].state
t = np.linspace(0, 500, 50001)
V = np.linspace(-90, 45, 2000)
VV, WW = state_grid(*FULL, nx=25, ny=25)

fig, axes = plt.subplots(2, 4, figsize=(11, 5.6), layout="constrained")
for col, (I, label) in enumerate(CURRENTS):
    p = {**PARAMS, "I_stim": I}
    eqs = find_equilibria(rhs, GUESSES, p)
    saddles = [eq.state for eq in eqs if eq.classification == "saddle"]
    threshold = manifold(saddles[0], p, "stable") if saddles else []
    traj = simulate(rhs, rest, (0, 500), p, t_eval=t).y  
    spikes = t[find_peaks(traj[0], height=0)[0]]
    colour = C["traj"] if len(spikes) else C["fail"]
    dV, dW = evaluate_vector_field(rhs, p, VV, WW)
    for row, (xlim, ylim) in enumerate((FULL, ZOOM)):
        ax = axes[row, col]
        if row == 0:
            ax.streamplot(VV, WW, dV, dW, color=C["field"], density=0.8, linewidth=0.5, arrowsize=0.6)
            ax.add_patch(Rectangle((ZOOM[0][0], ZOOM[1][0]), np.ptp(ZOOM[0]), np.ptp(ZOOM[1]),
                                   fill=False, lw=0.6, ls="--", color="0.4"))
        ax.plot(V, voltage_nullcline(V, p), color=C["v_null"], label=r"$\dot V = 0$")
        ax.plot(V, w_nullcline(V, p), color=C["w_null"], label=r"$\dot w = 0$")
        for i, branch in enumerate(threshold):
            ax.plot(*branch, color=C["threshold"], lw=2, label="threshold (stable manifold)" if i == 0 else None)
        ax.plot(*traj, color=colour, lw=0.8, label="trajectory from rest")
        plot_fixed_points(ax, eqs)
        ax.set(xlim=xlim, ylim=ylim, xlabel="V (mV)")
        ax.set_title(f"{'AB'[row]}{col + 1}  $I_{{stim}}$ = {I:g}" + (f", {label}" if row == 0 else ""),
                     loc="left", fontsize=9)
axes[0, 0].set_ylabel("w")
axes[1, 0].set_ylabel("w")

handles, labels = [], []
for ax in axes.flat:
    for h, lab in zip(*ax.get_legend_handles_labels()):
        if lab not in labels:
            handles.append(h)
            labels.append(lab)
fig.legend(handles, labels, loc="outside lower center", ncol=7, fontsize=8, frameon=False)

out = Path("figures")
out.mkdir(exist_ok=True)
fig.savefig(out / "fig3_phaseplanes.pdf")
fig.savefig(out / "fig3_phaseplanes.png", dpi=150)
