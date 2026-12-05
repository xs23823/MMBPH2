from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from semtm0009 import evaluate_vector_field, find_equilibria, simulate, state_grid

from equilibria import GUESSES, voltage_nullcline, w_nullcline
from manifolds import manifold, threshold_voltage
from model import PARAMS, rhs
from style import C, plot_fixed_points

# phase plane at rest, threshold as the saddles stable maniforld
p = {**PARAMS, "I_stim": 0.0}
eqs = find_equilibria(rhs, GUESSES, p)
rest, saddle = eqs[0].state, eqs[1].state
stable = manifold(saddle, p, "stable")
unstable = manifold(saddle, p, "unstable")

# threshold voltage rises with w, check stays when eps halved
W_GRID = np.array([rest[1], 0.01, 0.02, 0.03, 0.05, 0.08])
for w0, V_th in zip(W_GRID, threshold_voltage(stable, W_GRID)):
    print(f"threshold at w = {w0:.2g}: V = {V_th:.2f} mV")
half = manifold(saddle, p, "stable", eps=5e-4)
shift = np.abs(threshold_voltage(stable, W_GRID) - threshold_voltage(half, W_GRID)).max()
print(f"halving eps moves the threshold max {shift:.1e} mV")

# same instantaneous kick from rest and from raised w
W_HIGH = 0.03
V_KICK = round(float(threshold_voltage(stable, rest[1]) + threshold_voltage(stable, W_HIGH)) / 2, 1)
t = np.linspace(0, 30, 3001)
kicks = [(rest[1], C["traj"]), (W_HIGH, C["fail"])]
runs = [simulate(rhs, [V_KICK, w0], (0, 30), p, t_eval=t) for w0, _ in kicks]
for (w0, _), run in zip(kicks, runs):
    print(f"kick to {V_KICK} mV from w = {w0:.2g}: peak V = {run.y[0].max():.1f} mV")

V = np.linspace(-90, 45, 2000)
VV, WW = state_grid((-90, 45), (-0.02, 0.3), nx=25, ny=25)
dV, dW = evaluate_vector_field(rhs, p, VV, WW)

fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
for ax, (xlim, ylim) in zip(axes[:2], [((-90, 45), (-0.02, 0.3)), ((-75, -5), (-0.004, 0.06))]):
    ax.streamplot(VV, WW, dV, dW, color=C["field"], density=0.8, linewidth=0.5, arrowsize=0.6)
    ax.plot(V, voltage_nullcline(V, p), color=C["v_null"], label=r"$\dot V = 0$")
    ax.plot(V, w_nullcline(V, p), color=C["w_null"], label=r"$\dot w = 0$")
    for i, branch in enumerate(stable):
        ax.plot(*branch, color=C["threshold"], lw=2, label="threshold (stable manifold)" if i == 0 else None)
    for i, branch in enumerate(unstable):
        ax.plot(*branch, color=C["cycle"], lw=1.2, label="spike path (unstable manifold)" if i == 0 else None)
    plot_fixed_points(ax, eqs)
    ax.set(xlim=xlim, ylim=ylim, xlabel="V (mV)", ylabel="w")

ax = axes[1]
for (w0, colour), run in zip(kicks, runs):
    ax.annotate("", xy=(V_KICK, w0), xytext=(rest[0], w0),
                arrowprops=dict(arrowstyle="->", color=colour, ls=":"))
    ax.plot(*run.y, color=colour, lw=1)
axes[2].plot(t, runs[0].y[0], color=C["traj"], label=f"w = 0 (rest)")
axes[2].plot(t, runs[1].y[0], color=C["fail"], label=f"w = {W_HIGH:g}")
axes[2].set(xlabel="t (ms)", ylabel="V (mV)")
axes[2].legend(fontsize=8, title=f"kick to {V_KICK:g} mV", title_fontsize=8)

for ax, title in zip(axes, ["A  rest, $I_{stim} = 0$", "B  same kick, different w", "C  response to the kick"]):
    ax.set_title(title, loc="left", fontsize=10)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncol=7, fontsize=8, frameon=False)

out = Path("figures")
out.mkdir(exist_ok=True)
fig.savefig(out / "fig2_phaseplane.pdf")
fig.savefig(out / "fig2_phaseplane.png", dpi=150)
