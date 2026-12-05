from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from semtm0009 import find_equilibria, plot_equilibria, simulate

from equilibria import GUESSES, voltage_nullcline, w_nullcline
from model import PARAMS, rhs

# te class 1 phase planes of Sejnowski fig 2a for model check
I_ON = 40.0
p_rest = {**PARAMS, "I_stim": 0.0}
p_on = {**PARAMS, "I_stim": I_ON}

rest = find_equilibria(rhs, GUESSES, p_rest)
t = np.linspace(0, 150, 15001)
traj = simulate(rhs, rest[0].state, (0, 150), p_on, t_eval=t)
Vt, wt = traj.y


def arrow(ax, i, step=1):
    # trajectory dierection
    ax.annotate("", xy=(Vt[i + step], wt[i + step]), xytext=(Vt[i], wt[i]),
                arrowprops=dict(arrowstyle="-|>", color="black"))


late = t > 100
V = np.linspace(-90, 45, 2000)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
for ax, (xlim, ylim) in zip(axes, [((-90, 45), (-0.04, 0.3)), ((-55, -30), (-0.001, 0.03))]):
    ax.plot(V, voltage_nullcline(V, p_rest), color="tab:red")
    ax.plot(V, voltage_nullcline(V, p_on), color="tab:blue")
    ax.plot(V, w_nullcline(V, p_rest), color="grey")
    ax.plot(Vt, wt, color="black", lw=1)
    plot_equilibria(rest, ax=ax)
    ax.set(xlim=xlim, ylim=ylim, xlabel="V (mV)", ylabel="w")

ax = axes[0]
ax.text(30, -0.03, "0", color="tab:red")
ax.text(42, 0.02, f"{I_ON:g}", color="tab:blue")
arrow(ax, np.argmax(np.where(late, wt, -1)))
arrow(ax, np.argmax(late & (Vt > -10) & (wt < 0.01)))
arrow(axes[1], np.argmax(Vt > -42))
ax.set_title("A  class 1, $\\beta_w = 0$ mV", loc="left")
axes[1].set_title("B  zoom of the bottleneck once rest is gone", loc="left")
ax.legend(fontsize=7, loc="upper left")

out = Path("figures")
out.mkdir(exist_ok=True)
fig.savefig(out / "check_fig2_phaseplane.pdf")
fig.savefig(out / "check_fig2_phaseplane.png", dpi=150)
