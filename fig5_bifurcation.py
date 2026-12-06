from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from semtm0009 import continue_equilibrium, find_equilibria, simulate

from equilibria import CURRENTS, GUESSES, I_SN, V_SN
from model import PARAMS, rhs
from style import C

p = PARAMS

print(f"I_SN = {I_SN:.6f} uA/cm^2 at V = {V_SN:.3f} mV")

# equilibrium branches
p0 = {**p, "I_stim": 0.0}
rest, _, upper = (eq.state for eq in find_equilibria(rhs, GUESSES, p0))
opts = dict(initial_parameter_step=0.2, arclength_step=0.5, max_points=600, parameter_bounds=(-1, 80))
branches = [continue_equilibrium(rhs, y, "I_stim", p0, **opts) for y in (rest, upper)]
print(f"fold from continuation: {branches[0].parameters[branches[0].converged].max():.3f} uA/cm^2")

# sweep above onset
dI = np.concatenate([np.logspace(-3, 0, 13), np.arange(1.5, 43.3, 1.0)])
rows = []
for d in dI:
    dur = 300
    while True:  # run until five spikes
        t = np.linspace(0, dur, int(dur * 20) + 1)
        V = simulate(rhs, rest, (0, dur), {**p, "I_stim": I_SN + d}, t_eval=t).y[0]
        spikes = t[find_peaks(V, height=0)[0]]
        if len(spikes) >= 5:
            break
        dur *= 2
    T = np.diff(spikes[1:]).mean()  # mean interval after first spike
    last = t >= spikes[-2]
    rows.append((I_SN + d, T, V[last].min(), V[last].max()))
I_cyc, T, V_min, V_max = np.array(rows).T

# T ~ (I - I_SN)^(-1/2) period scaling close to onset
near = dI <= 0.1
slope, intercept = np.polyfit(np.log10(dI[near]), np.log10(T[near]), 1)
for d, period in zip(dI[near], T[near]):
    print(f"  I - I_SN = {d:.2e}: period {period:.2f} ms")
print(f"fitted exponent: {slope:.3f} (theory -0.5), over {near.sum()} currents with I - I_SN <= 0.1")

# figure
CHOSEN = [I for I, _ in CURRENTS]
fig, (bif, fi) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, height_ratios=[1.3, 1],
                              layout="constrained")

for b, colour, ls in ((branches[0], None, None), (branches[1], "black", "--")):
    ok = b.converged
    I, Veq, st = b.parameters[ok], b.states[ok, 0], b.stable[ok]
    if colour is None:
        bif.plot(I[st], Veq[st], color="black", label="rest (stable)")
        bif.plot(I[~st], Veq[~st], "--", color=C["threshold"], lw=2, label="saddle (threshold)")
    else:
        bif.plot(I, Veq, ls, color=colour, label="unstable node")
bif.plot(I_cyc, V_max, color=C["cycle"], label="spiking: max and min V")
bif.plot(I_cyc, V_min, color=C["cycle"])
bif.plot(I_SN, V_SN, "o", color="black", ms=5)
bif.annotate("SNIC", (I_SN, V_SN), xytext=(4, -14), textcoords="offset points", fontsize=8)
for I in CHOSEN:
    bif.axvline(I, color="0.7", lw=0.6, ls=":")
# columns of fig 3
for I, label in ((CHOSEN[0], "1"), ((CHOSEN[1] + CHOSEN[2]) / 2, "2, 3"), (CHOSEN[3], "4")):
    bif.text(I + 0.8, 38, label, fontsize=7, color="0.4")
bif.set(xlim=(0, 80), ylim=(-95, 45), ylabel="V (mV)")
bif.tick_params(labelbottom=False)
bif.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0, 0.9))
bif.set_title("A  bifurcation diagram in $I_{stim}$", loc="left", fontsize=10)

fi.plot(np.r_[0, I_SN, I_cyc], np.r_[0, 0, 1000 / T], color=C["cycle"])
for I in CHOSEN:
    fi.axvline(I, color="0.7", lw=0.6, ls=":")
fi.set(xlabel=r"$I_{stim}$ ($\mu$A/cm$^2$)", ylabel="firing rate (Hz)", ylim=(0, None))
fi.set_title("B  f-I curve: firing starts from zero rate", loc="left", fontsize=10)

ax = fi.inset_axes([0.64, 0.1, 0.32, 0.42])
ax.loglog(dI[near], T[near], "o", color=C["cycle"], ms=3)
ax.loglog(dI[near], 10**intercept * dI[near]**slope, color="black", lw=0.8)
ax.set_xlabel(r"$I_{stim} - I_{SN}$", fontsize=7)
ax.set_ylabel("period (ms)", fontsize=7)
ax.tick_params(labelsize=6)
ax.set_yticks([60, 100, 200, 600], ["60", "100", "200", "600"])
ax.minorticks_off()
ax.text(0.95, 0.9, f"slope {slope:.3f}", transform=ax.transAxes, ha="right", fontsize=7)

out = Path("figures")
out.mkdir(exist_ok=True)
fig.savefig(out / "fig5_bifurcation.pdf")
fig.savefig(out / "fig5_bifurcation.png", dpi=150)
