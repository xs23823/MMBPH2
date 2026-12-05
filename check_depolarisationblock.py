import numpy as np
from semtm0009 import continue_equilibrium, find_equilibria, simulate

from equilibria import GUESSES, I_SN, analytical_jacobian
from model import PARAMS, rhs

# does firing stop at high I_stim?
p0 = {**PARAMS, "I_stim": 0.0}
rest, _, upper = (eq.state for eq in find_equilibria(rhs, GUESSES, p0))
b = continue_equilibrium(rhs, upper, "I_stim", p0, initial_parameter_step=1.0, arclength_step=5.0,
                         max_points=3000, parameter_bounds=(-1, 2000))
ok = b.converged
I, states, stable = b.parameters[ok], b.states[ok], b.stable[ok]
i = np.argmax(stable)
re = [np.linalg.eigvals(analytical_jacobian(states[k], {**PARAMS, "I_stim": I[k]})).real.max() for k in (i - 1, i)]
I_H = I[i - 1] + (I[i] - I[i - 1]) * re[0] / (re[0] - re[1])  # where the real part crosses zero
ev = np.linalg.eigvals(analytical_jacobian(states[i], {**PARAMS, "I_stim": I[i]}))
print(f"upper equilibrium turns stable between I_stim = {I[i - 1]:.1f} and {I[i]:.1f} uA/cm^2, "
      f"interpolated hopf at {I_H:.1f} ({I_H / I_SN:.0f} x rheobase), eigenvalues there {np.round(ev, 3)}")

for I_stim in I_H * np.array([0.1, 0.4, 0.7, 0.9, 0.97, 0.99, 1.01]):  # closer together near the hopf
    t = np.linspace(400, 600, 20001)
    V = simulate(rhs, rest, (0, 600), {**PARAMS, "I_stim": I_stim}, t_eval=t).y[0]
    print(f"I_stim = {I_stim:.0f} ({I_stim / I_H:.2f} x hopf): V oscillates between {V.min():.1f} and {V.max():.1f} mV")
