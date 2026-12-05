import numpy as np
from scipy.optimize import minimize_scalar
from semtm0009 import classify_eigenvalues, find_equilibria, numerical_jacobian

from model import PARAMS, m_inf, w_inf, tau_w, rhs


def voltage_nullcline(V, p):
    # w whn dV/dt = 0. undefined at V = E_K
    I_fast = p["g_fast"] * m_inf(V, p) * (V - p["E_Na"])
    I_leak = p["g_leak"] * (V - p["E_leak"])
    return (p["I_stim"] - I_fast - I_leak) / (p["g_slow"] * (V - p["E_K"]))


def w_nullcline(V, p):
    return w_inf(V, p)


def analytical_jacobian(y, p):
    V, w = y
    m, wi, tau = m_inf(V, p), w_inf(V, p), tau_w(V, p)
    # tanh gate are d/dV 0.5[1 + tanh((V - b)/g)] = 2 x (1 - x) / g
    dm = 2 * m * (1 - m) / p["gamma_m"]
    dwi = 2 * wi * (1 - wi) / p["gamma_w"]
    dtau = -tau * np.tanh((V - p["beta_w"]) / (2 * p["gamma_w"])) / (2 * p["gamma_w"])
    j11 = -(p["g_fast"] * (dm * (V - p["E_Na"]) + m) + p["g_slow"] * w + p["g_leak"]) / p["C"]
    j12 = -p["g_slow"] * (V - p["E_K"]) / p["C"]
    j21 = p["phi_w"] * (dwi * tau - (wi - w) * dtau) / tau**2
    j22 = -p["phi_w"] / tau
    return np.array([[j11, j12], [j21, j22]])


GUESSES = [[V, w] for V in np.linspace(-85, 40, 26) for w in np.linspace(0, 0.4, 9)]


def steady_state_current(V, p):
    # current holds at V with w steady state
    return (p["g_fast"] * m_inf(V, p) * (V - p["E_Na"]) + p["g_slow"] * w_inf(V, p) * (V - p["E_K"])
            + p["g_leak"] * (V - p["E_leak"]))


def rheobase(p):
    # the saddle-node fold is hump of the steady state i-v curve
    rest, saddle = find_equilibria(rhs, GUESSES, {**p, "I_stim": 0.0})[:2]
    fold = minimize_scalar(lambda V: -steady_state_current(V, p), method="bounded",
                           bounds=(rest.state[0], saddle.state[0]), options={"xatol": 1e-10})
    return -fold.fun, fold.x


I_SN, V_SN = rheobase(PARAMS)

# step currents used in every figure
CURRENTS = [(30.0, "below rheobase"), (float(np.floor(I_SN * 10)) / 10, "just below"),
            (float(np.ceil(I_SN * 10)) / 10, "just above"), (60.0, "well above")]


if __name__ == "__main__":
    print(f"rheobase I_SN = {I_SN:.6f} uA/cm^2 at V = {V_SN:.3f} mV")
    for I in (0.0, 40.0):
        p = {**PARAMS, "I_stim": I}
        print(f"I_stim = {I:g} uA/cm^2")
        for eq in find_equilibria(rhs, GUESSES, p):
            J = analytical_jacobian(eq.state, p)
            ev = np.linalg.eigvals(J)
            err = np.max(np.abs(J - numerical_jacobian(rhs, eq.state, p)))
            print(f"  V = {eq.state[0]:8.3f} mV, w = {eq.state[1]:.2e}: "
                  f"{classify_eigenvalues(ev):14s} eigenvalues {np.round(ev, 4)}, "
                  f"jacobian error {err:.1e}")
