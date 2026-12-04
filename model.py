import numpy as np

#  sejnowski (2008) eqs 2-6. 
PARAMS = dict(
    E_Na=50.0, E_K=-100.0, E_leak=-70.0,  # mV
    g_fast=20.0, g_slow=20.0, g_leak=2.0,  # mS/cm^2
    C=2.0,  # uF/cm^2
    phi_w=0.15,
    beta_m=-1.2, gamma_m=18.0,  # mV
    beta_w=0.0, gamma_w=10.0,  # mV
    I_stim=0.0,  # uA/cm^2
)


def m_inf(V, p):
    return 0.5 * (1 + np.tanh((V - p["beta_m"]) / p["gamma_m"]))


def w_inf(V, p):
    return 0.5 * (1 + np.tanh((V - p["beta_w"]) / p["gamma_w"]))


def tau_w(V, p):
    return 1 / np.cosh((V - p["beta_w"]) / (2 * p["gamma_w"]))


def rhs(t, y, p):
    V, w = y
    I_fast = p["g_fast"] * m_inf(V, p) * (V - p["E_Na"])
    I_slow = p["g_slow"] * w * (V - p["E_K"])
    I_leak = p["g_leak"] * (V - p["E_leak"])
    dV = (p["I_stim"] - I_fast - I_slow - I_leak) / p["C"]
    dw = p["phi_w"] * (w_inf(V, p) - w) / tau_w(V, p)
    return np.array([dV, dw])


if __name__ == "__main__":
    from scipy.integrate import solve_ivp

    #  no input cell settles 
    sol = solve_ivp(rhs, (0, 500), [-70.0, 0.0], args=(PARAMS,),
                    method="LSODA", rtol=1e-8, atol=1e-10)
    V_rest, w_rest = sol.y[:, -1]
    print(f"rest: V = {V_rest:.3f} mV, w = {w_rest:.2e}")
    print(f"w_inf at rest = {w_inf(V_rest, PARAMS):.2e}")
