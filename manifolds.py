import numpy as np
from scipy.integrate import solve_ivp

from equilibria import analytical_jacobian
from model import rhs

BOX = (-95, 50, -0.05, 0.35)  


def _leaves_box(t, y):
    return min(y[0] - BOX[0], BOX[1] - y[0], y[1] - BOX[2], BOX[3] - y[1])


_leaves_box.terminal = True


def manifold(saddle, p, which="stable", eps=1e-3, t_max=500):
    # both branches of the saddle's stable or unstable manifold
    ev, vec = np.linalg.eig(analytical_jacobian(saddle, p))
    v = vec[:, np.argmin(ev.real) if which == "stable" else np.argmax(ev.real)].real
    sign = -1 if which == "stable" else 1  # integrate backwards in time
    f = lambda t, y: sign * rhs(t, y, p)
    return [solve_ivp(f, (0, t_max), saddle + s * eps * v, events=_leaves_box,
                      rtol=1e-9, atol=1e-12, max_step=0.1).y for s in (1, -1)]


def threshold_voltage(stable, w):
    # V where the threshold curve sits at a given w
    V, W = np.hstack(stable)
    order = np.argsort(W)
    return np.interp(w, W[order], V[order])
