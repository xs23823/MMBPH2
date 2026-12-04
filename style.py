# colourblind theme :)
C = dict(
    v_null="#0072B2",     
    w_null="#E69F00",     
    threshold="#CC79A7",  
    cycle="#009E73",     
    traj="black",
    fail="#999999",       
    field="0.85",         
)

FIXED_POINTS = {
    "stable node": dict(marker="o", mfc="black", label="stable node"),
    "saddle": dict(marker="X", mfc="black", label="saddle"),
    "unstable node": dict(marker="o", mfc="white", label="unstable node"),
}


def plot_fixed_points(ax, equilibria):
    for eq in equilibria:
        ax.plot(*eq.state, ls="", mec="black", ms=7, zorder=5, **FIXED_POINTS[eq.classification])
