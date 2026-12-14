import numpy as np
import matplotlib.pyplot as plt

R, r = 3.0, 1.0

shapes = {
    "sphere": {
        "param": lambda u, v: (np.sin(v) * np.cos(u),
                               np.sin(v) * np.sin(u),
                               np.cos(v)),
        "u_range": (0, 2 * np.pi),
        "v_range": (0, np.pi),
    },
    "torus": {
        "param": lambda u, v: ((R + r * np.cos(v)) * np.cos(u),
                               (R + r * np.cos(v)) * np.sin(u),
                               r * np.sin(v)),
        "u_range": (0, 2 * np.pi),
        "v_range": (0, 2 * np.pi),
    },

    "saddle": {
        "param": lambda u, v: (u, v, u**2 - v**2),
        "u_range": (0, 2 * np.pi),
        "v_range": (-1,1)
    },

    "catenoid": {
        "param": lambda u, v: (np.cosh(v) * np.cos(u), np.cosh(v) * np.sin(u), v),
        "u_range": (0, 2 * np.pi), 
        "v_range": (-1.5, 1.5),
    },

    "helicoid": {
        "param": lambda u, v: (np.sinh(v) * np.cos(u), np.sinh(v) * np.sin(u), u),
        "u_range": (0, 2 * np.pi),
        "v_range": (-1, 4)
    },

    "bump": {
        "param": lambda u, v: (u, v, np.exp(-(u**2 + v**2))),
        "u_range": (-20,20),
        "v_range": (-20,20),
    },
}

for name, shape in shapes.items():
    data = np.loadtxt(f"../data/{name}.csv", delimiter=",", skiprows=1)
    x, y, z = data[:, 2], data[:, 3], data[:, 4] # get columns

    u, v = np.meshgrid(np.linspace(*shape["u_range"], 80),
                       np.linspace(*shape["v_range"], 40)) # unpack the 
    X, Y, Z = shape["param"](u, v)

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(projection="3d")

    ax.plot_surface(X, Y, Z, color="lightblue", alpha=0.3, linewidth=0)
    ax.plot(x, y, z, color="red", linewidth=2, label="geodesic")
    ax.scatter(x[0], y[0], z[0], color="green", s=50, label="start")

    lim = max(np.abs(X).max(), np.abs(Y).max(), np.abs(Z).max())
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    ax.legend()

    plt.savefig(f"../figures/{name}.pdf", bbox_inches="tight")
    plt.show()