#!/usr/bin/env python3
"""plot_fields.py -- draws the heat / radiation / shock-wave maps from the down-sampled dumps.

  ./bin/sim_seq -t 0   -s 4 -d results/init   # state at t = 0 s
  ./bin/sim_seq -t 100 -s 4 -d results/final  # state at t = 100 s   (mpi_sync / mpi_async accept the same -d / -s)
  python3 scripts/plot_fields.py results/init results/final results/fig_fields.png [half_width_in_dump_cells]
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p0, p1, out = sys.argv[1], sys.argv[2], sys.argv[3]
half = int(sys.argv[4]) if len(sys.argv) > 4 else 75
stride_m = 25.0 * (int(sys.argv[5]) if len(sys.argv) > 5 else 4)      # metres per dump cell (cell = 25 m)
names = [("heat", "Heat (normalised temperature)", "inferno"),
         ("rad", "Radioactive contamination (normalised)", "viridis"),
         ("shock", "Shock wave over-pressure [kPa]", "seismic")]
fig, axs = plt.subplots(2, 3, figsize=(13, 8))
for r, (pref, title) in enumerate(((p0, "t = 0 s"), (p1, "t = 100 s"))):
    for c, (n, lab, cmap) in enumerate(names):
        a = np.loadtxt(f"{pref}_{n}.csv", delimiter=",")
        m = a.shape[0] // 2
        a = a[m - half:m + half, m - half:m + half]
        v = np.abs(a).max() or 1.0
        ext = [-half * stride_m / 1000, half * stride_m / 1000] * 2
        im = axs[r, c].imshow(a, cmap=cmap, extent=ext, origin="upper",
                              vmin=(-v if n == "shock" else 0), vmax=v)
        axs[r, c].set_title(f"{lab}\n{title}", fontsize=9)
        axs[r, c].set_xlabel("x [km]"); axs[r, c].set_ylabel("y [km]")
        fig.colorbar(im, ax=axs[r, c], fraction=0.046)
fig.suptitle("DF-61 detonation (5000 kt) - simulation maps around ground zero", fontsize=12)
fig.tight_layout(); fig.savefig(out, dpi=130)
