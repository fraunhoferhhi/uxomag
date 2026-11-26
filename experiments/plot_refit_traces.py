"""Measured trace against the three fitted source models for one survey (results/refits/<tag>_traces.npz from refit_object.py).

usage: python plot_refit_traces.py <tag> --csv FieldData.csv [--out name]
The x axis is the cumulative survey path distance computed from the recorded positions in the CSV.
"""
import argparse, numpy as np, matplotlib
from uxomag.io import read_hhi_fielddata
matplotlib.use("Agg"); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--csv", required=True); ap.add_argument("--out")
a = ap.parse_args(); z = np.load(f"results/refits/{a.tag}_traces.npz"); df = read_hhi_fielddata(a.csv); assert len(df) == len(z["real"])
x = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(df.X.to_numpy(float)), np.diff(df.Y.to_numpy(float))))])
fig, ax = plt.subplots(3, 1, figsize=(7, 5.2), sharex=True, sharey=True)
for axi, (m, c) in zip(ax, (("dipole", "C3"), ("spheroid", "C0"), ("cylinder", "C2"))):
    axi.plot(x, z["real"], c="k", lw=0.8, label="measurement"); axi.plot(x, z[f"{m}_in_sample"], c=c, lw=0.8, label=m)
    axi.legend(loc="upper right", fontsize=8, frameon=False); axi.set_ylabel("nT"); axi.grid(True, alpha=.3)
ax[-1].set_xlabel("survey path distance (m)"); fig.tight_layout()
out = a.out or f"results/refit_traces_{a.tag}"; fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=200); print("saved", out + ".pdf")
