"""NCC of the source models against closest approach over object length, from results/refit_table.csv (refit_tables.py)."""
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
d = pd.read_csv("results/refit_table.csv")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for a, split in zip(ax, ("in_sample", "held_out")):
    for m, c in (("dipole", "C0"), ("spheroid", "C1"), ("cylinder", "C3"), ("cylinder_free_segments", "C2")):
        g = d[(d.model == m) & (d.split == split)].sort_values("cpa_over_L")
        if len(g): a.plot(g.cpa_over_L, g.ncc, marker="o", c=c, label=m.replace("_", " "))
    a.set_xscale("log"); a.set_xlabel("closest approach / object length"); a.set_title(split.replace("_", "-"), fontsize=10); a.grid(True, which="both", alpha=.3)
    for x in (1, 2): a.axvline(x, ls=":", c="k", alpha=.4)
    a.xaxis.set_major_locator(FixedLocator([0.4, 0.6, 0.8, 1, 1.5, 2, 3])); a.xaxis.set_minor_locator(NullLocator()); a.xaxis.set_major_formatter(ScalarFormatter())
ax[0].set_ylabel("NCC with measurement"); ax[0].legend(fontsize=8, loc="lower right"); ax[0].set_ylim(0.75, 1.0)
fig.tight_layout(); fig.savefig("results/refit_series.png", dpi=200); fig.savefig("results/refit_series.pdf"); print("saved results/refit_series.png")
