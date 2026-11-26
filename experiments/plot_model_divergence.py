"""Dipole and spheroid against the segmented cylinder over closest approach / object length (model_divergence_cpa.csv).

Solid: same source (reference position and moment); dashed: position, orientation and amplitude fitted to the
cylinder field. Panels (a) relative L2 error, (b) shape error after optimal scaling, (c) Laplacian error.
"""
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import pandas as pd

d = pd.read_csv("results/model_divergence_cpa.csv")
panels = [("rel_l2", r"$\varepsilon_{L_2}$"), ("shape_err", r"$E_{\mathrm{shape}}$"), ("lap_err", r"$E_{\nabla^2}$")]
fig, axes = plt.subplots(3, 1, figsize=(3.5, 5.4), sharex=True)   # one column of the paper
for ax, (col, lab), tag in zip(axes, panels, "abc"):
    for m, c in (("Dipole", "C0"), ("Spheroid", "C1")):
        for mode, ls in (("same source", "-"), ("fitted", "--")):
            g = d[(d.model == m) & (d["mode"] == mode)].sort_values("cpa_over_L")
            ax.plot(g.cpa_over_L, g[col], c=c, ls=ls, lw=1.2, label=f"{m.lower()}, {mode}")
    ax.axhline(0.1, ls=":", c="k", alpha=.5); ax.axvline(1.5, ls="-.", c="0.5", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylabel(lab, fontsize=9)
    ax.grid(True, which="both", alpha=.3); ax.tick_params(labelsize=7)
    ax.text(0.97, 0.92, f"({tag})", transform=ax.transAxes, ha="right", va="top", fontsize=9)
axes[-1].set_xlabel("closest approach / object length", fontsize=8)
axes[0].legend(fontsize=6.5, frameon=False, loc="lower left")
fig.align_ylabels(axes)
fig.tight_layout(h_pad=0.4); fig.savefig("results/model_divergence.pdf", bbox_inches="tight"); fig.savefig("results/model_divergence.png", dpi=200, bbox_inches="tight")
print("saved results/model_divergence.pdf")
