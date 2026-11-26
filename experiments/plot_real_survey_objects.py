"""Per-object evaluation of the gridding methods on the real survey, without object coordinates.

(a) gridded against measured peak-to-peak amplitude at each listed object; (b) measured peak-to-peak against burial
depth, marked by whether the network's map detects the object. The dotted lines mark the detection threshold
(k times the background RMS). Reads results/real_survey_objects_levelled.csv (real_survey_eval.py --level).

usage: python plot_real_survey_objects.py [--bg-rms 21.54] [--k 5]
"""
import argparse
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--csv", default="results/real_survey_objects_levelled.csv")
ap.add_argument("--bg-rms", type=float, default=21.54); ap.add_argument("--k", type=float, default=5.0)
a = ap.parse_args(); thr = a.k * a.bg_rms
d = pd.read_csv(a.csv); d = d[d.object.notna() & (d.object > 0)].copy(); d["detected"] = d.detected.astype(str) == "True"
names = {"external": ("network", "C3", "o"), "linear": ("linear", "C0", "s"), "cubic": ("cubic", "C7", "^")}

fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.7))      # two columns of the paper
lo, hi = 1, 1e4
for m in ("cubic", "linear", "external"):
    g = d[d.method == m]; lab, c, mk = names[m]
    ax[0].scatter(g.meas_ptp, g.grid_ptp, s=14, c=c, marker=mk, alpha=.8, label=lab, edgecolors="none")
ax[0].plot([lo, hi], [lo, hi], c="k", lw=.8)
ax[0].axvline(thr, ls=":", c="k", alpha=.6); ax[0].axhline(thr, ls=":", c="k", alpha=.6)
ax[0].set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), xlabel="measured peak-to-peak (nT)", ylabel="gridded peak-to-peak (nT)")
ax[0].legend(fontsize=7, frameon=False, loc="upper left"); ax[0].text(0.97, 0.05, "(a)", transform=ax[0].transAxes, ha="right")

g = d[d.method == "external"]
cal = g.caliber.to_numpy(float); size = 10 + 30 * (np.log10(cal) - np.log10(cal.min())) / (np.log10(cal.max()) - np.log10(cal.min()))
for det, face in ((True, "C3"), (False, "none")):
    s = g.detected.to_numpy() == det
    ax[1].scatter(g.depth[s], g.meas_ptp[s], s=size[s], facecolors=face, edgecolors="C3", lw=.8, label="detected" if det else "not detected")
ax[1].axhline(thr, ls=":", c="k", alpha=.6)
ax[1].set(yscale="log", ylim=(lo, hi), xlabel="burial depth (m)", ylabel="measured peak-to-peak (nT)")
ax[1].legend(fontsize=7, frameon=False, loc="upper right"); ax[1].text(0.97, 0.05, "(b)", transform=ax[1].transAxes, ha="right")
for x in ax: x.tick_params(labelsize=7); x.xaxis.label.set_size(8); x.yaxis.label.set_size(8); x.grid(True, which="major", alpha=.3)
fig.tight_layout(); fig.savefig("results/real_survey_objects.pdf", bbox_inches="tight"); fig.savefig("results/real_survey_objects.png", dpi=200, bbox_inches="tight")

for m, g in d.groupby("method"):
    above = g.meas_ptp > thr
    print(f"{m:9s} detected {g.detected.sum():2d}/{len(g)}; measured above threshold {above.sum()}, of these detected {(above & g.detected).sum()}; "
          f"detected below it {(~above & g.detected).sum()}; median ratio above threshold {np.median(g.grid_ptp[above] / g.meas_ptp[above]):.2f}")
