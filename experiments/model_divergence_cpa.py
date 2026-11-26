"""Dipole and spheroid against the segmented cylinder as a function of closest approach over object length.

Each simpler model is evaluated twice: at the reference position and moment ("same source"), which measures how far
the models differ for one object, and after fitting its position, orientation and amplitude to the reference field
("fitted"), which is what a fit to measured data does and is what Tables I and II report. The spheroid is the
dipole + exact octupole series of `sources.Spheroid`; the reduced correction of the earlier manuscript versions is
written to the table as `Spheroid (legacy)`.
"""
import os
import math
import numpy as np, pandas as pd, torch
from uxomag import sources as S, metrics as M

OUT = "results"; os.makedirs(OUT, exist_ok=True)
L, D, T, MAG = 0.24, (0.075, 0.055), (0.005, 0.004), 19500.0          # 7.5 cm shell
PITCH, YAW = 75.0, 30.0
DEPTHS = np.round(np.concatenate([np.arange(0.15, 1.0, 0.025), np.arange(1.0, 3.01, 0.1)]), 3)
pts = S.grid_points(10, 10, 0.02, z=0.0)


def build(name, x, y, z, pitch, yaw, amp):
    if name == "Dipole":
        return S.Dipole(amp, (x, y, z), pitch, yaw)
    return S.Spheroid(L, D[0], T[0], amp, (x, y, z), pitch, yaw, legacy=(name == "Spheroid (legacy)"))


def fit(name, ref_fn, d, amp0):
    """Least-squares fit of position, orientation and amplitude to the reference Bz on a window around the object."""
    half, res = min(5.0, 0.5 + 3 * d), max(0.02, d / 15)
    win = S.grid_points(2 * half, 2 * half, res, z=0.0, origin=(5 - half, 5 - half))
    ref = ref_fn(win)
    scale = float(ref.abs().max())
    p = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (5.0, 5.0, -d, PITCH, YAW, math.log(amp0))]
    opt = torch.optim.LBFGS(p, max_iter=300, tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        b = build(name, *p[:5], torch.exp(p[5])).field(win)[..., 2]
        loss = torch.mean(((b - ref) / scale) ** 2)
        loss.backward()
        return loss
    opt.step(closure)
    return [float(v) for v in p[:5]] + [math.exp(float(p[5]))]


rows = []
for d in DEPTHS:
    cyl = S.Cylinder(L, D, T, MAG, (5, 5, -d), PITCH, YAW, n_segments=100)
    ref = cyl.field(pts)[..., 2]
    amps = {"Dipole": MAG * S.shell_volume(L, D, T), "Spheroid": MAG, "Spheroid (legacy)": MAG}
    for name, a0 in amps.items():
        for mode in ("same source", "fitted"):
            if mode == "fitted" and name == "Spheroid (legacy)":
                continue
            par = [5.0, 5.0, -d, PITCH, YAW, a0] if mode == "same source" else fit(name, lambda q: cyl.field(q)[..., 2], d, a0)
            with torch.no_grad():
                b = build(name, *par).field(pts)[..., 2]
            shape, k = M.shape_error(b, ref)
            rows.append(dict(model=name, mode=mode, depth=float(d), cpa_over_L=float(d) / L, rel_l2=M.rel_l2(b, ref),
                             shape_err=shape, scale=k, lap_err=M.laplacian_error(b, ref),
                             peak_ratio=float(abs(b).max() / abs(ref).max()), fit_depth=-par[2], fit_amp=par[5]))
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/model_divergence_cpa.csv", index=False)
cols = ["model", "mode", "cpa_over_L", "rel_l2", "shape_err", "lap_err", "peak_ratio", "fit_depth"]
for r in (0.7, 1, 1.5, 2, 3, 5):
    i = (df.cpa_over_L - r).abs().idxmin(); d = df.loc[i, "depth"]
    print(df[(df.depth == d)][cols].round(3).to_string(index=False, header=(r == 0.7)))
