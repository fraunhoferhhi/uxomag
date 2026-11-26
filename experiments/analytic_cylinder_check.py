"""Dipole chain versus the closed-form field of a uniformly magnetised, tapered hollow cylinder (Magpylib)."""
import os, sys
import numpy as np, pandas as pd, torch
from uxomag import sources as S, metrics as M
try:
    import magpylib as magpy
except ImportError:
    sys.exit("magpylib is required: pip install magpylib")

OUT = "results"; os.makedirs(OUT, exist_ok=True)
L, D, T, MAG = 0.24, (0.075, 0.055), (0.005, 0.004), 19500.0
pts = S.grid_points(6, 6, 0.05, z=0.0); flat = pts.reshape(-1, 3).numpy()

def analytic(depth, n=48):
    zs = np.linspace(-L / 2, L / 2, n + 1); zc = 0.5 * (zs[1:] + zs[:-1]); h = zs[1] - zs[0]
    d = np.linspace(D[0], D[1], n); t = np.linspace(T[0], T[1], n)
    col = magpy.Collection(*[magpy.magnet.CylinderSegment(dimension=(di / 2 - ti, di / 2, h, 0, 360), polarization=(0, 0, S.MU0 * MAG), position=(0, 0, z)) for z, di, ti in zip(zc, d, t)])
    col.rotate_from_angax(90, "y", anchor=(0, 0, 0)); col.move((3, 3, depth))       # horizontal along +x
    return torch.as_tensor(col.getB(flat)[:, 2]).reshape(pts.shape[:2])

rows = []
for depth in (-0.15, -0.25, -0.5, -1.0):
    ref = analytic(depth)
    for n in (5, 10, 50, 200):
        b = S.Cylinder(L, D, T, MAG, (3, 3, depth), pitch=90, yaw=0, n_segments=n).field(pts)[..., 2]
        shape, k = M.shape_error(b, ref)
        rows.append(dict(cpa_over_L=abs(depth) / L, segments_per_length=n, rel_l2=M.rel_l2(b, ref), scale=k, shape_err=shape, peak_ratio=float(abs(b).max() / abs(ref).max())))
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/analytic_cylinder_check.csv", index=False)
print(df.pivot_table(index="cpa_over_L", columns="segments_per_length", values="rel_l2").round(4).to_string())
