"""Range of validity of the truncated spheroid model.

Reference: the spheroidal shell of the 7.5 cm shell (outer semi-axes 0.12 / 0.0375 m, wall 5 mm) magnetised uniformly
along its axis, as a 1 mm grid of point dipoles. Compared on a 2 x 2 m grid of Bz at the surface for the object at
depth d (pitch 75, yaw 30): the series truncated after the dipole, after the octupole (the model of the paper) and
after 12 terms, and the reduced correction of the earlier manuscript versions.
"""
import os
import numpy as np, pandas as pd, torch
from uxomag import sources as S, metrics as M

OUT = "results"; os.makedirs(OUT, exist_ok=True)
L, DIAM, T, MAG, PITCH, YAW = 0.24, 0.075, 0.005, 1000.0, 75.0, 30.0
A, B = L / 2, DIAM / 2


def voxel_shell(h=0.001):
    g = np.arange(-A, A + h / 2, h); t = np.arange(-B, B + h / 2, h)
    X, Y, Z = np.meshgrid(t, t, g, indexing="ij")
    outer = (X**2 + Y**2) / B**2 + Z**2 / A**2 <= 1
    inner = (X**2 + Y**2) / (B - T)**2 + Z**2 / (A - T)**2 <= 1
    keep = outer & ~inner
    return np.stack([X[keep], Y[keep], Z[keep]], 1), keep.sum()


local, n = voxel_shell()
vol = S.Spheroid.volume(L, DIAM, T)
u = S.axis_from_angles(PITCH, YAW).numpy()
# rotate the local (z-axis) voxel positions onto the object axis
z = np.array([0, 0, 1.0]); v = np.cross(z, u); s, c = np.linalg.norm(v), z @ u
K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
R = np.eye(3) + K + K @ K * ((1 - c) / s**2)
rows = []
for d in (0.15, 0.18, 0.21, 0.24, 0.3, 0.36, 0.48, 0.72, 1.2):
    pos = local @ R.T + np.array([1.0, 1.0, -d])
    pts = S.grid_points(2, 2, 0.02, z=0.0)
    ref = torch.zeros(pts.shape[:-1], dtype=torch.float64)
    mom = torch.as_tensor(np.tile(MAG * vol / n * u, (4096, 1)))
    for i in range(0, len(pos), 4096):
        p = torch.as_tensor(pos[i:i + 4096]); ref += S.dipole_chain_field(pts, p, mom[:len(p)])[..., 2]
    models = {"dipole": dict(n_terms=1), "dipole + octupole": dict(n_terms=2), "12 terms": dict(n_terms=12),
              "reduced correction (earlier versions)": dict(legacy=True)}
    for name, kw in models.items():
        b = S.Spheroid(L, DIAM, T, MAG, (1.0, 1.0, -d), PITCH, YAW, **kw).field(pts)[..., 2]
        rows.append(dict(model=name, depth=d, cpa_over_L=d / L, rel_l2=M.rel_l2(b, ref), lap_err=M.laplacian_error(b, ref),
                         peak_ratio=float(b.abs().max() / ref.abs().max())))
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/spheroid_series_check.csv", index=False)
print(df.pivot(index="cpa_over_L", columns="model", values="rel_l2").round(4).to_string())
