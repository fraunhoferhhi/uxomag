"""Segment-count convergence of the segmented cylinder: relative L2 error of Bz against a 1000-segment reference."""
import itertools, os
import numpy as np, pandas as pd, torch
from uxomag import sources as S, metrics as M

OUT = "results"; os.makedirs(OUT, exist_ok=True)
LENGTHS = [0.25, 0.5, 1.0]; DEPTHS = [0.25, 0.5, 1.0, 2.0]; SENSOR_H = 0.2
SEGMENTS = [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25, 32, 40, 50, 64, 80, 100]; REF = 1000
DIAM, THK, MAG = 0.075, 0.008, 8000.0

pts = S.grid_points(10, 10, 0.02, z=SENSOR_H)
rows = []
for L, d in itertools.product(LENGTHS, DEPTHS):
    ref = S.Cylinder(L, (DIAM, DIAM), (THK, THK), MAG, (5, 5, -d), pitch=75, n_segments=REF).field(pts)[..., 2]
    for n in SEGMENTS:
        b = S.Cylinder(L, (DIAM, DIAM), (THK, THK), MAG, (5, 5, -d), pitch=75, n_segments=n).field(pts)[..., 2]
        cpa = d + SENSOR_H
        rows.append(dict(length=L, depth=d, cpa=cpa, cpa_over_L=cpa / L, num_segments=n, segment_length=L / n, rel_l2=M.rel_l2(b, ref)))
    print(f"L={L} depth={d} done", flush=True)
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/segment_convergence.csv", index=False)
df["x"] = df.segment_length / df.cpa; m = (df.rel_l2 > 1e-4) & (df.x < 0.5)
b, loga = np.polyfit(np.log(df.x[m]), np.log(df.rel_l2[m]), 1)
print(f"rel_l2 ~ {np.exp(loga):.3f} (dl/CPA)^{b:.2f};  1 % needs dl/CPA <= {np.exp((np.log(0.01)-loga)/b):.3f}, 0.1 % needs <= {np.exp((np.log(0.001)-loga)/b):.4f}")
