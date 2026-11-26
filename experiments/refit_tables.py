"""Assemble the source-model tables of the paper from refit outputs (results/refits/<tag>_metrics.csv).

usage: python refit_tables.py "shell_122214:0.063" "shell_122058:0.086" ... [--length 0.24] [--radius 0.0375]
Each argument is <tag>:<sensor height in m>; CPA/L is computed with the object centre `radius` above ground.
Prints a markdown table (in-sample / held-out NCC per model) and writes results/refit_table.csv.
"""
import argparse, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("items", nargs="+"); ap.add_argument("--length", type=float, default=0.24); ap.add_argument("--radius", type=float, default=0.0375)
a = ap.parse_args(); rows = []
for it in a.items:
    tag, h = it.split(":"); h = float(h)
    df = pd.read_csv(f"results/refits/{tag}_metrics.csv"); df["tag"] = tag; df["sensor_h"] = h; df["cpa_over_L"] = (h + a.radius) / a.length; rows.append(df)
d = pd.concat(rows); d.to_csv("results/refit_table.csv", index=False)
t = d.pivot_table(index=["tag", "sensor_h", "cpa_over_L"], columns=["model", "split"], values="ncc")
models = [m for m in ("dipole", "spheroid", "cylinder", "cylinder_free_segments") if m in d.model.unique()]
print("| tag | h (m) | CPA/L | " + " | ".join(models) + " |"); print("|---|---|---|" + "---|" * len(models))
for (tag, h, c), r in t.iterrows():
    cells = []
    for m in models:
        try: cells.append(f"{r[(m, 'in_sample')]:.2f} / {r[(m, 'held_out')]:.2f}")
        except KeyError: cells.append("--")
    print(f"| {tag} | {h:.3f} | {c:.2f} | " + " | ".join(cells) + " |")
