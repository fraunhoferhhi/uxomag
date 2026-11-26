"""Fit the three source models to a measured object trajectory (HHI FieldData export), in-sample and held-out.

usage: python refit_object.py FieldData.csv object.json [--iters 600] [--tag name]
object.json: {"length": m, "diameter": [base, tip], "thickness": [base, tip], "magnetization": A/m, "gradiometer_offset": 0.5,
             "rotation_columns": [tilt about x, tilt about y, heading]}   -- see objects/ for the two measured items
"""
import argparse, json, os
import numpy as np, pandas as pd
from uxomag import io, fit as F

ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("spec"); ap.add_argument("--iters", type=int, default=600); ap.add_argument("--tag", default=""); ap.add_argument("--free-segments", action="store_true", help="also fit the cylinder with one amplitude per segment")
ap.add_argument("--models", nargs="+", help="refit only these models and replace their rows in an existing results/refits/<tag>_metrics.csv")
a = ap.parse_args(); spec = json.load(open(a.spec)); tag = a.tag or os.path.basename(a.csv)[:-4]
df = io.read_hhi_fielddata(a.csv); df["X"] -= df.X.min(); df["Y"] -= df.Y.min()
fit_df, eval_df = F.block_split(df, 0.5)
os.makedirs("results/refits", exist_ok=True); rows = []; traces = {"real": df.value.to_numpy(), "real_eval": eval_df.value.to_numpy()}
print(f"{tag}: {len(df)} samples, {df.Track.nunique()} tracks, sensor height median {df.H.median():.3f} m, |value| max {abs(df.value).max():.0f} nT", flush=True)
kinds = [("dipole", False), ("spheroid", False), ("cylinder", False)] + ([("cylinder", True)] if a.free_segments else [])
if a.models:
    kinds = [(k, f) for k, f in kinds if k + ("_free_segments" if f else "") in a.models]
for kind, free in kinds:
    # HHI probe export: RotationX = pitch (tilt), RotationZ = roll (tilt), RotationY = heading (0-360 deg)
    s = F.FitSpec(kind, spec["length"], tuple(spec["diameter"]), tuple(spec["thickness"]), spec["magnetization"], gradiometer_offset=spec.get("gradiometer_offset", 0.5), free_segments=free,
                  rotation_columns=tuple(spec.get("rotation_columns", ("RotationX", "RotationZ", "RotationY"))))
    kind = kind + ("_free_segments" if free else "")
    p, m, pred = F.fit_object(s, df, iters=a.iters); rows.append(dict(model=kind, split="in_sample", **{k: v for k, v in p.items() if k != "segment_scales"}, **m)); traces[f"{kind}_in_sample"] = pred
    p2, _, _ = F.fit_object(s, fit_df, iters=a.iters)
    import torch
    with torch.no_grad():
        params = [torch.tensor(v, dtype=torch.float64) for v in (p2["x"], p2["y"], p2["depth"], p2["pitch"], p2["yaw"], np.log(p2["amplitude"]))]
        if "segment_scales" in p2: params.append(torch.log(torch.tensor(p2["segment_scales"], dtype=torch.float64)))
        pred2 = F.predict(s, params, eval_df, None).numpy()
    from uxomag.metrics import trace_metrics
    rows.append(dict(model=kind, split="held_out", **{k: v for k, v in p2.items() if k != "segment_scales"}, **trace_metrics(eval_df.value.to_numpy(), pred2))); traces[f"{kind}_held_out"] = pred2
    print(f"  {kind}: in-sample NCC {m['ncc']:.3f} rel_L2 {m['rel_l2']:.3f} lag {m['best_lag']}; held-out NCC {rows[-1]['ncc']:.3f} rel_L2 {rows[-1]['rel_l2']:.3f}", flush=True)
out = pd.DataFrame(rows)
if a.models:
    old = pd.read_csv(f"results/refits/{tag}_metrics.csv"); prev = dict(np.load(f"results/refits/{tag}_traces.npz"))
    out = pd.concat([old[~old.model.isin(a.models)], out], ignore_index=True); traces = {**prev, **traces}
out.to_csv(f"results/refits/{tag}_metrics.csv", index=False); np.savez(f"results/refits/{tag}_traces.npz", **traces)
print(out[["model", "split", "rel_l2", "nmse", "nrmse_range", "ncc", "peak_ratio", "best_lag", "depth", "pitch", "yaw", "amplitude"]].round(3).to_string(index=False))
