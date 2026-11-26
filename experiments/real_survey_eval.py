"""Real-survey evaluation against known objects (SENSYS ASC export + object list with UTM coordinates).

Per listed object: measured versus gridded peak-to-peak in a window around it, localisation error of the strongest
extremum, and detection above k times the background RMS; unlisted anomalies above threshold; and a leave-one-channel-
out score (grid from the other channels, score at the held-out channel's samples).

usage: python real_survey_eval.py survey.asc objects.csv [--res 0.05] [--external module:function] [--kriging]
The external gridder must have the signature grid(df, width, height, resolution) -> (ny, nx) array (row 0 at y = 0).
"""
import argparse, importlib, os
import numpy as np, pandas as pd
from scipy.ndimage import maximum_filter, label
from uxomag import io, gridders as G


def load_external(spec):
    mod, fn = spec.split(":"); return getattr(importlib.import_module(mod), fn)


def window(arr, res, x, y, r):
    ny, nx = arr.shape; ix, iy = int(x / res), int(y / res); k = int(r / res)
    return arr[max(iy - k, 0): iy + k, max(ix - k, 0): ix + k], (max(iy - k, 0), max(ix - k, 0))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("asc"); ap.add_argument("objects"); ap.add_argument("--res", type=float, default=0.05)
    ap.add_argument("--external", default=None); ap.add_argument("--kriging", action="store_true"); ap.add_argument("--k", type=float, default=5.0); ap.add_argument("--tag", default=""); ap.add_argument("--level", action="store_true", help="remove per-track, per-channel medians before gridding")
    a = ap.parse_args()
    df = io.read_sensys_asc(a.asc); obj = io.read_object_list(a.objects)
    if a.level: df = G.level_channels(df)
    x0, y0 = df.X.min(), df.Y.min(); df["X"] -= x0; df["Y"] -= y0; obj["x"] = obj.X - x0; obj["y"] = obj.Y - y0
    W, H = float(np.ceil(df.X.max())), float(np.ceil(df.Y.max()))
    gridders = {"linear": G.linear, "cubic": G.cubic}
    if a.kriging: gridders["kriging"] = G.kriging
    if a.external: gridders["external"] = load_external(a.external)
    os.makedirs("results", exist_ok=True); rows, loco = [], []
    # background RMS of the measurement far from listed objects
    far = np.ones(len(df), bool)
    for _, o in obj.iterrows(): far &= np.hypot(df.X - o.x, df.Y - o.y) > 2.0
    bg_rms = float(df.value[far].std())
    print(f"survey {W:.0f} x {H:.0f} m, {len(df)} samples, {df.Channel.nunique()} channels, {len(obj)} objects; background RMS {bg_rms:.2f} nT", flush=True)
    for name, g in gridders.items():
        grid = g(df, W, H, a.res)
        for _, o in obj.iterrows():
            r = max(0.75, 1.5 * float(o.Depth))
            near = df[np.hypot(df.X - o.x, df.Y - o.y) < r]
            meas_ptp = float(np.percentile(near.value, 99) - np.percentile(near.value, 1)) if len(near) > 10 else np.nan
            w, (oy, ox) = window(grid, a.res, o.x, o.y, r)
            if w.size == 0: continue
            iy, ix = np.unravel_index(np.argmax(np.abs(w)), w.shape)
            rows.append(dict(method=name, object=int(o.ObjectID), depth=float(o.Depth), caliber=float(o.Caliber), meas_ptp=meas_ptp, grid_ptp=float(np.ptp(w)),
                             ptp_ratio=float(np.ptp(w) / meas_ptp) if meas_ptp else np.nan, loc_err_m=float(np.hypot((ox + ix + 0.5) * a.res - o.x, (oy + iy + 0.5) * a.res - o.y)),
                             detected=bool(np.ptp(w) > a.k * bg_rms)))
        thr = a.k * bg_rms; ext = (np.abs(grid) == maximum_filter(np.abs(grid), size=int(1.0 / a.res))) & (np.abs(grid) > thr)
        lab, n = label(ext); unl = 0
        for j in range(1, n + 1):
            iy, ix = np.argwhere(lab == j)[0]; x, y = (ix + 0.5) * a.res, (iy + 0.5) * a.res
            if np.hypot(obj.x - x, obj.y - y).min() > 1.5: unl += 1
        rows.append(dict(method=name, object=-1, unlisted_anomalies=unl, n_extrema=n))
        # leave-one-channel-out
        for c in sorted(df.Channel.unique()):
            tr, te = df[df.Channel != c], df[df.Channel == c]
            gc = g(tr, W, H, a.res)
            ix = np.clip((te.X / a.res).astype(int), 0, gc.shape[1] - 1); iy = np.clip((te.Y / a.res).astype(int), 0, gc.shape[0] - 1)
            pred = gc[iy, ix]; d = pred - te.value.to_numpy()
            nearobj = np.zeros(len(te), bool)
            for _, o in obj.iterrows(): nearobj |= (np.hypot(te.X - o.x, te.Y - o.y) < 1.0).to_numpy()
            loco.append(dict(method=name, channel=int(c), rmse_all=float(np.sqrt(np.mean(d ** 2))), rmse_near_objects=float(np.sqrt(np.mean(d[nearobj] ** 2))) if nearobj.any() else np.nan,
                             ncc_near_objects=float(np.corrcoef(pred[nearobj], te.value.to_numpy()[nearobj])[0, 1]) if nearobj.sum() > 10 else np.nan))
        print(f"{name}: done", flush=True)
    tag = ("_" + a.tag) if a.tag else ""
    R = pd.DataFrame(rows); L = pd.DataFrame(loco); R.to_csv(f"results/real_survey_objects{tag}.csv", index=False); L.to_csv(f"results/real_survey_loco{tag}.csv", index=False)
    pd.set_option("display.width", 220)
    per = R[R.object > 0]
    print("\n=== per-object medians by method"); print(per.groupby("method")[["ptp_ratio", "loc_err_m"]].median().round(3).join(per.groupby("method").detected.mean().round(3)).to_string())
    print("\n=== detection rate by depth class"); per["depth_class"] = pd.cut(per.depth, [0, 0.3, 0.6, 1.0, 3.0]); print(per.groupby(["depth_class", "method"], observed=True).detected.mean().round(2).unstack().to_string())
    print("\n=== unlisted anomalies (> k x background RMS, > 1.5 m from any listed object)"); print(R[R.object == -1][["method", "unlisted_anomalies", "n_extrema"]].to_string(index=False))
    print("\n=== leave-one-channel-out (median over channels)"); print(L.groupby("method")[["rmse_all", "rmse_near_objects", "ncc_near_objects"]].median().round(3).to_string())


if __name__ == "__main__":
    main()
