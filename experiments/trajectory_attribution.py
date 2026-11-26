"""Does trajectory error explain the residual of the source-model fits (sample lag, peak under-estimation)?

For each measured survey the fitted dipole (results/refits/<tag>_metrics.csv) is taken as the true source. A synthetic
measurement is made along the recorded trajectory as the sensor would have seen it if the recorded positions were in
error: the positions are perturbed with the movement model of `uxomag.survey.MovementModel` (horizontal and height
jitter, RMS sigma) and the readings are delayed against the positions by a latency of k samples within each track.
The dipole is then refitted on the unperturbed (recorded) trajectory, exactly as for the real data, and the residual
is summarised with the same metrics: NCC, peak ratio, best lag. The real residuals are printed alongside.

usage: python trajectory_attribution.py "shell_122214:<csv>" ... [--seeds 4]
"""
import argparse, json
import numpy as np, pandas as pd, torch
from uxomag import io, fit as F
from uxomag.survey import MovementModel
from uxomag.metrics import trace_metrics

ap = argparse.ArgumentParser(); ap.add_argument("items", nargs="+"); ap.add_argument("--seeds", type=int, default=4)
ap.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.01, 0.02, 0.04])
ap.add_argument("--latencies", type=int, nargs="+", default=[0, 4, 8, 12]); ap.add_argument("--iters", type=int, default=300)
a = ap.parse_args()
torch.set_num_threads(4)


def delay(values, track, k):
    """Readings delayed by k samples against the positions, within each track (edges padded)."""
    out = values.copy()
    if k == 0:
        return out
    for t in np.unique(track):
        i = np.flatnonzero(track == t); v = values[i]
        out[i] = np.concatenate([np.full(k, v[0]), v[:-k]]) if len(v) > k else v
    return out


rows = []
for item in a.items:
    tag, csv = item.split(":", 1)
    spec_file = "objects/shell_75mm.json" if tag.startswith("shell") else "objects/projectile_85mm.json"
    sp = json.load(open(spec_file))
    spec = F.FitSpec("dipole", sp["length"], tuple(sp["diameter"]), tuple(sp["thickness"]), sp["magnetization"],
                     gradiometer_offset=sp.get("gradiometer_offset", 0.5), rotation_columns=tuple(sp["rotation_columns"]))
    df = io.read_hhi_fielddata(csv); df["X"] -= df.X.min(); df["Y"] -= df.Y.min()
    res = pd.read_csv(f"results/refits/{tag}_metrics.csv")
    p = res[(res.model == "dipole") & (res.split == "in_sample")].iloc[0]
    truth = [torch.tensor(v, dtype=torch.float64) for v in (p.x, p.y, p.depth, p.pitch, p.yaw, np.log(p.amplitude))]
    rows.append(dict(tag=tag, case="real", sigma=np.nan, latency=np.nan, seed=0, ncc=p.ncc, peak_ratio=p.peak_ratio,
                     best_lag=p.best_lag, ncc_at_best_lag=p.ncc_at_best_lag))
    print(f"{tag}: real NCC {p.ncc:.3f} peak {p.peak_ratio:.2f} lag {p.best_lag}", flush=True)
    track = df.Track.to_numpy()
    for sigma in a.sigmas:
        for k in a.latencies:
            for seed in range(a.seeds if sigma > 0 else 1):
                rng = np.random.default_rng(seed)
                d = df.copy()
                if sigma > 0:
                    mv = MovementModel(sigma_xy=sigma, sigma_z=sigma, sigma_tilt=0.0).generate(len(d), rng)
                    d["X"] += mv["dx"]; d["Y"] += mv["dy"]; d["H"] += mv["dz"]
                with torch.no_grad():
                    clean = F.predict(spec, truth, d, None).numpy()
                syn = df.copy(); syn["value"] = delay(clean, track, k)
                q, m, _ = F.fit_object(spec, syn, iters=a.iters, starts=[(float(p.pitch), float(p.yaw))], seed=seed)
                rows.append(dict(tag=tag, case="synthetic", sigma=sigma, latency=k, seed=seed, **{c: m[c] for c in ("ncc", "peak_ratio", "best_lag", "ncc_at_best_lag")},
                                 depth_shift=q["depth"] - p.depth))
            r = pd.DataFrame(rows); r = r[(r.tag == tag) & (r.sigma == sigma) & (r.latency == k)]
            print(f"  sigma {sigma:.2f} m, latency {k:2d}: NCC {r.ncc.median():.3f} peak {r.peak_ratio.median():.2f} lag {r.best_lag.median():.0f}", flush=True)
out = pd.DataFrame(rows); out.to_csv("results/trajectory_attribution.csv", index=False)
print(out.groupby(["tag", "case", "sigma", "latency"], dropna=False)[["ncc", "peak_ratio", "best_lag", "ncc_at_best_lag"]].median().round(3).to_string())
