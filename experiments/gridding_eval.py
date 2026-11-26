"""Evaluation of gridding methods on synthetic surveys with anomaly-local metrics.

usage: python gridding_eval.py [--n 40] [--spacings 0.25 0.5 1.0 2.0] [--kriging] [--noise-dir DIR] [--external module:function]
An external gridder (--external) must have the signature grid(df, width, height, resolution) -> (ny, nx) array (see uxomag.gridders).
"""
import argparse, glob, importlib, os, random
import numpy as np, pandas as pd
from uxomag import sources as S, survey as V, noise as N, metrics as M, gridders as G, io

RES = 0.02; SENSOR_H = 0.2
GRIDDERS = {"linear": G.linear, "cubic": G.cubic}
MATERIAL_M = {"steel": 8000.0, "cast_steel": 5500.0, "grey_cast_iron": 19500.0, "sheet_steel": 66500.0}



def load_external(spec):
    """Import a gridder given as "module:function" (signature grid(df, width, height, resolution))."""
    mod, fn = spec.split(":"); return getattr(importlib.import_module(mod), fn)

def random_field(rng, W, H, n_obj):
    objs, centres = [], []
    for _ in range(n_obj):
        L = rng.uniform(0.15, 0.6); D = L * rng.uniform(0.15, 0.35); t = rng.uniform(0.05, 0.3) * D / 2
        pos = (rng.uniform(1, W - 1), rng.uniform(1, H - 1), -rng.uniform(0.3, 1.5))
        objs.append(S.Cylinder(L, (D, D * rng.uniform(0.7, 1.0)), (t, 0.8 * t), random.choice(list(MATERIAL_M.values())), pos, rng.uniform(0, 90), rng.uniform(0, 180),
                               n_segments=S.segments_for_accuracy(L, -pos[2] + SENSOR_H)))
        centres.append(pos[:2])
    def field(P):
        return sum(o.field(P) for o in objs)
    return field, centres


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=40); ap.add_argument("--spacings", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
    ap.add_argument("--external", default=None); ap.add_argument("--kriging", action="store_true"); ap.add_argument("--noise-dir", default=None); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tag", default="")
    a = ap.parse_args(); rng = np.random.default_rng(a.seed); random.seed(a.seed)
    if a.kriging: GRIDDERS["kriging"] = G.kriging
    if a.external: GRIDDERS["external"] = load_external(a.external)
    pool = None
    if a.noise_dir:
        pool = N.NoisePool([N.extract_residual(io.read_hhi_sensordata(f).value.to_numpy()) for f in sorted(glob.glob(os.path.join(a.noise_dir, "*.csv")))])
    os.makedirs("results", exist_ok=True); rows = []
    for i in range(a.n):
        W, H = int(rng.integers(10, 21)), int(rng.integers(10, 21)); n_obj = int(rng.integers(1, max(W, H) + 1))
        field, centres = random_field(rng, W, H, n_obj)
        gt = field(S.grid_points(W, H, RES, z=SENSOR_H))[..., 2].numpy() * 1e9
        centres_px = [(int(y / RES), int(x / RES)) for x, y in centres]
        for s in a.spacings:
            pts, ids = V.parallel_tracks(W, H, s, step=RES, rng=rng)
            noise = None
            if pool is not None:
                clean = V.sample_survey(field, pts, ids, SENSOR_H).value.to_numpy()
                noise = N.scale_to_snr(clean, pool.draw(len(pts), rng=rng), float(rng.uniform(25, 50)))
            df = V.sample_survey(field, pts, ids, SENSOR_H, movement=V.MovementModel(), noise_nT=noise, rng=rng)
            for name, g in GRIDDERS.items():
                pr = g(df, W, H, RES)
                m = dict(field=i, W=W, H=H, n_obj=n_obj, spacing=s, method=name, rel_l2=M.rel_l2(pr, gt), nrmse_range=M.nrmse_range(pr, gt), ncc=M.ncc(pr, gt),
                         false_extrema=M.false_extrema(pr, gt), peak_rel_err_median=M.peak_errors(pr, gt, centres_px, int(0.5 / RES), min_ptp=20.0)[1], **M.anomaly_local(pr, gt))
                rows.append(m)
        print(f"field {i+1}/{a.n} done", flush=True)
        pd.DataFrame(rows).to_csv(f"results/gridding_eval{('_' + a.tag) if a.tag else ''}.csv", index=False)
    df = pd.DataFrame(rows); pd.set_option("display.width", 220)
    print(df.groupby(["spacing", "method"])[["rel_l2", "rel_l2_anom", "rmse_bg", "peak_rel_err_median", "false_extrema"]].median().round(3).to_string())


if __name__ == "__main__":
    main()
