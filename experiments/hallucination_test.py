"""Gridders applied to surveys without any source, carrying the residual noise and jitter of real recordings.

usage: python hallucination_test.py <directory with SensorData_*.csv> [--levels 1 3] [--external module:function]
An external gridder (--external) must have the signature grid(df, width, height, resolution) -> (ny, nx) array.
"""
import argparse, glob, importlib, os
import numpy as np, pandas as pd
from scipy.ndimage import maximum_filter, label
from uxomag import survey as V, noise as N, gridders as G, io

W = H = 10.0; RES = 0.02; GRIDDERS = {"linear": G.linear, "cubic": G.cubic}



def load_external(spec):
    """Import a gridder given as "module:function" (signature grid(df, width, height, resolution))."""
    mod, fn = spec.split(":"); return getattr(importlib.import_module(mod), fn)

def count_extrema(a, thr, size=25):
    e = (np.abs(a) == maximum_filter(np.abs(a), size=size)) & (np.abs(a) > thr)
    return int(label(e)[1])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("noise_dir"); ap.add_argument("--levels", type=float, nargs="+", default=[1.0, 3.0]); ap.add_argument("--external", default=None); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); rng = np.random.default_rng(a.seed); rows = []
    if a.external: GRIDDERS["external"] = load_external(a.external)
    zero = lambda P: P * 0.0
    for f in sorted(glob.glob(os.path.join(a.noise_dir, "*.csv"))):
        res = N.extract_residual(io.read_hhi_sensordata(f).value.to_numpy())
        if len(res) < 4096: continue
        for level in a.levels:
            pts, ids = V.parallel_tracks(W, H, 0.5, step=RES, rng=rng)
            noise = N.resynthesize_psd(res, len(pts), rng=rng) * level
            df = V.sample_survey(zero, pts, ids, 0.2, movement=V.MovementModel(), noise_nT=noise, rng=rng)
            rms = float(df.value.std())
            for name, g in GRIDDERS.items():
                pr = g(df, W, H, RES)
                rows.append(dict(file=os.path.basename(f), level=level, input_rms=rms, method=name, out_rms=float(pr.std()), out_absmax=float(np.abs(pr).max()),
                                 extrema_gt_3rms=count_extrema(pr, 3 * rms), extrema_gt_5rms=count_extrema(pr, 5 * rms)))
        print(os.path.basename(f), "done", flush=True)
    os.makedirs("results", exist_ok=True); df = pd.DataFrame(rows); df.to_csv("results/hallucination_test.csv", index=False)
    print(df.groupby(["level", "method"])[["input_rms", "out_rms", "out_absmax", "extrema_gt_3rms", "extrema_gt_5rms"]].agg(["median", "max"]).round(2).to_string())


if __name__ == "__main__":
    main()
