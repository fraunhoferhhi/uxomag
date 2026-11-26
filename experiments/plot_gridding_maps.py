"""Maps of the gridding methods on one synthetic survey and on a block of a real survey.

usage: python plot_gridding_maps.py synthetic [--seed 5] [--spacing 0.5]
       python plot_gridding_maps.py real survey.asc [--x0 30 --y0 10 --size 20] [--level]
An external gridder (--external module:function) is shown alongside linear and cubic interpolation.
"""
import argparse, importlib
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from uxomag import sources as S, survey as V, noise as N, gridders as G, io

RES = 0.02


def load_external(spec):
    mod, fn = spec.split(":"); return getattr(importlib.import_module(mod), fn)


def show(ax, img, W, H, vmax, title):
    im = ax.imshow(img, origin="lower", extent=[0, W, 0, H], cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=9); ax.set_xlabel("x (m)", fontsize=8); ax.set_ylabel("y (m)", fontsize=8)
    ax.tick_params(labelsize=7)
    return im


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["synthetic", "real"]); ap.add_argument("asc", nargs="?")
    ap.add_argument("--seed", type=int, default=5); ap.add_argument("--spacing", type=float, default=0.5); ap.add_argument("--snr-db", type=float, default=35.0)
    ap.add_argument("--noise-dir", default=None, help="directory with SensorData_*.csv; without it the noise is white")
    ap.add_argument("--x0", type=float, default=30.0); ap.add_argument("--y0", type=float, default=10.0); ap.add_argument("--size", type=float, default=20.0)
    ap.add_argument("--level", action="store_true"); ap.add_argument("--cubic", action="store_true", help="add the bicubic panel"); ap.add_argument("--external", default="nn_gridder:grid"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ext = load_external(a.external)

    if a.mode == "synthetic":
        import gridding_eval as GE
        rng = np.random.default_rng(a.seed)
        W = H = 12.0
        field, _ = GE.random_field(rng, int(W), int(H), 5)
        truth = field(S.grid_points(W, H, RES, z=GE.SENSOR_H))[..., 2].numpy() * 1e9
        pts, ids = V.parallel_tracks(W, H, a.spacing, step=RES, rng=rng)
        df = V.sample_survey(field, pts, ids, GE.SENSOR_H, movement=V.MovementModel(), rng=rng)
        if a.noise_dir:
            import glob, os
            f = sorted(glob.glob(os.path.join(a.noise_dir, "*.csv")))[a.seed % 1]
            base = N.resynthesize_psd(N.extract_residual(io.read_hhi_sensordata(f).value.to_numpy()), len(df), rng=rng)
        else:
            base = rng.standard_normal(len(df))
        v = df.value.to_numpy()
        df = df.assign(value=v + N.scale_to_snr(v, base, a.snr_db))
        panels = [("ground truth", truth), ("samples, %.2g m lines, %.0f dB" % (a.spacing, a.snr_db), None),
                  ("network", ext(df, W, H, RES)), ("linear", G.linear(df, W, H, RES))]
        if a.cubic: panels.append(("cubic", G.cubic(df, W, H, RES)))
        vmax = float(np.nanpercentile(np.abs(truth), 99.5))
        fig, axes = plt.subplots(2, 3 if a.cubic else 2, figsize=(10.5, 6.4) if a.cubic else (6.6, 6.2))
        out = a.out or "results/gridding_maps_synthetic"
    else:
        df = io.read_sensys_asc(a.asc)
        if a.level: df = G.level_channels(df)
        W = H = a.size
        # --x0/--y0 are measured from the south-west corner of the survey
        ox, oy = float(df.X.min()) + a.x0, float(df.Y.min()) + a.y0
        sel = df[(df.X >= ox) & (df.X < ox + W) & (df.Y >= oy) & (df.Y < oy + H)].copy()
        sel["X"] -= ox; sel["Y"] -= oy
        panels = [("samples (5 channels, 0.25 m)", None),
                  ("network", ext(sel, W, H, RES)), ("linear", G.linear(sel, W, H, RES)), ("cubic", G.cubic(sel, W, H, RES))]
        vmax = float(np.nanpercentile(np.abs(sel.value.to_numpy()), 99)); df = sel
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.4))
        out = a.out or "results/gridding_maps_real"

    axf = axes.ravel()
    for ax, (t, img) in zip(axf, panels):
        if img is None:   # the samples themselves, too sparse to raster legibly
            im = ax.scatter(df.X, df.Y, c=df.value, s=0.6, cmap="RdBu_r", vmin=-vmax, vmax=vmax, linewidths=0, rasterized=True)
            ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal")
            ax.set_title(t, fontsize=9); ax.set_xlabel("x (m)", fontsize=8); ax.set_ylabel("y (m)", fontsize=8); ax.tick_params(labelsize=7)
        else:
            im = show(ax, img, W, H, vmax, t)
    for ax in axf[len(panels):]:
        ax.axis("off")
    fig.colorbar(im, ax=list(axf), shrink=0.6, pad=0.02, label="B$_z$ (nT)")
    fig.savefig(out + ".pdf", dpi=300, bbox_inches="tight"); fig.savefig(out + ".png", dpi=200, bbox_inches="tight")
    print("saved", out + ".pdf")


if __name__ == "__main__":
    main()
