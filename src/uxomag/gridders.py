"""Gridding baselines and the interface for external gridders.

A gridder is a callable `grid(df, width, height, resolution) -> ndarray (ny, nx)` taking a DataFrame with columns
X, Y (m) and value (nT) and returning the field on the regular grid of `uxomag.sources.grid_points` (row 0 at the
bottom). `linear` and `cubic` use scipy's Delaunay interpolation; `kriging` is ordinary kriging on a subsample
(pykrige, optional). A neural-network gridder can be wrapped with the same signature and passed to the
experiments.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import zoom


def _targets(width, height, resolution):
    xs = (np.arange(int(round(width / resolution))) + 0.5) * resolution
    ys = (np.arange(int(round(height / resolution))) + 0.5) * resolution
    return np.meshgrid(xs, ys)


def _scipy(method):
    def grid(df, width, height, resolution):
        X, Y = _targets(width, height, resolution)
        z = griddata(np.stack([df.X.to_numpy(), df.Y.to_numpy()], 1), df.value.to_numpy(), (X, Y), method=method)
        return np.nan_to_num(z, nan=0.0)
    grid.__name__ = method
    return grid


linear = _scipy("linear")
cubic = _scipy("cubic")


def kriging(df, width, height, resolution, max_points=1500, coarse=0.2, variogram="spherical", seed=0):
    """Ordinary kriging on at most `max_points` samples, solved on a `coarse` grid and upsampled."""
    from pykrige.ok import OrdinaryKriging
    d = df.sample(n=min(max_points, len(df)), random_state=seed) if len(df) > max_points else df
    ok = OrdinaryKriging(d.X.to_numpy(float), d.Y.to_numpy(float), d.value.to_numpy(float), variogram_model=variogram, nlags=12, verbose=False, enable_plotting=False)
    gx = np.arange(0, width, coarse) + coarse / 2; gy = np.arange(0, height, coarse) + coarse / 2
    z, _ = ok.execute("grid", gx, gy, backend="C")
    z = zoom(np.asarray(z), coarse / resolution, order=1)
    X, _ = _targets(width, height, resolution)
    return z[: X.shape[0], : X.shape[1]]


def rasterize(df, width, height, resolution, reduce="mean"):
    """Sparse raster of the samples (NaN where empty), the input form used by image-based gridders."""
    X, _ = _targets(width, height, resolution); img = np.full(X.shape, np.nan); cnt = np.zeros(X.shape)
    ix = np.clip((df.X.to_numpy() / resolution).astype(int), 0, X.shape[1] - 1); iy = np.clip((df.Y.to_numpy() / resolution).astype(int), 0, X.shape[0] - 1)
    acc = np.zeros(X.shape); np.add.at(acc, (iy, ix), df.value.to_numpy()); np.add.at(cnt, (iy, ix), 1)
    m = cnt > 0; img[m] = acc[m] / cnt[m]
    return img


def level_channels(df, by=("Track", "Channel"), window=None):
    """Remove per-track, per-channel offsets: the median of each (track, channel) group, or, with `window` (samples),
    a running median along each group. Multi-sensor arrays commonly show offsets of tens of nT between channels that
    vary along the survey; gridders that were never trained on such offsets turn them into stripes."""
    out = df.copy()
    if window is None:
        out["value"] = out.value - out.groupby(list(by)).value.transform("median")
    else:
        out["value"] = out.value - out.groupby(list(by)).value.transform(lambda v: v.rolling(window, center=True, min_periods=1).median())
    return out
