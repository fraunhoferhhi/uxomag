"""Metrics for comparing fields, traces and gridded maps.

Two families:
* Field-to-field (regular grids): relative L2 error, range-normalised RMSE, shape error after optimal scaling,
  Laplacian (curvature) error, anomaly-local errors, relative peak error, false-extrema count.
* Trace-to-trace (samples along a trajectory): relative L2, normalised MSE, range-normalised RMSE, normalised
  cross-correlation, peak-to-peak ratio, and the lag that maximises the cross-correlation.

Note that for zero-mean traces nMSE ~ 1 - NCC^2 after optimal scaling, so the three trace metrics are not
independent; report them together with the lag and the peak ratio.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, label, maximum_filter


def _np(a):
    return np.asarray(a.detach().cpu().numpy() if hasattr(a, "detach") else a, dtype=float)


def rel_l2(pred, ref):
    p, r = _np(pred), _np(ref)
    return float(np.linalg.norm(p - r) / np.linalg.norm(r))


def nrmse_range(pred, ref):
    p, r = _np(pred), _np(ref)
    return float(np.sqrt(np.mean((p - r) ** 2)) / np.ptp(r))


def shape_error(pred, ref):
    """Relative L2 error after the least-squares scale k = <pred, ref> / <ref, ref> is removed."""
    p, r = _np(pred), _np(ref)
    k = float(np.sum(p * r) / np.sum(r * r))
    return float(np.linalg.norm(p - k * r) / np.linalg.norm(r)), k


def laplacian(a):
    a = _np(a)
    return (np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1) - 4 * a)[2:-2, 2:-2]


def laplacian_error(pred, ref):
    return rel_l2(laplacian(pred), laplacian(ref))


def ncc(pred, ref):
    p, r = _np(pred).ravel(), _np(ref).ravel()
    return float(np.corrcoef(p, r)[0, 1])


def anomaly_mask(ref, fraction=0.1, dilate_px=10):
    r = _np(ref)
    return binary_dilation(np.abs(r) > fraction * np.abs(r).max(), iterations=dilate_px)


def anomaly_local(pred, ref, fraction=0.1, dilate_px=10):
    """Relative L2 and RMSE inside the anomaly mask, and RMSE outside (background)."""
    p, r = _np(pred), _np(ref); m = anomaly_mask(r, fraction, dilate_px); d = p - r
    return dict(rel_l2_anom=float(np.linalg.norm(d[m]) / np.linalg.norm(r[m])), rmse_anom=float(np.sqrt(np.mean(d[m] ** 2))),
                rmse_bg=float(np.sqrt(np.mean(d[~m] ** 2))), anom_fraction=float(m.mean()))


def peak_errors(pred, ref, centres_px, radius_px, min_ptp=0.0):
    """Relative peak-to-peak error per object window; returns the list and its median."""
    p, r = _np(pred), _np(ref); out = []
    for (iy, ix) in centres_px:
        y0, y1, x0, x1 = max(iy - radius_px, 0), iy + radius_px, max(ix - radius_px, 0), ix + radius_px
        g, q = r[y0:y1, x0:x1], p[y0:y1, x0:x1]
        if g.size and np.ptp(g) >= min_ptp and np.ptp(g) > 0:
            out.append(float((np.ptp(q) - np.ptp(g)) / np.ptp(g)))
    return out, (float(np.median(out)) if out else float("nan"))


def false_extrema(pred, ref, threshold_fraction=0.15, window_px=25, fraction=0.1, dilate_px=10):
    """Local maxima of |pred| above threshold_fraction * max|ref| that lie outside the anomaly mask of ref."""
    p, r = _np(pred), _np(ref); m = anomaly_mask(r, fraction, dilate_px)
    ext = (np.abs(p) == maximum_filter(np.abs(p), size=window_px)) & (np.abs(p) > threshold_fraction * np.abs(r).max()) & (~m)
    return int(label(ext)[1])


def trace_metrics(measured, simulated):
    s, sh = _np(measured).ravel(), _np(simulated).ravel(); d = s - sh
    # best_lag > 0: the simulated trace lags the measurement (its features occur later along the track)
    xc = np.correlate(sh - sh.mean(), s - s.mean(), mode="full"); lag = int(np.argmax(xc) - (len(s) - 1))
    return dict(rel_l2=float(np.linalg.norm(d) / np.linalg.norm(s)), nmse=float(np.sum(d ** 2) / np.sum(s ** 2)),
                nrmse_range=float(np.sqrt(np.mean(d ** 2)) / np.ptp(s)), ncc=float(np.corrcoef(s, sh)[0, 1]),
                peak_ratio=float(np.ptp(sh) / np.ptp(s)), best_lag=lag,
                ncc_at_best_lag=float(xc.max() / (np.linalg.norm(s - s.mean()) * np.linalg.norm(sh - sh.mean()) + 1e-30)))
