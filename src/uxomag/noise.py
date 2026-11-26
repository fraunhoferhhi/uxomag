"""Background-noise model: residual extraction from recordings and resynthesis with matched power spectral density.

The resynthesis keeps the periodogram of a reference residual and replaces the phases by independent uniform random
values, so the output is coloured Gaussian noise with the second-order statistics of the reference. It does not
reproduce heavy tails, spikes, non-stationarity or cross-channel coherence of real recordings; see the paper's
Limitations section.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import medfilt, welch


def _drop_long_zero_runs(chunk, min_fraction):
    """Remove runs of exact zeros longer than min_fraction of the chunk (data gaps in the recording)."""
    z = chunk == 0
    if not z.any():
        return chunk
    min_len = int(len(chunk) * min_fraction)
    d = np.diff(np.concatenate([[0], z.astype(int), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    keep = np.ones(len(chunk), bool)
    for s0, e0 in zip(starts, ends):
        if e0 - s0 >= min_len:
            keep[s0:e0] = False
    return chunk[keep]


def extract_residual(values, median_window=51, clip_percentile=99.0, peak_sigma=15, min_chunk=200, edge_fraction=0.05, spike_z=5.0):
    """Residual noise of a measured trace, extracted as for the paper's noise pool:

    1. subtract a running median (window `median_window`) and clip at the `clip_percentile` of |residual|;
    2. find the local maxima of the Gaussian-smoothed |residual| (sigma `peak_sigma`); keep those whose unsmoothed
       amplitude exceeds half the mean amplitude of all maxima (remaining anomaly peaks);
    3. keep the stretches between consecutive peaks, dropping runs of exact zeros longer than 5 % of the stretch,
       chunks shorter than `min_chunk`, and `edge_fraction` of each chunk at both ends;
    4. remove isolated samples more than `spike_z` standard deviations from the median.

    Recordings that contain strong anomalies keep a large residual even after this; the pool statistics should be
    used to exclude them (see experiments/noise_diversity.py).
    """
    v = np.asarray(values, float)
    res = v - medfilt(v, kernel_size=median_window)          # zero-padded at the ends, as in the original extraction
    nz = np.abs(res[res != 0])
    if len(nz):
        p = np.percentile(nz, clip_percentile); res = np.clip(res, -p, p)
    x = np.abs(res)
    xg = gaussian_filter1d(x, peak_sigma) if peak_sigma else x
    prev = np.concatenate([[0.0], xg[:-1]]); nxt = np.concatenate([xg[1:], [0.0]])
    is_peak = (xg >= prev) & (xg >= nxt)
    peak_val = np.where(is_peak, x, 0.0)
    nonzero = peak_val[peak_val > 0]
    thr = 0.5 * nonzero.mean() if len(nonzero) else 0.0
    peak_val[peak_val < thr] = 0.0
    cuts = [0] + np.flatnonzero(peak_val).tolist()
    chunks = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        c = _drop_long_zero_runs(res[a:b], 0.05)
        if len(c) < min_chunk:
            continue
        k = int(len(c) * edge_fraction)
        chunks.append(c[k:len(c) - k])
    out = np.concatenate(chunks) if chunks else np.array([], float)
    if len(out) == 0:
        return out
    z = (out - np.median(out)) / (out.std() + 1e-12)
    return out[np.abs(z) <= spike_z]


def resynthesize_psd(reference, n, nperseg=1024, rng=None, match_std=True):
    """Coloured Gaussian noise of length n with the Welch power spectral density of `reference`."""
    rng = np.random.default_rng() if rng is None else rng
    ref = np.asarray(reference, float)
    if len(ref) < 64:
        return rng.normal(0, ref.std() if len(ref) else 1.0, n)
    f, p = welch(ref - ref.mean(), fs=1.0, nperseg=min(nperseg, len(ref)))
    fn = np.fft.rfftfreq(n, d=1.0)
    pn = np.interp(fn, f, p)
    amp = np.sqrt(pn * n / 2)
    spec = amp * np.exp(1j * rng.uniform(0, 2 * np.pi, len(fn)))
    y = np.fft.irfft(spec, n=n)
    if match_std:
        y *= ref.std() / (y.std() + 1e-12)
    return y


def scale_to_snr(signal, noise, snr_db):
    """Scale `noise` so that 10 log10(P_signal / P_noise) = snr_db."""
    ps = np.mean(np.asarray(signal, float) ** 2); pn = np.mean(np.asarray(noise, float) ** 2)
    return np.asarray(noise, float) * np.sqrt(ps / (pn * 10 ** (snr_db / 10) + 1e-30))


class NoisePool:
    """A pool of residual traces (one per recording) from which a survey's noise is drawn."""

    def __init__(self, residuals):
        self.residuals = [np.asarray(r, float) for r in residuals if len(r) >= 64]

    def draw(self, n, rng=None, index=None):
        rng = np.random.default_rng() if rng is None else rng
        r = self.residuals[rng.integers(len(self.residuals)) if index is None else index]
        return resynthesize_psd(r, n, rng=rng)

    def stats(self):
        from scipy.stats import kurtosis
        return [{"n": len(r), "rms": float(r.std()), "excess_kurtosis": float(kurtosis(r))} for r in self.residuals]
