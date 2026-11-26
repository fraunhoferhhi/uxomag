"""Survey model: trajectories, sensor pose, projection onto the sensor axis, gradiometer and multi-channel readings.

A survey is simulated in three steps:

1. `parallel_tracks` builds the nominal path: parallel lines joined by Bézier turns outside the region of interest
   (hand-held snake pattern), or bundles of parallel lines without turns (multi-sensor cart / UAV array).
2. `MovementModel` adds the operator's positional jitter, height variation and sensor tilt along the path, either
   from pseudo-periodic synthetic signals or by resynthesising recorded jitter profiles (see `uxomag.noise`).
3. `sample_survey` evaluates the source field *exactly* at every perturbed sensor position, projects it onto the
   sensor axis, and forms single-sensor or vertical-gradiometer readings. Per-channel offsets, slow drift and
   channel-dependent noise levels can be added for multi-sensor arrays.

Angle conventions follow the sampling code used for the paper: `rx`, `ry` are tilts about the two horizontal sensor
axes, `rz` is the heading about the vertical axis; the lateral sampling offset of a tilted probe of height z is
(z tan ry, z tan rx) in the sensor frame, rotated into the survey frame by rz.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
import torch

from .noise import resynthesize_psd


# ----------------------------------------------------------------------------------------------------------------- paths
def _bezier(p0, p1, p2, p3, n):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t**2 * p2 + t**3 * p3


def _resample(points, step):
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(2, int(s[-1] / step))
    si = np.linspace(0, s[-1], n)
    return np.stack([np.interp(si, s, points[:, k]) for k in range(points.shape[1])], axis=1)


def parallel_tracks(width, height, spacing, step=0.02, direction="v", turn_pad=0.5, handle_jitter_deg=5.0,
                    turn_jitter=0.15, snake=True, rng=None):
    """Nominal survey path over a width x height region.

    Returns (points (N, 2), track_id (N,)). With `snake=True` consecutive lines are joined by Bézier turns that reach
    `turn_pad` metres outside the region, with handle directions perturbed by N(0, handle_jitter_deg) and the turning
    point offset laterally by N(0, turn_jitter * spacing); with `snake=False` the lines are returned unjoined (cart or
    UAV arrays that do not walk the turns).
    """
    rng = np.random.default_rng() if rng is None else rng
    n_lines = int(math.floor(width / spacing)) + 1 if direction == "v" else int(math.floor(height / spacing)) + 1
    L = height if direction == "v" else width
    pts, ids = [], []
    for i in range(n_lines):
        u = i * spacing
        a, b = (np.array([u, 0.0]), np.array([u, L])) if direction == "v" else (np.array([0.0, u]), np.array([L, u]))
        if snake and i % 2 == 1:
            a, b = b, a
        line = _resample(np.stack([a, b]), step)
        pts.append(line); ids.append(np.full(len(line), i))
        if snake and i < n_lines - 1:
            nxt = i + 1
            u2 = nxt * spacing
            c = np.array([u2, L]) if direction == "v" else np.array([L, u2])
            if i % 2 == 1:
                c = np.array([u2, 0.0]) if direction == "v" else np.array([0.0, u2])
            outward = (b - a) / np.linalg.norm(b - a)
            pad = turn_pad * (1 + rng.normal(0, 0.15))
            ang = np.deg2rad(rng.normal(0, handle_jitter_deg))
            rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
            mid = (b + c) / 2 + outward * pad + np.array([-outward[1], outward[0]]) * rng.normal(0, turn_jitter * spacing)
            h1 = b + (rot @ outward) * pad
            h2 = c + (rot.T @ outward) * pad
            turn = _resample(_bezier(b, h1, mid, h2, 40), step)[1:-1]
            pts.append(turn); ids.append(np.full(len(turn), i))
    return np.concatenate(pts), np.concatenate(ids)


def channel_bundle(points, track_id, n_channels, channel_spacing):
    """Replicate a path laterally into `n_channels` parallel sensor tracks centred on it."""
    d = np.gradient(points, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    normal = np.stack([-d[:, 1], d[:, 0]], axis=1)
    offs = (np.arange(n_channels) - (n_channels - 1) / 2) * channel_spacing
    P = np.concatenate([points + o * normal for o in offs])
    return P, np.tile(track_id, n_channels), np.repeat(np.arange(1, n_channels + 1), len(points))


# ---------------------------------------------------------------------------------------------------------- movement
@dataclass
class MovementModel:
    """Positional jitter, height variation and tilt along the path.

    Either synthetic (`profiles=None`): pseudo-periodic signals with random frequency content plus white jitter, with
    RMS amplitudes `sigma_xy` (m), `sigma_z` (m), `sigma_tilt` (deg); or resynthesised from recorded profiles
    (`profiles` = dict with arrays 'dx', 'dy', 'dz', 'rx', 'ry', 'rz' in metres/degrees, sampled along the path),
    each resynthesised with matched power spectral density (`uxomag.noise.resynthesize_psd`).
    """
    sigma_xy: float = 0.02
    sigma_z: float = 0.03
    sigma_tilt: float = 5.0
    profiles: dict | None = None
    strength: float = 1.0

    def _synthetic(self, n, rng, sigma):
        x = np.arange(n)
        y = np.zeros(n)
        for _ in range(rng.integers(3, 8)):
            f = rng.uniform(0.002, 0.05); y += rng.uniform(0.5, 1.0) * np.sin(2 * np.pi * f * x + rng.uniform(0, 2 * np.pi))
        y += 0.3 * rng.normal(size=n)
        return sigma * y / (y.std() + 1e-12)

    def generate(self, n, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        out = {}
        for key, sigma in (("dx", self.sigma_xy), ("dy", self.sigma_xy), ("dz", self.sigma_z), ("rx", self.sigma_tilt), ("ry", self.sigma_tilt), ("rz", self.sigma_tilt)):
            if self.profiles is not None and key in self.profiles:
                out[key] = resynthesize_psd(np.asarray(self.profiles[key], float), n, rng=rng)
            else:
                out[key] = self._synthetic(n, rng, sigma)
            out[key] = out[key] * self.strength
        return out


# ---------------------------------------------------------------------------------------------------------- sampling
def sensor_direction(rx_deg, ry_deg, rz_deg):
    """Unit sensing axis of a probe tilted by rx, ry (deg) with heading rz (deg); upright -> (0, 0, 1)."""
    rx, ry, rz = (np.deg2rad(np.asarray(a, float)) for a in (rx_deg, ry_deg, rz_deg))
    # tilt from vertical along the two sensor axes, then heading about z
    d = np.stack([np.sin(ry), -np.sin(rx) * np.cos(ry), np.cos(rx) * np.cos(ry)], axis=-1)
    c, s = np.cos(rz), np.sin(rz)
    dx = c * d[..., 0] - s * d[..., 1]; dy = s * d[..., 0] + c * d[..., 1]
    return np.stack([dx, dy, d[..., 2]], axis=-1)


def tilt_offset(z, rx_deg, ry_deg, rz_deg):
    """Horizontal displacement (dx, dy) of the sensor head of a probe of height z tilted by rx, ry, heading rz."""
    rx, ry, rz = (np.deg2rad(np.asarray(a, float)) for a in (rx_deg, ry_deg, rz_deg))
    ox, oy = z * np.tan(ry), z * np.tan(rx)
    c, s = np.cos(rz), np.sin(rz)
    return c * ox - s * oy, s * ox + c * oy


def sample_survey(field_fn, points, track_id, sensor_height, channel_id=None, movement=None, gradiometer_offset=None,
                  noise_nT=None, channel_offset_nT=None, channel_drift_nT=None, channel_noise_scale=None, rng=None):
    """Simulate readings along a path.

    field_fn(points (N,3)) -> B (N,3) in tesla. Readings are the projection of B on the sensor axis at the perturbed
    position; with `gradiometer_offset` the reading is B(lower) - B(upper) with the upper sensor `offset` m higher.
    `noise_nT`: array (N,) of additive noise in nT already resynthesised (see `uxomag.noise`), or None.
    Returns a DataFrame with columns SensorID, Track, X, Y, Z (height), RotationX/Y/Z (deg), value (nT).
    """
    rng = np.random.default_rng() if rng is None else rng
    points = np.asarray(points, float); n = len(points)
    channel_id = np.ones(n, int) if channel_id is None else np.asarray(channel_id)
    mv = movement.generate(n, rng) if movement is not None else {k: np.zeros(n) for k in ("dx", "dy", "dz", "rx", "ry", "rz")}
    z = sensor_height + mv["dz"]
    ox, oy = tilt_offset(z, mv["rx"], mv["ry"], mv["rz"])
    x = points[:, 0] + mv["dx"] + ox; y = points[:, 1] + mv["dy"] + oy
    axis = sensor_direction(mv["rx"], mv["ry"], mv["rz"])
    P = torch.as_tensor(np.stack([x, y, z], axis=1))
    B = field_fn(P).detach().cpu().numpy()
    val = (B * axis).sum(-1)
    if gradiometer_offset is not None:
        B2 = field_fn(torch.as_tensor(np.stack([x, y, z + gradiometer_offset], axis=1))).detach().cpu().numpy()
        val = val - (B2 * axis).sum(-1)
    val = val * 1e9
    if noise_nT is not None:
        noise = np.asarray(noise_nT, float)[:n].copy()
        if channel_noise_scale is not None:
            lo, hi = (channel_noise_scale if isinstance(channel_noise_scale, (tuple, list)) else (1 / channel_noise_scale, channel_noise_scale))
            for c in np.unique(channel_id):
                noise[channel_id == c] *= np.exp(rng.uniform(np.log(lo), np.log(hi)))
        val = val + noise
    for c in np.unique(channel_id):
        idx = np.flatnonzero(channel_id == c)
        if channel_offset_nT:
            val[idx] += rng.normal(0, channel_offset_nT)
        if channel_drift_nT and len(idx) > 1:
            w = np.cumsum(rng.normal(size=len(idx))); k = min(2000, len(idx)); w = np.convolve(w, np.ones(k) / k, mode="same"); w -= w.mean()
            val[idx] += w / (w.std() + 1e-12) * channel_drift_nT
    return pd.DataFrame({"SensorID": channel_id, "Track": np.asarray(track_id), "X": x, "Y": y, "Z": z,
                         "RotationX": mv["rx"], "RotationY": mv["ry"], "RotationZ": mv["rz"], "value": val})
