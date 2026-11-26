"""Differentiable fit of a source model to a measured trajectory.

Free parameters (documented, identical for all models): horizontal position, depth, pitch, yaw and one amplitude
(dipole moment magnitude, or the uniform magnetisation for shells). Geometry is fixed. The fit minimises a
normalised MSE plus a correlation term, from the best of a set of orientation starts, with Adam and a cosine
schedule. A block-wise held-out split along the tracks is provided for out-of-sample evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
import torch

from . import sources as S
from .metrics import trace_metrics
from .survey import sensor_direction, tilt_offset


@dataclass
class FitSpec:
    kind: str                       # "dipole" | "spheroid" | "cylinder"
    length: float
    diameter: tuple                 # (base, tip) for the cylinder; mean used for spheroid
    thickness: tuple
    magnetization: float            # initial value, A/m
    n_segments: int = 20
    gradiometer_offset: float | None = 0.5
    free_segments: bool = False        # cylinder only: fit one amplitude multiplier per segment (multi-dipole inversion)
    rotation_columns: tuple = ("RotationX", "RotationY", "RotationZ")   # (tilt about x, tilt about y, heading about z)


def _build(spec, x, y, z, pitch, yaw, amp, seg_scale=None):
    if spec.kind == "cylinder" and seg_scale is not None:
        c = S.Cylinder(spec.length, tuple(spec.diameter), tuple(spec.thickness), amp, (x, y, z), pitch, yaw, spec.n_segments)
        p, m = c.segments()
        return _ChainField(p, m * seg_scale[:, None])
    if spec.kind == "dipole":
        return S.Dipole(amp, (x, y, z), pitch, yaw)
    if spec.kind == "spheroid":
        return S.Spheroid(spec.length, float(np.mean(spec.diameter)), float(np.mean(spec.thickness)), amp, (x, y, z), pitch, yaw)
    return S.Cylinder(spec.length, tuple(spec.diameter), tuple(spec.thickness), amp, (x, y, z), pitch, yaw, spec.n_segments)


class _ChainField:
    def __init__(self, positions, moments):
        self.positions, self.moments = positions, moments

    def field(self, points):
        return S.dipole_chain_field(points, self.positions, self.moments)


def predict(spec, params, df, sensor_height):
    """Readings (nT) of the model with `params` along the measured trajectory in `df` (X, Y, H, Rotation*).
    params = (x, y, z, pitch, yaw, log_amp[, log_segment_scales])."""
    x, y, z, pitch, yaw, log_amp = params[:6]
    seg = torch.exp(params[6]) if len(params) > 6 else None
    obj = _build(spec, x, y, z, pitch, yaw, torch.exp(log_amp), seg)
    cx, cy, cz = spec.rotation_columns
    rx, ry, rz = df[cx].to_numpy(float), df[cy].to_numpy(float), df[cz].to_numpy(float)
    ox, oy = tilt_offset(df.H.to_numpy(float), rx, ry, rz)
    axis = torch.as_tensor(sensor_direction(rx, ry, rz))
    P = torch.as_tensor(np.stack([df.X.to_numpy(float) + ox, df.Y.to_numpy(float) + oy, df.H.to_numpy(float)], axis=1))
    val = (obj.field(P) * axis).sum(-1)
    if spec.gradiometer_offset:
        P2 = P + torch.tensor([0.0, 0.0, spec.gradiometer_offset], dtype=P.dtype)
        val = val - (obj.field(P2) * axis).sum(-1)
    return val * 1e9


def _initial_amplitude(spec):
    if spec.kind == "dipole":
        return spec.magnetization * S.shell_volume(spec.length, spec.diameter, spec.thickness)
    return spec.magnetization


def fit_object(spec, df, iters=600, starts=None, screen_iters=40, sensor_height=None, verbose=False, seed=0):
    """Fit `spec` to the measured trace df.value along the trajectory in df. Returns (params dict, metrics dict)."""
    torch.manual_seed(seed)
    target = torch.as_tensor(df.value.to_numpy(float)); tv = target.var()
    # start positions: the |value|-weighted centroid of the strongest one per cent of samples, plus the strongest
    # samples that lie more than 1 m apart (surveys can contain a secondary source)
    v = np.abs(df.value.to_numpy()); X, Y = df.X.to_numpy(), df.Y.to_numpy(); top = v >= np.percentile(v, 99)
    positions = [(float(np.average(X[top], weights=v[top])), float(np.average(Y[top], weights=v[top])))]
    for i in np.argsort(-v):
        if all(np.hypot(X[i] - px, Y[i] - py) > 1.0 for px, py in positions): positions.append((float(X[i]), float(Y[i])))
        if len(positions) >= 3: break
    starts = starts or [(p, w) for p in (45.0, 90.0, 135.0) for w in (0.0, 45.0, 90.0, 135.0)]
    starts = [(p, w, xy) for (p, w) in starts for xy in positions]

    def run(pitch0, yaw0, n_it, xy=None):
        x0, y0 = xy if xy is not None else positions[0]
        # amplitude start from the data: scale the nominal amplitude so the predicted peak-to-peak matches the measured one
        a0 = _initial_amplitude(spec)
        with torch.no_grad():
            p0 = predict(spec, [torch.tensor(v, dtype=torch.float64) for v in (x0, y0, 0.0, pitch0, yaw0, math.log(a0))], df, sensor_height)
            a0 = a0 * float((target.max() - target.min()) / (p0.max() - p0.min() + 1e-12))
        params = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (x0, y0, 0.0, pitch0, yaw0, math.log(a0))]
        groups = [{"params": params[:3], "lr": 3e-3}, {"params": params[3:5], "lr": 1.0}, {"params": params[5:6], "lr": 0.02}]
        if spec.kind == "cylinder" and spec.free_segments:
            params.append(torch.zeros(spec.n_segments, dtype=torch.float64, requires_grad=True)); groups.append({"params": params[6:], "lr": 0.02})
        opt = torch.optim.Adam(groups)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_it, eta_min=0.02); best = (float("inf"), None)
        for it in range(n_it):
            opt.zero_grad(set_to_none=True)
            pred = predict(spec, params, df, sensor_height)
            mse = torch.mean((pred - target) ** 2) / tv
            pc = 1 - torch.sum((pred - pred.mean()) * (target - target.mean())) / (torch.norm(pred - pred.mean()) * torch.norm(target - target.mean()) + 1e-12)
            loss = mse + 0.5 * pc
            loss.backward(); opt.step(); sched.step()
            with torch.no_grad(): params[2].clamp_(-0.6, 0.3)
            if loss.item() < best[0]: best = (loss.item(), [p.detach().clone() for p in params])
            if verbose and it % 200 == 0: print(f"  it {it}: loss {loss.item():.4f} (mse {mse.item():.4f}, 1-pcc {pc.item():.4f})", flush=True)
        return best

    screen = sorted(((run(p0, w0, screen_iters, xy)[0], p0, w0, xy) for p0, w0, xy in starts), key=lambda t: t[0])
    loss, params = run(screen[0][1], screen[0][2], iters, screen[0][3])
    with torch.no_grad(): pred = predict(spec, params, df, sensor_height).numpy()
    m = trace_metrics(df.value.to_numpy(), pred)
    out = dict(x=float(params[0]), y=float(params[1]), depth=float(params[2]), pitch=float(params[3]) % 360, yaw=float(params[4]) % 360,
               amplitude=float(torch.exp(params[5])), loss=loss, start=(screen[0][1], screen[0][2], screen[0][3]))
    if len(params) > 6: out["segment_scales"] = torch.exp(params[6]).tolist()
    return out, m, pred


def block_split(df, block_length=0.5):
    """Alternate blocks of `block_length` metres along each track: returns (fit_df, eval_df)."""
    step = np.hypot(df.X.diff().fillna(0), df.Y.diff().fillna(0)); dist = step.groupby(df.Track).cumsum()
    block = (dist // block_length).astype(int) + 100000 * df.Track
    odd = (block % 2 == 1)
    return df[odd].reset_index(drop=True), df[~odd].reset_index(drop=True)
