"""Magnetic source models: point dipole, prolate spheroid (axial multipole series), and the segmented cylinder with axial taper.

All fields are sums of point-dipole fields evaluated with the closed-form expression

    B(r) = mu0 / (4 pi) * (3 (m . r_hat) r_hat - m) / |r|^3 .

Conventions
-----------
* Positions are (x, y, z) in metres, z up; the ground surface is z = 0, buried objects have negative z.
* Orientation of an axisymmetric object is given by its unit axis vector `axis`, or by (pitch, yaw) in degrees where
  pitch = 0 is vertical, pitch = 90 is horizontal, and yaw rotates about the vertical axis (yaw = 0: axis along +x).
* Magnetisation `M` is uniform and along the object axis (A/m); the moment of a segment is M times its shell volume.

The functions are written in torch so that positions, orientation and magnetisation can be fitted by gradient descent
(see `uxomag.fit`); they accept numpy input and return torch tensors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

MU0 = 4e-7 * math.pi


def _t(x, dtype=torch.float64):
    """Tensor of dtype from a tensor, a number, an array, or a sequence that may contain tensors (keeps gradients)."""
    if torch.is_tensor(x):
        return x.to(dtype)
    if isinstance(x, (list, tuple)) and any(torch.is_tensor(e) for e in x):
        return torch.stack([e.to(dtype) if torch.is_tensor(e) else torch.as_tensor(float(e), dtype=dtype) for e in x])
    return torch.as_tensor(np.asarray(x), dtype=dtype)


def axis_from_angles(pitch_deg, yaw_deg):
    """Unit axis vector from pitch (tilt from vertical) and yaw (about z, from +x)."""
    p = torch.deg2rad(_t(pitch_deg)); y = torch.deg2rad(_t(yaw_deg))
    return torch.stack([torch.sin(p) * torch.cos(y), torch.sin(p) * torch.sin(y), torch.cos(p)])


def dipole_field(points, moment, position):
    """Field (T) of a point dipole. points: (..., 3), moment: (3,) A m^2, position: (3,)."""
    r = _t(points) - _t(position)
    rn = torch.linalg.norm(r, dim=-1, keepdim=True)
    rh = r / rn
    m = _t(moment)
    mdr = (rh * m).sum(-1, keepdim=True)
    return MU0 / (4 * math.pi) * (3 * mdr * rh - m) / rn**3


def dipole_chain_field(points, positions, moments):
    """Sum of dipole fields. positions: (N, 3), moments: (N, 3)."""
    r = _t(points)[..., None, :] - _t(positions)
    rn = torch.linalg.norm(r, dim=-1, keepdim=True)
    rh = r / rn
    m = _t(moments)
    mdr = (rh * m).sum(-1, keepdim=True)
    return (MU0 / (4 * math.pi) * (3 * mdr * rh - m) / rn**3).sum(-2)


def shell_segment_volumes(length, diameter, thickness, n_segments):
    """Volumes of n equal-length hollow-cylinder segments whose outer diameter and wall thickness vary linearly
    from the base (first segment) to the tip (last segment)."""
    n = int(n_segments)
    d0, d1 = (diameter, diameter) if np.isscalar(diameter) else diameter
    t0, t1 = (thickness, thickness) if np.isscalar(thickness) else thickness
    s = (torch.arange(n, dtype=torch.float64) + 0.5) / n           # segment centres
    d = _t(d0) + (_t(d1) - _t(d0)) * s
    t = _t(t0) + (_t(t1) - _t(t0)) * s
    inner = torch.clamp(d - 2 * t, min=0.0)
    return math.pi / 4 * (d**2 - inner**2) * (_t(length) / n)


def shell_volume(length, diameter, thickness, n_segments=200):
    return float(shell_segment_volumes(length, diameter, thickness, n_segments).sum())


def segments_for_accuracy(length, closest_approach, rel_error=0.01):
    """Number of segments needed for a relative L2 field error below `rel_error` at a given closest approach.

    Empirical rule from the convergence study with segments placed at their centres (relative error
    ~ 0.16 (dl / CPA)^1.9, i.e. second order in the segment length): 1 % needs dl <= CPA / 4, 0.1 % needs
    dl <= CPA / 14. (Placing dipoles at the segment end points, as the previous implementation did, makes the error
    first order and requires dl <= CPA / 30 for 1 %.) Always at least two segments.
    """
    dl_over_cpa = (rel_error / 0.16) ** (1 / 1.93)
    return max(2, int(math.ceil(length / (closest_approach * dl_over_cpa))))


@dataclass
class Cylinder:
    """Hollow cylinder with linearly varying outer diameter and wall thickness (base -> tip)."""
    length: float
    diameter: tuple            # (base, tip) outer diameter in m
    thickness: tuple           # (base, tip) wall thickness in m
    magnetization: float       # A/m along the axis
    position: tuple            # centre (x, y, z)
    pitch: float = 90.0
    yaw: float = 0.0
    n_segments: int = 20

    def segments(self):
        n = self.n_segments
        axis = axis_from_angles(self.pitch, self.yaw)
        offsets = (torch.arange(n, dtype=torch.float64) + 0.5) / n * _t(self.length) - _t(self.length) / 2
        positions = _t(self.position) + offsets[:, None] * axis
        vols = shell_segment_volumes(self.length, self.diameter, self.thickness, n)
        moments = (_t(self.magnetization) * vols)[:, None] * axis
        return positions, moments

    @property
    def moment(self):
        return float(self.magnetization * shell_volume(self.length, self.diameter, self.thickness, self.n_segments))

    def field(self, points):
        p, m = self.segments()
        return dipole_chain_field(points, p, m)


@dataclass
class Dipole:
    moment_magnitude: float    # A m^2
    position: tuple
    pitch: float = 90.0
    yaw: float = 0.0

    def field(self, points):
        return dipole_field(points, _t(self.moment_magnitude) * axis_from_angles(self.pitch, self.yaw), self.position)


def legendre(l, c):
    """Legendre polynomials P_0..P_l and their derivatives at c (lists of tensors), by the three-term recurrences."""
    P = [torch.ones_like(c), c]; dP = [torch.zeros_like(c), torch.ones_like(c)]
    for k in range(1, l):
        P.append(((2 * k + 1) * c * P[k] - k * P[k - 1]) / (k + 1))
        dP.append(dP[k - 1] + (2 * k + 1) * P[k])
    return P, dP


def axial_multipole_field(points, position, axis, moment, e2, n_terms):
    """Field (T) outside a solid prolate spheroid magnetised uniformly along its axis, as the axial multipole series

        B = mu0 m / (4 pi) * sum_n 3 / (2n + 3) * e2^n / r^(2n+3) * [((2n+2) P_l + c P_l') r_hat - P_l' u],  l = 2n + 1,

    with m the moment magnitude, e2 = A^2 - B^2 the squared focal half-distance (semi-axes A along the axis, B across),
    u the unit axis and c = u . r_hat. It follows from Poisson's relation: the magnetic potential of a uniformly
    magnetised body is -M d/du of its Newtonian potential, whose multipole moments for a homogeneous spheroid are
    V e2^n * 3 / ((2n + 1)(2n + 3)). n = 0 is the dipole, n = 1 the octupole; even orders vanish by symmetry. The
    series converges for r > sqrt(e2), i.e. everywhere outside the spheroid.
    """
    r = _t(points) - _t(position)
    rn = torch.linalg.norm(r, dim=-1, keepdim=True); rh = r / rn
    u = _t(axis); c = (rh * u).sum(-1, keepdim=True)
    P, dP = legendre(2 * n_terms - 1, c)
    B = 0.0
    for n in range(n_terms):
        l = 2 * n + 1
        B = B + 3 / (2 * n + 3) * _t(e2) ** n / rn ** (l + 2) * (((l + 1) * P[l] + c * dP[l]) * rh - dP[l] * u)
    return MU0 / (4 * math.pi) * _t(moment) * B


def axial_spheroid_field(points, position, axis, moment, e2):
    """Exact field (T) outside a solid prolate spheroid magnetised uniformly along its axis.

    The exterior potential is phi = 3 m / (4 pi f^2) * eta * Q_1(xi) in prolate spheroidal coordinates with focal
    half-distance f = sqrt(e2); with r1, r2 the distances to the foci at -f u and +f u, S = r1 + r2 and z = u . r,

        phi = 3 m / (8 pi f^3) * [ z ln((S + 2f) / (S - 2f)) - (r1 - r2) ],   B = -mu0 grad phi.

    Far from the object (r > 3 f) the axial multipole series is used instead, which avoids the cancellation in the
    bracket and agrees with the closed form to rounding there.
    """
    r = _t(points) - _t(position)
    u = _t(axis)
    f = math.sqrt(float(e2))
    rn = torch.linalg.norm(r, dim=-1, keepdim=True)
    far = rn > 3 * f
    # closed form, evaluated at points pulled inside 3 f only where the series takes over (keeps gradients finite)
    rc = torch.where(far, r / rn * 2.5 * f, r)
    z = (rc * u).sum(-1, keepdim=True)
    d1, d2 = rc + f * u, rc - f * u
    r1 = torch.linalg.norm(d1, dim=-1, keepdim=True); r2 = torch.linalg.norm(d2, dim=-1, keepdim=True)
    g1, g2 = d1 / r1, d2 / r2
    S_ = r1 + r2
    lam = torch.log((S_ + 2 * f) / (S_ - 2 * f))
    grad = lam * u - 4 * f * z / (S_**2 - 4 * f * f) * (g1 + g2) - (g1 - g2)
    near_B = -MU0 * 3 * _t(moment) / (8 * math.pi * f**3) * grad
    rs = torch.where(far, r, r / rn * 3.5 * f)
    far_B = axial_multipole_field(rs, torch.zeros(3, dtype=torch.float64), u, moment, e2, 12)
    return torch.where(far, far_B, near_B)


@dataclass
class Spheroid:
    """Prolate spheroidal shell magnetised uniformly along its axis: the outer solid spheroid minus the inner one.

    By default the exact exterior field (`axial_spheroid_field`); with `n_terms` set, the axial multipole series
    truncated after that many terms (1 = dipole, 2 = dipole + octupole), which converges only outside the focal
    distance and is used to quantify the truncation error.

    `legacy=True` reproduces the reduced octupole correction with which the submitted and the first revised manuscript
    were computed, B_8 = mu0/(4 pi) m a^2 / r^5 [(35 c^3 - 15 c) r_hat + (3 - 10 c^2) u], a the minor semi-axis. It is
    not the octupole of the spheroid (its strength does not depend on the elongation and the field is not
    divergence-free) and is kept only to document the correction.
    """
    length: float              # major axis (full) in m
    diameter: float            # minor axis (full) in m
    thickness: float           # wall thickness in m (0 = solid)
    magnetization: float
    position: tuple
    pitch: float = 90.0
    yaw: float = 0.0
    n_terms: int | None = None
    legacy: bool = False

    @staticmethod
    def axes(length, diameter, thickness):
        """Semi-axes (along, across) of the outer and, for a shell, the inner spheroid."""
        A, B = length / 2, diameter / 2
        out = [(A, B, 1.0)]
        if thickness > 0 and A - thickness > 0 and B - thickness > 0:
            out.append((A - thickness, B - thickness, -1.0))
        return out

    @staticmethod
    def volume(length, diameter, thickness):
        return sum(s * 4 / 3 * math.pi * a * b * b for a, b, s in Spheroid.axes(length, diameter, thickness))

    @property
    def moment(self):
        return _t(self.magnetization) * self.volume(self.length, self.diameter, self.thickness)

    def field(self, points):
        u = axis_from_angles(self.pitch, self.yaw)
        if self.legacy:
            B = dipole_field(points, self.moment * u, self.position)
            r = _t(points) - _t(self.position)
            rn = torch.linalg.norm(r, dim=-1, keepdim=True); rh = r / rn
            c = (rh * u).sum(-1, keepdim=True)
            a = self.diameter / 2
            return B + MU0 / (4 * math.pi) * (self.moment * a * a) / rn**5 * ((35 * c**3 - 15 * c) * rh + (-10 * c**2 + 3) * u)
        M = _t(self.magnetization)
        def solid(a, b, sign):
            m, e2 = sign * M * 4 / 3 * math.pi * a * b * b, a * a - b * b
            if self.n_terms is not None or e2 < 1e-6 * a * a:      # (near-)sphere: the series is the dipole
                return axial_multipole_field(points, self.position, u, m, e2, self.n_terms or 1)
            return axial_spheroid_field(points, self.position, u, m, e2)
        return sum(solid(*ax) for ax in self.axes(self.length, self.diameter, self.thickness))


def grid_points(width, height, resolution, z=0.0, origin=(0.0, 0.0)):
    """Regular (ny, nx, 3) observation grid at height z; row 0 is y = origin_y (bottom), increasing upwards."""
    xs = origin[0] + (torch.arange(int(round(width / resolution)), dtype=torch.float64) + 0.5) * resolution
    ys = origin[1] + (torch.arange(int(round(height / resolution)), dtype=torch.float64) + 0.5) * resolution
    Y, X = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([X, Y, torch.full_like(X, float(z))], dim=-1)
