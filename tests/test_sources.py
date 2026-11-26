import math
import numpy as np
import pytest
import torch

from uxomag import sources as S

MU0 = 4e-7 * math.pi


def test_dipole_matches_closed_form_on_axis():
    m, d = 0.3, 0.5
    B = S.dipole_field([[0.0, 0.0, 0.0]], [0.0, 0.0, m], [0.0, 0.0, -d])   # plain lists -> float64
    assert abs(float(B[0, 2]) - MU0 / (4 * math.pi) * 2 * m / d**3) < 1e-18
    assert abs(float(B[0, 0])) < 1e-18 and abs(float(B[0, 1])) < 1e-18


def test_dipole_chain_reduces_to_single_dipole():
    pts = S.grid_points(4, 4, 0.1)
    B1 = S.dipole_field(pts, [0.1, 0.2, 0.3], [2.0, 2.0, -0.5])
    B2 = S.dipole_chain_field(pts, [[2.0, 2.0, -0.5]], [[0.1, 0.2, 0.3]])
    assert torch.allclose(B1, B2)


def test_cylinder_total_moment_equals_M_times_volume():
    c = S.Cylinder(0.24, (0.075, 0.055), (0.005, 0.004), 19500.0, (0, 0, -0.5), n_segments=50)
    _, moments = c.segments()
    assert abs(float(torch.linalg.norm(moments.sum(0))) - c.moment) < 1e-9


def test_cylinder_far_field_is_dipolar():
    c = S.Cylinder(0.24, (0.075, 0.055), (0.005, 0.004), 19500.0, (5, 5, -2.5), n_segments=50)
    pts = S.grid_points(10, 10, 0.05)
    Bc = c.field(pts)[..., 2]
    Bd = S.Dipole(c.moment, (5, 5, -2.5)).field(pts)[..., 2]
    assert float(torch.linalg.norm(Bc - Bd) / torch.linalg.norm(Bd)) < 0.015   # CPA/L ~ 10: dipole adequate to ~1 %


def test_segment_rule_monotone():
    assert S.segments_for_accuracy(0.25, 0.3) > S.segments_for_accuracy(0.25, 2.0)
    assert S.segments_for_accuracy(0.25, 0.3, rel_error=0.001) > S.segments_for_accuracy(0.25, 0.3, rel_error=0.01)


def test_spheroid_volume_hollow_less_than_solid():
    assert S.Spheroid.volume(0.24, 0.075, 0.005) < S.Spheroid.volume(0.24, 0.075, 0.0)


def test_spheroid_octupole_vanishes_in_far_field():
    pts = S.grid_points(10, 10, 0.1)
    s1 = S.Spheroid(0.24, 0.075, 0.005, 19500.0, (5, 5, -3.0), n_terms=2).field(pts)[..., 2]
    s0 = S.Spheroid(0.24, 0.075, 0.005, 19500.0, (5, 5, -3.0), n_terms=1).field(pts)[..., 2]
    assert float(torch.linalg.norm(s1 - s0) / torch.linalg.norm(s0)) < 1e-3


def _voxel_spheroid(A, B, M, axis, h=0.002):
    """Uniformly magnetised solid spheroid (centre at the origin) as a fine grid of point dipoles."""
    g = np.arange(-A, A + h / 2, h); t = np.arange(-B, B + h / 2, h)
    X, Y, Z = np.meshgrid(t, t, g, indexing="ij")
    inside = (X**2 + Y**2) / B**2 + Z**2 / A**2 <= 1
    pos = np.stack([X[inside], Y[inside], Z[inside]], 1)
    vol = 4 / 3 * np.pi * A * B * B
    return pos, np.tile(M * vol / len(pos) * np.asarray(axis), (len(pos), 1))


def test_spheroid_series_matches_dipole_filled_spheroid():
    """Dipole + exact octupole is within 1 % of the voxel reference at 1.5 lengths; the series converges below that."""
    A, B = 0.12, 0.0375
    pos, mom = _voxel_spheroid(A, B, 1000.0, (0, 0, 1))
    th = np.linspace(0, np.pi, 13)
    for r, tol2, tol8 in ((1.5 * 2 * A, 0.01, 1e-3), (0.8 * 2 * A, 0.13, 0.01)):
        pts = torch.as_tensor(np.stack([np.zeros(13), r * np.sin(th) + 1e-9, r * np.cos(th)], 1))
        ref = S.dipole_chain_field(pts, pos, mom)
        sph = lambda n: S.Spheroid(2 * A, 2 * B, 0.0, 1000.0, (0, 0, 0), pitch=0.0, n_terms=n).field(pts)
        err = lambda b: float(torch.linalg.norm(b - ref) / torch.linalg.norm(ref))
        assert err(sph(2)) < tol2
        assert err(sph(8)) < tol8
        assert err(sph(2)) < 0.5 * err(sph(1))


def test_spheroid_magnetisation_carries_gradient():
    M = torch.tensor(500.0, dtype=torch.float64, requires_grad=True)
    S.Spheroid(0.24, 0.065, 0.0045, M, (0, 0, -0.3), 60.0, 10.0).field(S.grid_points(1, 1, 0.1))[..., 2].sum().backward()
    assert M.grad is not None and float(M.grad) != 0.0


def test_spheroid_legacy_differs_from_series():
    pts = S.grid_points(1, 1, 0.05, z=0.0)
    kw = dict(length=0.24, diameter=0.075, thickness=0.005, magnetization=1000.0, position=(0.5, 0.5, -0.25))
    new, old = S.Spheroid(**kw).field(pts), S.Spheroid(**kw, legacy=True).field(pts)
    assert float(torch.linalg.norm(new - old) / torch.linalg.norm(new)) > 0.01


@pytest.mark.skipif(pytest.importorskip("magpylib", reason="magpylib not installed") is None, reason="")
def test_cylinder_matches_closed_form_hollow_cylinder():
    """Dipole chain vs Magpylib's closed-form uniformly magnetised hollow cylinder (stacked to represent the taper)."""
    import magpylib as magpy
    L, D, T, M = 0.24, (0.075, 0.055), (0.005, 0.004), 19500.0
    depth = -1.0
    pts = S.grid_points(6, 6, 0.05)
    chain = S.Cylinder(L, D, T, M, (3, 3, depth), pitch=0.0, yaw=0.0, n_segments=200).field(pts)[..., 2]
    n = 48; zs = np.linspace(-L / 2, L / 2, n + 1); zc = 0.5 * (zs[1:] + zs[:-1]); h = zs[1] - zs[0]
    d = np.linspace(D[0], D[1], n); t = np.linspace(T[0], T[1], n)
    col = magpy.Collection(*[magpy.magnet.CylinderSegment(dimension=(di / 2 - ti, di / 2, h, 0, 360), polarization=(0, 0, MU0 * M), position=(3, 3, depth + z)) for z, di, ti in zip(zc, d, t)])
    ref = torch.as_tensor(col.getB(pts.reshape(-1, 3).numpy())[:, 2]).reshape(chain.shape)
    assert float(torch.linalg.norm(chain - ref) / torch.linalg.norm(ref)) < 0.02


def test_spheroid_closed_form_matches_dipole_filled_spheroid_inside_focal_distance():
    """Exact field against the voxel reference where the series diverges (r < f) and where both apply."""
    A, B = 0.12, 0.0375
    f = math.sqrt(A * A - B * B)
    pos, mom = _voxel_spheroid(A, B, 1000.0, (0, 0, 1), h=0.0015)
    pts = torch.as_tensor([[0.0, 0.08, 0.0], [0.0, 0.08, 0.05], [0.0, 0.1, 0.0], [0.03, 0.05, 0.13], [0.0, 0.2, 0.2],
                           [0.1, 0.3, 0.4], [0.0, 0.0, 0.5]], dtype=torch.float64)
    assert float(torch.linalg.norm(pts[0])) < f and float(torch.linalg.norm(pts[1])) < f
    ref = S.dipole_chain_field(pts, pos, mom)
    ex = S.Spheroid(2 * A, 2 * B, 0.0, 1000.0, (0, 0, 0), pitch=0.0).field(pts)
    assert float(torch.max(torch.linalg.norm(ex - ref, dim=-1) / torch.linalg.norm(ref, dim=-1))) < 0.01


def test_spheroid_closed_form_continuous_at_series_switch():
    A, B = 0.12, 0.0375
    f = math.sqrt(A * A - B * B)
    sph = S.Spheroid(2 * A, 2 * B, 0.0, 1000.0, (0, 0, 0), pitch=40.0, yaw=20.0)
    d = torch.tensor([0.3, 0.5, 0.81], dtype=torch.float64); d = d / torch.linalg.norm(d)
    lo, hi = sph.field((3 * f - 1e-10) * d[None]), sph.field((3 * f + 1e-10) * d[None])
    assert float(torch.linalg.norm(lo - hi) / torch.linalg.norm(lo)) < 1e-6


def test_spheroid_closed_form_gradients():
    x = torch.tensor([0.01, -0.02, -0.15], dtype=torch.float64, requires_grad=True)
    pts = S.grid_points(0.4, 0.4, 0.05, z=0.0, origin=(-0.2, -0.2))
    f = lambda p: S.Spheroid(0.24, 0.075, 0.005, 1000.0, p, 70.0, 30.0).field(pts)[..., 2]
    assert torch.autograd.gradcheck(f, (x,), eps=1e-6, atol=1e-12, rtol=1e-4)
