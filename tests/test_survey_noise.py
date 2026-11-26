import numpy as np
import torch
from scipy.signal import welch
from scipy.stats import kurtosis

from uxomag import sources as S, survey as V, noise as N


def test_parallel_tracks_geometry():
    pts, ids = V.parallel_tracks(4, 6, 0.5, step=0.05, rng=np.random.default_rng(0))
    assert ids.max() == 8 and pts[:, 0].min() > -1.0 and pts[:, 1].max() < 6 + 1.5
    line0 = pts[ids == 0]; assert np.allclose(line0[:, 0][:10], 0.0)


def test_upright_sensor_reads_bz_and_tilt_projects():
    d = S.Dipole(0.3, (2, 2, -0.5))
    pts = np.array([[2.0, 2.0], [2.3, 2.0]]); ids = np.zeros(2, int)
    df = V.sample_survey(d.field, pts, ids, 0.2)
    B = d.field(torch.tensor([[2.0, 2.0, 0.2], [2.3, 2.0, 0.2]], dtype=torch.float64)).numpy()
    assert np.allclose(df.value.values, B[:, 2] * 1e9)
    axis = V.sensor_direction(0, 0, 0); assert np.allclose(axis, [0, 0, 1])
    axis = V.sensor_direction(0, 30, 0); assert abs(axis[2] - np.cos(np.deg2rad(30))) < 1e-12


def test_gradiometer_is_difference_of_two_heights():
    d = S.Dipole(0.3, (2, 2, -0.5))
    pts = np.array([[2.1, 2.0]]); ids = np.zeros(1, int)
    g = V.sample_survey(d.field, pts, ids, 0.2, gradiometer_offset=0.5).value.values[0]
    b1 = d.field(torch.tensor([[2.1, 2.0, 0.2]], dtype=torch.float64)).numpy()[0, 2]; b2 = d.field(torch.tensor([[2.1, 2.0, 0.7]], dtype=torch.float64)).numpy()[0, 2]
    assert abs(g - (b1 - b2) * 1e9) < 1e-9


def test_channel_bundle_and_offsets():
    pts, ids = V.parallel_tracks(3, 3, 0.5, step=0.05, snake=False, rng=np.random.default_rng(1))
    P, T, C = V.channel_bundle(pts, ids, 5, 0.25)
    assert len(P) == 5 * len(pts) and set(C) == {1, 2, 3, 4, 5}
    d = S.Dipole(0.0, (1.5, 1.5, -0.5))
    df = V.sample_survey(d.field, P, T, 0.2, channel_id=C, channel_offset_nT=3.0, rng=np.random.default_rng(2))
    med = df.groupby("SensorID").value.median()
    assert med.std() > 0.5   # channels received distinct offsets


def test_resynthesis_matches_psd_and_is_gaussian():
    rng = np.random.default_rng(3)
    ref = np.cumsum(rng.normal(size=20000)); ref -= np.convolve(ref, np.ones(501) / 501, mode="same")
    y = N.resynthesize_psd(ref, 20000, rng=rng)
    f, pr = welch(ref - ref.mean(), nperseg=1024); _, py = welch(y, nperseg=1024)
    band = (f > 0.005) & (f < 0.2)
    assert np.abs(np.log10(py[band]) - np.log10(pr[band])).mean() < 0.15
    assert abs(kurtosis(y)) < 0.3


def test_extract_residual_removes_anomaly():
    rng = np.random.default_rng(4); x = np.arange(5000)
    trace = 2 * rng.normal(size=5000) + 500 * np.exp(-((x - 2500) / 40) ** 2)
    res = N.extract_residual(trace)
    assert res.std() < 5 and len(res) > 1000
