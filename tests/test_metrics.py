import numpy as np
from uxomag import metrics as M


def test_identity_and_scale():
    r = np.random.default_rng(0).normal(size=(50, 50))
    assert M.rel_l2(r, r) == 0 and M.nrmse_range(r, r) == 0
    e, k = M.shape_error(2 * r, r); assert e < 1e-12 and abs(k - 2) < 1e-12
    assert abs(M.ncc(3 * r + 1, r) - 1) < 1e-12


def test_trace_lag_detected():
    x = np.arange(2000); s = np.exp(-((x - 1000) / 30) ** 2) - 0.5 * np.exp(-((x - 1100) / 30) ** 2)
    sh = np.roll(s, 7)
    m = M.trace_metrics(s, sh); assert m["best_lag"] == 7 and m["ncc_at_best_lag"] > 0.999


def test_false_extrema_and_peak_errors():
    ref = np.zeros((200, 200)); ref[100, 100] = 100.0
    pred = ref.copy(); pred[20, 20] = 30.0; pred[100, 100] = 80.0
    assert M.false_extrema(pred, ref) == 1
    errs, med = M.peak_errors(pred, ref, [(100, 100)], 10); assert abs(med + 0.2) < 1e-12
