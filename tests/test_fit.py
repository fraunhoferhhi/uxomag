import numpy as np
import pandas as pd
import torch

from uxomag import sources as S, survey as V, fit as F


def _synthetic_survey():
    truth = S.Cylinder(0.26, (0.07, 0.085), (0.035, 0.025), 8000.0, (2.0, 2.3, -0.05), pitch=80.0, yaw=30.0, n_segments=20)
    pts, ids = V.parallel_tracks(4, 4, 0.25, step=0.02, rng=np.random.default_rng(0))
    df = V.sample_survey(truth.field, pts, ids, 0.3, gradiometer_offset=0.5, rng=np.random.default_rng(1))
    df = df.rename(columns={"Z": "H"})
    return truth, df


def test_recovers_synthetic_cylinder():
    truth, df = _synthetic_survey()
    spec = F.FitSpec("cylinder", 0.26, (0.07, 0.085), (0.035, 0.025), 5000.0, n_segments=20, gradiometer_offset=0.5)
    params, m, _ = F.fit_object(spec, df, iters=250, screen_iters=20, starts=[(90.0, 0.0), (90.0, 45.0), (45.0, 90.0)])
    assert m["ncc"] > 0.995
    assert abs(params["x"] - 2.0) < 0.03 and abs(params["y"] - 2.3) < 0.03
    assert abs(params["amplitude"] / 8000.0 - 1) < 0.1


def test_block_split_covers_both_halves():
    _, df = _synthetic_survey(); a, b = F.block_split(df, 0.5)
    assert len(a) + len(b) == len(df) and abs(len(a) - len(b)) < 0.2 * len(df)
