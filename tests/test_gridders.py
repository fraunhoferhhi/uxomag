import numpy as np
from uxomag import sources as S, survey as V, gridders as G, metrics as M


def test_linear_gridder_recovers_smooth_field():
    d = S.Dipole(0.3, (3, 3, -0.8)); pts, ids = V.parallel_tracks(6, 6, 0.25, step=0.02, rng=np.random.default_rng(0))
    df = V.sample_survey(d.field, pts, ids, 0.2)
    grid = G.linear(df, 6, 6, 0.05); ref = d.field(S.grid_points(6, 6, 0.05, z=0.2))[..., 2].numpy() * 1e9
    assert M.rel_l2(grid, ref) < 0.1


def test_rasterize_marks_empty_cells():
    d = S.Dipole(0.3, (3, 3, -0.8)); pts, ids = V.parallel_tracks(6, 6, 0.5, step=0.02, rng=np.random.default_rng(0))
    img = G.rasterize(V.sample_survey(d.field, pts, ids, 0.2), 6, 6, 0.05)
    assert np.isnan(img).mean() > 0.5 and np.isfinite(img).any()
