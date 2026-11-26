# Experiments

Scripts that regenerate the figures and tables of the paper and its revision. Each writes CSV tables and figures
into `results/` (ignored by git). Run from this directory with the package installed.

| script | what it produces |
|---|---|
| `segment_convergence.py` | relative field error of the segmented cylinder against a 1000-segment reference, as a function of segment length over closest approach; the segment-length rule |
| `model_divergence_cpa.py` | dipole and spheroid versus cylinder as a function of closest approach over object length, at the same source and fitted |
| `analytic_cylinder_check.py` | dipole chain versus the closed-form field of a uniformly magnetised hollow cylinder (needs `magpylib`) |
| `noise_diversity.py` | statistics and spectral envelope of a directory of background recordings; Gaussianity of the resynthesis |
| `refit_object.py` | fit of the three source models to a measured object trajectory, in-sample and held-out |
| `gridding_eval.py` | evaluation of gridding methods on synthetic surveys with anomaly-local metrics; external gridders (e.g. a neural network) plug in through a callable |
| `hallucination_test.py` | gridders applied to surveys without any source, carrying real noise |
| `spheroid_series_check.py` | truncation error of the spheroid's multipole series against a dipole-filled spheroid; range of validity of dipole and dipole + octupole |
| `trajectory_attribution.py` | refits on synthetic traces with movement-model jitter and a reading latency, against the residual of the real fits |
| `refit_tables.py` | source-model tables (in-sample and held-out NCC per model and height) from the outputs of `refit_object.py` |
| `plot_refit_traces.py` | measured trace against the three fitted source models for one survey |
| `plot_refit_series.py` | NCC of the source models against closest approach over object length |
| `plot_model_divergence.py` | figure of `model_divergence_cpa.py`: same-source and fitted curves |
| `plot_gridding_maps.py` | maps of the gridding methods on a synthetic survey and on a 20 m block of a real survey |
| `real_survey_eval.py` | real-survey evaluation against a list of known objects: peak ratio, localisation, detection, unlisted anomalies, leave-one-channel-out |
| `plot_real_survey_objects.py` | per-object amplitude and detection on the real survey, without object coordinates |

## Object specifications

`objects/shell_75mm.json` and `objects/projectile_85mm.json` describe the two measured items (geometry from the
manufacturer drawings, magnetisation from the material table as a starting value; the fit determines the effective value).
`rotation_columns` maps the recorded rotation columns to (tilt about x, tilt about y, heading): in the HHI probe export the
heading is `RotationY`.
