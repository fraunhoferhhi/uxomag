# uxomag

Physics-based simulation of magnetic gradiometer surveys over unexploded ordnance (UXO).

The package accompanies the paper *Differentiable Simulation of Magnetic UXO Surveys from Source Models to Field Data*
(Kovalenko et al., submitted to the IEEE Sensors Journal) and contains the parts of the pipeline that the paper describes, in a form that can be run and
checked on its own:

- **Source models** (`uxomag.sources`): point dipole; prolate spheroidal shell with the exact exterior field of uniform
  axial magnetisation (closed form, or its multipole series truncated after a chosen order); and the segmented cylinder
  with axially varying diameter and wall thickness, a sum of dipole fields. No empirical post-processing is applied.
- **Survey model** (`uxomag.survey`): parallel-line trajectories with Bézier turns and positional jitter, sensor tilt
  and height variation, projection onto the sensor axis, single-sensor and vertical-gradiometer readings,
  multi-channel arrays with optional per-channel offset, drift and noise-level differences.
- **Noise model** (`uxomag.noise`): extraction of residual background noise from measured recordings and
  resynthesis with matched power spectral density.
- **Metrics** (`uxomag.metrics`): relative L2 error, range-normalised RMSE, shape and curvature errors, anomaly-local
  errors, relative peak error, false-extrema count, and a lag diagnostic.
- **Fitting** (`uxomag.fit`): differentiable fit of a source model to a measured trajectory with a documented set of
  free parameters.
- **Experiments** (`experiments/`): scripts that regenerate the figures and tables of the paper and its revision.

## Installation

```
pip install -e ".[validate,gridding]"
```

## Validation

```
pytest
```

The tests compare the dipole kernel with the closed-form expression, the segmented cylinder with the closed-form
field of a uniformly magnetised hollow cylinder (via Magpylib), the spheroid's closed form and multipole series with a
spheroid filled with point dipoles, and check gradients, the segment-length rule and the noise resynthesis.

## Scope and limitations

The models assume uniform axial magnetisation of hollow, axisymmetric shells; demagnetisation, induced
magnetisation and non-axisymmetric geometry (fins, fuzes) are not represented. The segmented cylinder agrees with the closed-form field of a uniformly magnetised hollow cylinder to about 0.5 per cent
beyond two object lengths and to about 3 per cent at 0.6 object lengths (see `experiments/analytic_cylinder_check.py`); its
discretisation error is second order in the segment length, with one per cent reached at a segment length of a quarter of
the closest approach (`sources.segments_for_accuracy`).

## Data

The measured surveys, the background-noise recordings and the weights of the gridding network used in the paper are
not included; the survey data belong to third parties and cannot be redistributed. The experiments that need them take
file paths as arguments and read the formats documented in `uxomag.io`: the HHI probe exports (`FieldData_*.csv`,
`SensorData_*.csv`), the SENSYS ASC export of multi-channel surveys, and an object list for real-survey evaluation.
A neural gridder is plugged in as an external callable `grid(df, width, height, resolution)` (`--external module:function`).
Everything else, including all synthetic experiments, runs without external data.

## License

Software Copyright License for Academic Use, Version 2.0 (see `LICENSE`). Use for non-commercial evaluation,
testing and academic research is permitted free of charge; commercial use requires a separate licence from
Fraunhofer HHI (info@hhi.fraunhofer.de).
