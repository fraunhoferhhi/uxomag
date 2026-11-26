"""uxomag: physics-based simulation of magnetic surveys over unexploded ordnance."""

from . import sources, noise, survey, metrics, io, fit, gridders

__all__ = ["sources", "noise", "survey", "metrics", "io", "fit", "gridders"]
__version__ = "0.1.0"
