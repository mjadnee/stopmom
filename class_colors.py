"""Shared class-color compatibility for current and older cluster exports."""

import numpy as np
from matplotlib.colors import to_rgb

LEGACY_YELLOW = "#FFEA00"
CLASS_YELLOW = "#A68F00"


def update_legacy_class_colors(colors):
    """Replace the old pale yellow without changing other saved colors."""
    updated = np.array(colors, dtype=float, copy=True)
    yellow = np.all(np.isclose(updated, to_rgb(LEGACY_YELLOW), rtol=0, atol=1e-6), axis=1)
    updated[yellow] = to_rgb(CLASS_YELLOW)
    return updated
