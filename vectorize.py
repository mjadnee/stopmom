from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure


def save_vectorized_figure(
    figure: Figure, raster_path: str | Path
) -> Path:
    """Save an SVG copy beside a figure's raster output path."""
    raster_path = Path(raster_path)
    svg_path = raster_path.with_suffix(".svg")

    with mpl.rc_context({"svg.fonttype": "none"}):
        figure.savefig(svg_path, bbox_inches="tight")

    print(f"Saved vector figure to {svg_path}")
    return svg_path
