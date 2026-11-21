"""Save a Matplotlib figure as a PDF beside its PNG export."""

from os import PathLike
from pathlib import Path

from matplotlib.figure import Figure


def save_vectorized_figure(figure: Figure, png_path: str | PathLike[str]) -> Path:
    """Write a PDF copy of a plotted figure beside its PNG output."""
    png_path = Path(png_path)
    if png_path.suffix.lower() != ".png":
        raise ValueError("png_path must have a .png extension")

    pdf_path = png_path.with_suffix(".pdf")
    figure.savefig(pdf_path, format="pdf", bbox_inches="tight")
    return pdf_path
