import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt

from vectorize import save_vectorized_figure


class VectorizedFigureTests(unittest.TestCase):
    def test_saves_pdf_beside_png_path(self):
        with tempfile.TemporaryDirectory() as output:
            png_path = Path(output) / "figure.png"
            figure, axis = plt.subplots()
            axis.plot([0, 1], [1, 0])
            try:
                pdf_path = save_vectorized_figure(figure, png_path)
            finally:
                plt.close(figure)

            self.assertEqual(pdf_path, png_path.with_suffix(".pdf"))
            self.assertTrue(pdf_path.is_file())
            self.assertTrue(pdf_path.read_bytes().startswith(b"%PDF"))

    def test_rejects_non_png_source_path(self):
        figure, _ = plt.subplots()
        try:
            with self.assertRaisesRegex(ValueError, "must have a .png extension"):
                save_vectorized_figure(figure, "figure.jpg")
        finally:
            plt.close(figure)


if __name__ == "__main__":
    unittest.main()
