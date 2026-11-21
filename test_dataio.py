import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

import dataIO


class GridFixture(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "grid.3ds"

    def write_grid(self, nx=3, ny=2):
        points = 4
        channels = ["LI Demod 1 X (A)", "Z (m)", "Bias (V)", "X (m)", "Y (m)"]
        y, x, energy, channel = np.indices((ny, nx, points, len(channels)))
        data = (10000 * y + 1000 * x + 100 * channel + energy).astype(np.float32)
        parameters = np.arange(ny * nx * 2, dtype=np.float32).reshape(ny, nx, 2)
        records = np.concatenate(
            (parameters, data.transpose(0, 1, 3, 2).reshape(ny, nx, -1)),
            axis=-1,
        )
        header = (
            f'Grid dim="{nx} x {ny}"\r\n'
            "Grid settings=0;0;3E-9;2E-9;0\r\n"
            'Fixed parameters="Sweep Start;Sweep End"\r\n'
            'Experiment parameters=""\r\n'
            "# Parameters (4 byte)=2\r\n"
            f"Points={points}\r\n"
            f'Channels="{";".join(channels)}"\r\n'
            "Direction=Up\r\n"
            ":HEADER_END:\r\n"
        ).encode("ascii")
        self.path.write_bytes(header + records.astype(">f4").tobytes())
        return data, parameters


class ThreeDSLoadingTests(GridFixture):
    def test_spatial_order_and_channel_layout(self):
        for nx, ny in ((3, 2), (2, 3), (3, 3), (1, 3), (3, 1)):
            with self.subTest(nx=nx, ny=ny):
                expected_data, expected_parameters = self.write_grid(nx, ny)
                data, metadata, parameters = dataIO.load_3ds(self.path)
                self.assertEqual(metadata["grid_dim"], (nx, ny))
                self.assertEqual(metadata["direction"], "Up")
                self.assertEqual(data.dtype, np.dtype(">f4"))
                np.testing.assert_array_equal(data, expected_data)
                np.testing.assert_array_equal(parameters, expected_parameters)

    def test_cropped_rows_preserve_remaining_pixel_records(self):
        expected_data, expected_parameters = self.write_grid(nx=3, ny=27)
        with self.path.open("rb") as stream:
            dataIO.parse_metadata(stream)
            offset = stream.tell()
        original = self.path.read_bytes()
        header = original[:offset].replace(b'Grid dim="3 x 27"', b'Grid dim="3 x 2"')
        row_bytes = 3 * (2 + 4 * 5) * 4
        self.path.write_bytes(header + original[offset + 25 * row_bytes:])
        data, _, parameters = dataIO.load_3ds(self.path)
        np.testing.assert_array_equal(data, expected_data[25:])
        np.testing.assert_array_equal(parameters, expected_parameters[25:])

    def test_truncated_payload_raises_explicit_error(self):
        self.write_grid()
        self.path.write_bytes(self.path.read_bytes()[:-4])
        with self.assertRaisesRegex(ValueError, "expected 132 floats, got 131"):
            dataIO.load_3ds(self.path)

    def test_invalid_dimensions_or_parameter_count_raise(self):
        for original, invalid in (
            (b'Grid dim="3 x 2"', b'Grid dim="0 x 2"'),
            (b'Grid dim="3 x 2"', b'Grid dim="3 x 0"'),
            (b"Points=4", b"Points=0"),
            (b"# Parameters (4 byte)=2", b"# Parameters (4 byte)=-1"),
        ):
            with self.subTest(invalid=invalid):
                self.write_grid()
                self.path.write_bytes(self.path.read_bytes().replace(original, invalid))
                with self.assertRaisesRegex(ValueError, "invalid grid dimensions"):
                    dataIO.load_3ds(self.path)

    def test_missing_header_end_raises(self):
        self.path.write_bytes(b'Grid dim="3 x 2"\r\n')
        with self.assertRaisesRegex(ValueError, "missing :HEADER_END: marker"):
            dataIO.load_3ds(self.path)

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            dataIO.load_3ds(self.path)


class LoadDataTests(GridFixture):
    def test_wrapper_preserves_axes_and_normalization(self):
        raw, _ = self.write_grid()
        expected_topography = raw[:, :, 0, 1] * 1e9
        expected_topography = (
            expected_topography - expected_topography.mean(axis=1, keepdims=True)
        ) / expected_topography.std(axis=1, keepdims=True)
        for arguments in (
            {"data_path": self.path},
            {"data_dir": self.path.parent, "DATA_NAME": self.path.name},
        ):
            with self.subTest(arguments=arguments), contextlib.redirect_stdout(io.StringIO()):
                topography, data, bias, x, y = dataIO.load_data(**arguments)
                np.testing.assert_array_equal(topography, expected_topography)
                np.testing.assert_array_equal(data, raw[:, :, :, 0] * 1e9)
                np.testing.assert_array_equal(bias, raw[0, 0, :, 2])
                np.testing.assert_array_equal(x, raw[0, :, 0, 3])
                np.testing.assert_array_equal(y, raw[:, 0, 0, 4])
                self.assertEqual(topography.shape, (2, 3))
                self.assertEqual(data.shape, (2, 3, 4))


if __name__ == "__main__":
    unittest.main()
