import tempfile
import unittest
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from data import prepare, partition
from metrics import qini, verify


class Tests(unittest.TestCase):
    def test_ranking(self):
        t = np.array([1, 0, 1, 0])
        y = np.array([1, 0, 0, 1])
        scores = np.array([4, 3, 2, 1])
        self.assertAlmostEqual(qini(t, y, scores), 1)
        self.assertLess(qini(t, y, -scores), 0)

    def test_split(self):
        t = np.tile([0, 0, 1, 1], 100)
        y = np.tile([0, 1, 0, 1], 100)
        parts = partition(t, y)
        self.assertEqual(len(np.unique(np.concatenate(parts))), len(y))
        for rows, size in zip(parts, [60, 20, 20]):
            np.testing.assert_array_equal(np.bincount(2*t[rows]+y[rows]), [size]*4)

    def test_import(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.csv"
            header = [f"f{i}" for i in range(12)] + ["treatment", "conversion", "visit", "exposure"]
            path.write_text(",".join(header) + "\n" + "0.25,"*12 + "1,0,1,0\n")
            x, flags = prepare(path, Path(folder) / "sample.parquet")
            self.assertEqual(x.dtype, np.float32)
            self.assertEqual(flags["conversion"].dtype, np.uint8)
            self.assertEqual(flags["visit"][0], 1)
            with pq.ParquetFile(Path(folder) / "sample.parquet") as info:
                self.assertEqual(info.metadata.row_group(0).column(0).compression, "ZSTD")

    def test_native(self):
        self.assertLess(verify(), 1e-9)


if __name__ == "__main__":
    unittest.main()
