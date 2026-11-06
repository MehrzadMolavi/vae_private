"""One helper for loading a few examples from a large practice archive."""

from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np


def read_rows(path, key, rows):
    """Read selected rows, for example read_rows(path, 'smiles', [0, 5, 10]).

    Large arrays are temporarily unpacked to disk so they do not fill RAM.
    The temporary file is removed automatically after copying the selected rows.
    """
    with TemporaryDirectory() as folder:
        # An NPZ archive stores each array as a separate NPY file.
        with ZipFile(path) as archive:
            filename = archive.extract(f"{key}.npy", folder)

        # Keep the full array on disk; use normal NumPy indexing to select rows.
        data = np.load(filename, mmap_mode="r", allow_pickle=False)
        try:
            return np.array(data[rows])
        finally:
            # Release the file before the temporary folder is removed (Windows).
            del data
