"""The bootcamp helper should behave like ordinary NumPy row selection."""

import numpy as np
import pytest

from Bootcamp.data import read_rows


@pytest.mark.parametrize("compressed", [False, True])
def test_read_rows_matches_numpy(tmp_path, compressed):
    path = tmp_path / "examples.npz"
    arrays = {
        "tokens": np.arange(60, dtype=np.int16).reshape(15, 4),
        "strings": np.asarray([f"molecule-{i}" for i in range(15)]),
        "fortran": np.asfortranarray(np.arange(30).reshape(15, 2)),
    }
    save = np.savez_compressed if compressed else np.savez
    save(path, **arrays)

    for key, values in arrays.items():
        for rows in ([0, 7, 14], [4, 1, 4], [], slice(0, 3)):
            result = read_rows(path, key, rows)
            np.testing.assert_array_equal(result, values[rows])
            assert result.dtype == values.dtype

    # Temporary files are released: later reads still work on Windows.
    np.testing.assert_array_equal(read_rows(path, "tokens", [1]), arrays["tokens"][[1]])
