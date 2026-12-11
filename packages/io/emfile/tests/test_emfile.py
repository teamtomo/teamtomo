import numpy as np
import pytest

import emfile


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.float32])
def test_write_read_round_trip(tmp_path, dtype):
    data = np.arange(2 * 3 * 4).reshape((2, 3, 4)).astype(dtype)
    path = tmp_path / "test.em"
    emfile.write(path, data)

    header, read_data = emfile.read(path)
    assert (header["zdim"], header["ydim"], header["xdim"]) == (2, 3, 4)
    np.testing.assert_array_equal(read_data, data)
    assert read_data.dtype == data.dtype

    header_only, no_data = emfile.read(path, header_only=True)
    assert no_data is None
    assert header_only == header

    _, mmapped = emfile.read(path, mmap=True)
    np.testing.assert_array_equal(mmapped, data)


def test_write_refuses_to_overwrite(tmp_path):
    path = tmp_path / "test.em"
    data = np.zeros((1, 2, 2), dtype=np.float32)
    emfile.write(path, data)
    with pytest.raises(ValueError, match="exists"):
        emfile.write(path, data)
    emfile.write(path, data, overwrite=True)
