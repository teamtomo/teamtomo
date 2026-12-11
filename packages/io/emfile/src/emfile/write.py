import struct
from pathlib import Path

import numpy as np

from .specs import dtype_spec, header_spec

dtype_spec_rev = {k: v for v, k in dtype_spec.items()}


def write(path, data, header_params={}, overwrite=False):
    """Write an array to an EM file.

    Parameters
    ----------
    path : str or os.PathLike
        Path of the ``.em`` file to write.
    data : array_like
        3D array with shape ``(zdim, ydim, xdim)``. Its dtype sets the data
        type stored in the header.
    header_params : dict, optional
        Header fields to set, keyed as in ``emfile.specs.header_spec``.
        These override the values derived from ``data``.
    overwrite : bool, default False
        Overwrite ``path`` if it already exists.

    Raises
    ------
    ValueError
        If ``path`` exists and ``overwrite`` is False.
    """
    path = Path(path).resolve().absolute()
    if path.exists() and not overwrite:
        raise ValueError(f"file {path} exists")
    # prepare header
    header = {
        "machine": 6,
        "version": 0,
        "unused": 0,
        "dtype": dtype_spec_rev[data.dtype.char],
        "xdim": data.shape[2],
        "ydim": data.shape[1],
        "zdim": data.shape[0],
    }
    header.update(header_params)

    for key, form in header_spec.items():
        s = struct.Struct(form)
        if form in "ib":
            value = int(header.get(key, 0))
        else:
            value = header.get(key, "A" * s.size).encode()
        header[key] = s.pack(value)

    # prepare data
    header_bin = b"".join(header.values())
    # TODO: cannot write dask array to bytes yet, so we have to convert
    data_bin = np.asarray(data).tobytes()

    with open(path, "bw+") as f:
        f.write(header_bin + data_bin)
