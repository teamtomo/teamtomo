"""The Python `EerParams` NamedTuple, for the decoder of the Mojo package `eerfile`."""

from std.python import PythonObject

from eerfile.decode import DecodeParams

# output dtypes (`EerParams.out_dtype`). Counts are added straight into the
# output, so only dtypes that hold them exactly (or wrap, as the reference's
# integer conversion does) are here; others are rendered as int32 and converted.
comptime OUT_U8 = 0
comptime OUT_I16 = 1  # also uint16: +1 is the same bits either way
comptime OUT_I32 = 2
comptime OUT_F32 = 4


def read_params(p: PythonObject) raises -> DecodeParams:
    """`DecodeParams` from the Python `EerParams` (read by name)."""
    return DecodeParams(
        n_frames=Int64(Int(py=p.n_frames)),
        n_groups=Int64(Int(py=p.n_groups)),
        width=Int64(Int(py=p.width)),
        n_pixels=Int64(Int(py=p.n_pixels)),
        skipbits=Int64(Int(py=p.skipbits)),
        horzbits=Int64(Int(py=p.horzbits)),
        vertbits=Int64(Int(py=p.vertbits)),
        hshift=Int64(Int(py=p.hshift)),
        vshift=Int64(Int(py=p.vshift)),
        hsize=Int64(Int(py=p.hsize)),
        vsize=Int64(Int(py=p.vsize)),
        band=Int64(Int(py=p.band)),
        n_bands=Int64(Int(py=p.n_bands)),
        zero_output=Int64(Int(py=p.zero_output)),
        threads=Int64(Int(py=p.threads)),
    )
