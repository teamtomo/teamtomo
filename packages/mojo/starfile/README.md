# starfile

Read and write STAR files, such as RELION's, in Mojo, as typed columns, on several
threads. No Python is involved. The conda package holds Mojo source, for Mojo 1.3.

## Install

With [pixi](https://pixi.sh), from the mojo-forge channel. List it first: conda-forge
has a Python package of the same name.

```toml
[workspace]
channels = ["https://prefix.dev/mojo-forge", "https://conda.modular.com/max", "conda-forge"]

[dependencies]
starfile = "*"
```

## Use

```mojo
from starfile import DataBlock, StarFile


def main() raises:
    var star = StarFile("particles.star")
    var voltage = star["optics"].float("rlnVoltage")

    ref particles = star["particles"]
    var x = particles.floats("rlnCoordinateX")  # List[Float64]
    var classes = particles.ints("rlnClassNumber")  # List[Int64]
    var names = particles.strings("rlnMicrographName")  # List[String]

    particles.add_floats("rlnCoordinateX", [value / 2 for value in x])
    star.write("binned.star")
```

A `StarFile` has `DataBlock`s, and a block has `Column`s:

| | |
| --- | --- |
| `StarFile(path)`, `StarFile.parse(text)` | read a file, or its text |
| `star["particles"]`, `star.block_names()`, `"optics" in star` | its blocks |
| `block.ints(name)`, `.floats(name)`, `.strings(name)` | a copy of a column |
| `block.int(name)`, `.float(name)`, `.string(name)` | the value of a column with one row |
| `block[name]`, `block.column_names()`, `block.n_rows()` | its columns |
| `block[name].values[List[Float64]]` | the values themselves, to read or change in place |
| `block.add_floats(name, values)`, `.add_float(name, value)`, ... | add or replace a column |
| `star.add(block)`, `star.write(path)`, `star.to_string()` | build and write a file |

A block is a table (`loop_`), or a list of names with one value each
(`DataBlock(name, is_loop=False)`). Both are read the same way: the columns of the
second kind have one row.

To run the example: `mojo run examples/select_particles.mojo`.

## Conventions

- **Names** are without their `data_` or `_`.
- **Types.** A column is read as integers if every value is one, else as floats if
  every value is a number or missing (`nan`, `<NA>` or `""`, read as NaN), else as
  text. `floats` also gives a column of integers. To keep text such as `007`, name
  its column in `StarFile(path, as_strings=["id"])`.
- **Integers** of 19 digits or more are read as floats. `True` and `False` are text.
- **Comments** run from a `#` outside quotes to the end of the line. They are not
  kept.
- **Writing** gives floats in full, so that a file read again has the same values,
  and puts quotes around text that needs them.
- Multi-line values (`;`), as in mmCIF files, are not supported.

## Develop

From the root of the TeamTomo repository:

```bash
cd packages/mojo/starfile
mojo run -I src tests/test_reading.mojo
rattler-build build --recipe conda.recipe -c https://conda.modular.com/max -c conda-forge
```

The Python package
[starfile](https://github.com/teamtomo/teamtomo/tree/main/packages/io/starfile)
links to this source, and compiles its tokeniser from it. Its tests compare both
with pandas, and run the tests here.

## Credits

Written by Alister Burt and the TeamTomo contributors, from the Mojo tokeniser of
the Python starfile, whose reading of STAR files it follows. The contributors to starfile are
in the repository's history.

- The format: [Hall (1991)](https://doi.org/10.1021/ci00002a020).

BSD 3-Clause, see [LICENSE](LICENSE).
