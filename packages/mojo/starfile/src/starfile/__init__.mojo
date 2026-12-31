"""Read and write STAR files, such as RELION's.

- `StarFile`: the data blocks of a file;
- `DataBlock`: a table, or a list of names with one value each;
- `Column`: one of its columns: integers, floats or text.

`tokens` is the parser underneath: it needs only the standard library, and leaves
the threads to the caller.
"""

from .blocks import Column, DataBlock
from .file import StarFile
