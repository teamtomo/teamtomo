"""Read and write MRC files, on several threads.

- `MRCFile`: a file: its header, and its data read, all or some sections of it, as
  the type it is stored as or as float32;
- `write_mrc`: write a volume, or a stack of images;
- `MRCHeader`: the shape, the pixel size, and the rest;
- `MRCArray`: the data.
"""

from .file import MRCArray, MRCFile, write_mrc
from .header import MRCHeader
