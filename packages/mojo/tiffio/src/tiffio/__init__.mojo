"""Read TIFF movies and gain references, on several threads.

- `TIFFFile`: a file: its header, and its images read, all or some of them, as the
  type they are stored as or as float32;
- `TIFFHeader`: the shape, type and pixel size of the images;
- `TIFFArray`: the images.

The modules underneath unpack strips that are already in memory: `lzw` and
`deflate`.
"""

from .file import TIFFArray, TIFFFile
from .header import TIFFHeader
