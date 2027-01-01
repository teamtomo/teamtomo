"""Read and write TIFF movies and gain references, on several threads.

- `TIFFFile`: a file: its header, and its images read, all or some of them, as the
  type they are stored as or as float32;
- `write_tiff`: write images, packed with LZW or deflate;
- `TIFFHeader`: the shape, type and pixel size of the images;
- `TIFFArray`: the images.

The modules underneath pack and unpack strips that are already in memory:
`lzw`, `deflate` and `pack_deflate`.
"""

from .file import TIFFArray, TIFFFile
from .header import TIFFHeader
from .write import write_tiff
