"""Read EER (electron event representation) movies, on the CPU and the GPU.

- `EERFile`: a movie: its shape and metadata, and its frames rendered, at up to
  the super-resolution they were recorded with, and summed in groups;
- `ImageStack`, `DeviceImageStack`: the images, in the host's memory or a GPU's;
- `EERHeader`, `EERLayout`: the metadata, and where the frames are in the file.

The modules underneath decode bitstreams that are already in memory: `decode`
(the format, one frame at a time), `cpu` and `gpu` (many frames in parallel).
"""

from .header import EERHeader
from .images import DeviceImageStack, ImageStack
from .movie import EERFile
from .tiff import EERLayout
