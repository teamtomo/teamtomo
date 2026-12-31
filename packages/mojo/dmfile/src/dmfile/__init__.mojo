"""Read Gatan DigitalMicrograph files (DM3 and DM4), such as gain references.

- `DMFile`: a file: its images and tags, and the images' data read, on several
  threads, as the type it is stored as or as float32;
- `DMImage`: the shape, type and pixel size of an image;
- `DMArray`: the data;
- `Tags`: all tags of the file, by name.
"""

from .file import DMArray, DMFile, DMImage
from .tags import ArrayInFile, Tags
