"""Print what a TIFF file holds, and the mean of each image.

    mojo run examples/show_movie.mojo examples/tiny.tif
"""

from std.sys import argv

from tiffio import TIFFFile


def main() raises:
    var movie = TIFFFile(String(argv()[1]))
    print(movie)
    if movie.header.pixel_size:
        print("pixels of", movie.header.pixel_size.value(), "Angstroms")

    var frames = movie.read()  # float32
    for i in range(len(frames)):
        var sum = Float64(0)
        for value in frames.image(i):
            sum += Float64(value)
        print("image", i, "mean", sum / Float64(frames.height * frames.width))
