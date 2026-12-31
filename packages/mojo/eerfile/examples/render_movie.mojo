"""Render an EER movie to dose fractions, on a GPU if there is one.

    mojo run render_movie.mojo movie.eer [frames per fraction]
"""

from std.sys import argv, has_accelerator

from max.gpu.host import DeviceContext

from eerfile import EERFile, ImageStack


def main() raises:
    if len(argv()) < 2:
        raise Error("usage: render_movie.mojo movie.eer [frames per fraction]")
    var movie = EERFile(String(argv()[1]))
    var frames_per_group = atol(argv()[2]) if len(argv()) > 2 else 20
    print(movie)
    var dose = movie.header.total_dose()
    if dose:
        print("total dose:", dose.value(), "electrons per square angstrom")

    var fractions: ImageStack[DType.float32]
    comptime if has_accelerator():
        fractions = movie.render(DeviceContext(), frames_per_group).to_host()
    else:
        fractions = movie.render(frames_per_group)

    for i in range(len(fractions)):
        var electrons: Float64 = 0
        for count in fractions.image(i):
            electrons += Float64(count)
        var n_pixels = fractions.height * fractions.width
        print("fraction", i, "has", electrons / Float64(n_pixels), "e/pixel")
