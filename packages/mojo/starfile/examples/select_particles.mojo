"""Write a particle file, then keep the particles of one class."""

from std.os.path import join
from std.tempfile import TemporaryDirectory

from starfile import DataBlock, StarFile


def write_particles(path: String) raises:
    var optics = DataBlock("optics", is_loop=False)
    optics.add_float("rlnVoltage", 300.0)
    optics.add_float("rlnImagePixelSize", 1.35)

    var particles = DataBlock("particles")
    particles.add_floats("rlnCoordinateX", [10.5, 200.25, 31.0, 47.5])
    particles.add_ints("rlnClassNumber", [1, 2, 1, 2])
    particles.add_strings(
        "rlnMicrographName", ["a.mrc", "a.mrc", "b.mrc", "b.mrc"]
    )

    var star = StarFile()
    star.add(optics^)
    star.add(particles^)
    star.write(path)


def main() raises:
    with TemporaryDirectory() as directory:
        var path = join(directory, "particles.star")
        write_particles(path)

        var star = StarFile(path)
        ref particles = star["particles"]
        var x = particles.floats("rlnCoordinateX")
        var micrographs = particles.strings("rlnMicrographName")
        var classes = particles.ints("rlnClassNumber")

        var kept = DataBlock("particles")
        var rows = [r for r in range(len(classes)) if classes[r] == 2]
        kept.add_floats("rlnCoordinateX", [x[r] for r in rows])
        kept.add_strings("rlnMicrographName", [micrographs[r] for r in rows])
        star.add(kept^)  # replaces the block of that name
        print(star.to_string())
