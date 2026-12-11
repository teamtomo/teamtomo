"""Command line interface: ``teamtomo-orientation-distribution``."""

from __future__ import annotations

from pathlib import Path  # noqa: TC003 (typer reads annotations at runtime)
from typing import Annotated

import typer

app = typer.Typer(add_completion=False)


@app.command()
def main(
    output_orientation_file: Annotated[
        Path,
        typer.Option(
            "--output-orientation-file", "-o", help="Image file to write (e.g. .png)."
        ),
    ],
    grid_resolution: Annotated[
        int, typer.Option(min=0, max=5, help="H3 grid resolution, 0-5.")
    ],
    star_file: Annotated[
        Path | None,
        typer.Option(exists=True, dir_okay=False, help="RELION particle STAR file."),
    ] = None,
    cs_file: Annotated[
        Path | None,
        typer.Option(exists=True, dir_okay=False, help="cryoSPARC particle .cs file."),
    ] = None,
    symmetry: Annotated[
        str | None,
        typer.Option(help="Point group to expand the poses by: Cn, Dn, T, O or I."),
    ] = None,
    colormap: Annotated[
        str, typer.Option(help="Colormap name from the cmap catalog.")
    ] = "viridis",
    vmax: Annotated[
        float | None,
        typer.Option(help="Top of the colour scale. If unset, the data maximum."),
    ] = None,
    image_size: Annotated[
        int, typer.Option(min=16, help="Side length of the rendered image (pixels).")
    ] = 1024,
) -> None:
    """Plot the distribution of particle viewing directions.

    Viewing directions (and their symmetry mates) are binned on an H3 equal-area
    hexagonal grid and shown as density relative to a uniform distribution
    (1 = uniform) on the upper hemisphere. The radius is the angle from the
    volume's z axis (0-90°) and the angle the azimuth from x towards y. A
    direction in the lower hemisphere is folded onto the opposite direction,
    which gives a mirror-image projection.

    Grid resolution is the h3 grid resolution.

    - resolution 0:       122 cells, every   ~20 degrees

    - resolution 1:       842 cells, every  ~7.5 degrees

    - resolution 2:     5,882 cells, every    ~3 degrees

    - resolution 3:    41,162 cells, every    ~1 degrees

    - resolution 4:   288,122 cells, every  ~0.4 degrees

    - resolution 5: 2,016,842 cells, every ~0.17 degrees

    c.f. https://h3geo.org/docs/core-library/restable

    Colormap names: https://cmap-docs.readthedocs.io/en/stable/catalog/

    Symmetry: 'Cn' and 'Dn' (n >= 1) have their n-fold axis along z, and 'Dn' a
    2-fold along x, as in RELION. 'T', 'O' and 'I' use the orientation of
    scipy.spatial.transform.Rotation.create_group().
    """
    if (star_file is None) == (cs_file is None):
        raise typer.BadParameter("give exactly one of --star-file and --cs-file")

    # the only place a backend is chosen: the library never calls matplotlib.use
    import matplotlib

    matplotlib.use("Agg")

    from teamtomo_orientation_distribution import (
        orientation_distribution_image,
        plot_orientation_distribution,
        read_cryosparc_poses,
        read_relion_poses,
    )

    if star_file is not None:
        poses = read_relion_poses(star_file)
    else:
        assert cs_file is not None
        poses = read_cryosparc_poses(cs_file)

    image = orientation_distribution_image(
        poses, resolution=grid_resolution, symmetry=symmetry, sidelength=image_size
    )
    typer.echo(f"Maximum density (relative to uniform): {image.max():.3f}")
    if vmax is not None:
        typer.echo(f"Using vmax: {vmax:.3f}")
    plot_orientation_distribution(
        image, colormap=colormap, vmax=vmax, output_file=output_orientation_file
    )
    typer.echo(f"Wrote {output_orientation_file}")


def cli() -> None:
    """Entry point for the console script."""
    app()
