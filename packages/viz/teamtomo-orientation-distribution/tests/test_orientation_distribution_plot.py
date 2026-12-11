import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib import pyplot as plt
from scipy.spatial.transform import Rotation

import teamtomo_orientation_distribution as tod


def test_plot_renders_and_saves(tmp_path):
    image = tod.orientation_distribution_image(
        Rotation.random(2000, random_state=0).as_matrix(), 1, sidelength=64
    )
    output = tmp_path / "plot.png"
    fig, image_ax, polar_ax = tod.plot_orientation_distribution(
        image, colormap="cmocean:thermal", vmax=2.0, output_file=output, dpi=50
    )
    assert output.stat().st_size > 0
    assert polar_ax.name == "polar"
    assert [t.get_text() for t in polar_ax.get_yticklabels()] == ["30°", "60°", "90°"]
    assert image_ax.images[0].get_clim() == (0.0, 2.0)
    plt.close(fig)


def test_plot_does_not_save_unless_asked(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    image = tod.hemisphere_image([], [], resolution=0, sidelength=32)
    fig, _, _ = tod.plot_orientation_distribution(
        image, colormap=plt.get_cmap("magma"), colorbar=True
    )
    assert list(tmp_path.iterdir()) == []
    plt.close(fig)


def test_readme_example(tmp_path):
    """Matrices from anywhere (here scipy, xyz -> zyx), then plot."""
    rotations = Rotation.random(5000, random_state=0).as_matrix()  # xyz
    poses = rotations[..., ::-1, ::-1]  # zyx
    image = tod.orientation_distribution_image(poses, resolution=1, symmetry="C2")
    fig, _, _ = tod.plot_orientation_distribution(
        image, output_file=tmp_path / "od.png", dpi=50
    )
    assert image.shape == (1024, 1024)
    assert np.isfinite(image.compressed()).all()
    plt.close(fig)


def test_library_never_selects_a_backend():
    """The caller chooses the matplotlib backend, never the library."""
    src = Path(tod.__file__).parent
    for module in src.glob("*.py"):
        for node in ast.walk(ast.parse(module.read_text())):
            if isinstance(node, ast.Attribute) and node.attr == "use":
                raise AssertionError(f"{module.name}:{node.lineno} calls .use")
