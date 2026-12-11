import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
import starfile
from _orientation_distribution_angles import (
    poses_from_angles,
)
from matplotlib import pyplot as plt
from scipy.spatial.transform import Rotation
from typer.testing import CliRunner

import teamtomo_orientation_distribution as tod
from teamtomo_orientation_distribution._cli import app
from teamtomo_orientation_distribution._io import _cryosparc_pose_to_rotation_matrix

ROT = np.array([10.0, 120.0, 250.0])
TILT = np.array([5.0, 90.0, 170.0])
PSI = np.array([0.0, 45.0, -30.0])


@pytest.fixture
def star_path(tmp_path):
    path = tmp_path / "particles.star"
    optics = pd.DataFrame({"rlnOpticsGroup": [1], "rlnImagePixelSize": [1.0]})
    particles = pd.DataFrame(
        {"rlnAngleRot": ROT, "rlnAngleTilt": TILT, "rlnAnglePsi": PSI}
    )
    starfile.write({"optics": optics, "particles": particles}, path)
    return path


@pytest.fixture
def cs_poses():
    return Rotation.random(5, random_state=2).as_rotvec().astype(np.float32)


@pytest.fixture
def cs_path(tmp_path, cs_poses):
    path = tmp_path / "particles.cs"
    dtype = [("uid", "<u8"), ("alignments3D/pose", "<f4", (3,))]
    cs = np.zeros(5, dtype=dtype)
    cs["uid"] = np.arange(5)
    cs["alignments3D/pose"] = cs_poses
    with open(path, "wb") as f:
        np.save(f, cs)
    return path


def test_read_relion_poses(star_path):
    poses = tod.read_relion_poses(star_path)
    np.testing.assert_allclose(poses, poses_from_angles(ROT, TILT, PSI), atol=1e-12)
    np.testing.assert_array_equal(tod.read_poses(star_path), poses)


def test_read_relion_single_block_without_psi(tmp_path):
    path = tmp_path / "relion30.star"
    starfile.write(pd.DataFrame({"rlnAngleRot": ROT, "rlnAngleTilt": TILT}), path)
    poses = tod.read_relion_poses(path)
    np.testing.assert_allclose(poses, poses_from_angles(ROT, TILT, 0.0), atol=1e-12)


def test_read_relion_missing_columns(tmp_path):
    path = tmp_path / "bad.star"
    starfile.write({"particles": pd.DataFrame({"rlnAngleRot": ROT})}, path)
    with pytest.raises(ValueError, match="rlnAngleTilt"):
        tod.read_relion_poses(path)


def test_read_cryosparc_poses(cs_path, cs_poses):
    poses = tod.read_cryosparc_poses(cs_path)
    np.testing.assert_allclose(
        poses, _cryosparc_pose_to_rotation_matrix(cs_poses), atol=1e-12
    )
    np.testing.assert_array_equal(tod.read_poses(cs_path), poses)


def test_read_poses_rejects_other_suffix(tmp_path):
    with pytest.raises(ValueError):
        tod.read_poses(tmp_path / "particles.txt")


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


def test_library_never_selects_a_backend():
    """Only the CLI may call matplotlib.use."""
    src = Path(tod.__file__).parent
    for module in src.glob("*.py"):
        if module.name == "_cli.py":
            continue
        for node in ast.walk(ast.parse(module.read_text())):
            if isinstance(node, ast.Attribute) and node.attr == "use":
                raise AssertionError(f"{module.name}:{node.lineno} calls .use")


@pytest.mark.parametrize("input_option", ["--star-file", "--cs-file"])
def test_cli(tmp_path, star_path, cs_path, input_option):
    output = tmp_path / "out.png"
    input_file = star_path if input_option == "--star-file" else cs_path
    result = CliRunner().invoke(
        app,
        [
            input_option,
            str(input_file),
            "--grid-resolution",
            "1",
            "--symmetry",
            "C2",
            "--colormap",
            "viridis",
            "--vmax",
            "5",
            "--image-size",
            "64",
            "-o",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.stat().st_size > 0
    plt.close("all")


def test_cli_needs_exactly_one_input(tmp_path, star_path, cs_path):
    args = ["--grid-resolution", "1", "-o", str(tmp_path / "out.png")]
    assert CliRunner().invoke(app, args).exit_code != 0
    both = [*args, "--star-file", str(star_path), "--cs-file", str(cs_path)]
    assert CliRunner().invoke(app, both).exit_code != 0
