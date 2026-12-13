"""The public API: plot_orientation_distribution."""

import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import torch
from matplotlib import pyplot as plt
from scipy.spatial.transform import Rotation

import teamtomo_orientation_distribution as tod
from teamtomo_orientation_distribution import plot_orientation_distribution


@pytest.fixture
def poses():
    return Rotation.random(5000, random_state=0).as_matrix()[..., ::-1, ::-1]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_public_api_is_one_function():
    assert tod.__all__ == ["__version__", "plot_orientation_distribution"]


def test_readme_example(poses, tmp_path):
    fig, ax = plot_orientation_distribution(poses, resolution=2, symmetry="D7")
    fig.savefig(tmp_path / "orientation_distribution.png", dpi=50)
    assert (tmp_path / "orientation_distribution.png").stat().st_size > 0
    assert ax.name == "polar"
    assert ax.get_figure() is fig


def test_density_mesh_and_axes(poses):
    fig, ax = plot_orientation_distribution(
        poses, resolution=1, colormap="cividis", vmax=2.0, colorbar=True
    )
    [mesh] = ax.collections
    assert mesh.get_clim() == (0.0, 2.0)
    # uniform poses: density relative to uniform is ~1
    assert abs(np.mean(mesh.get_array()) - 1) < 0.1
    assert ax.get_rmax() == 90
    assert [t.get_text() for t in ax.get_yticklabels()] == ["30°", "60°", "90°"]
    assert len(fig.axes) == 2  # polar axes + colorbar


def test_vmax_defaults_to_data_max(poses):
    _, ax = plot_orientation_distribution(poses, resolution=1)
    [mesh] = ax.collections
    assert mesh.get_clim() == (0.0, float(np.max(mesh.get_array())))


def test_accepts_tensors_and_matches_numpy(poses):
    _, ax_np = plot_orientation_distribution(poses, resolution=1, symmetry="C3")
    tensor = torch.from_numpy(np.ascontiguousarray(poses)).float()
    _, ax_t = plot_orientation_distribution(tensor, resolution=1, symmetry="C3")
    np.testing.assert_allclose(
        ax_np.collections[0].get_array(), ax_t.collections[0].get_array()
    )


def test_bare_icosahedral_symbol_is_rejected(poses):
    """torch_so3 makes the icosahedral setting explicit: I1-I4, not I."""
    with pytest.raises(ValueError, match="ambiguous"):
        plot_orientation_distribution(poses, symmetry="I")
    plot_orientation_distribution(poses, resolution=0, symmetry="I2")


def test_display_only_imports():
    """Processing lives in torch_so3: the package imports no h3, scipy or cmap."""
    src = Path(tod.__file__).parent
    for module in src.glob("*.py"):
        for node in ast.walk(ast.parse(module.read_text())):
            if isinstance(node, ast.Import | ast.ImportFrom):
                names = (
                    [a.name for a in node.names]
                    if isinstance(node, ast.Import)
                    else [node.module or ""]
                )
                for name in names:
                    assert name.split(".")[0] not in {"h3", "scipy", "cmap"}, name


def test_draws_into_existing_polar_axes(poses):
    fig, polar = plt.subplots(subplot_kw={"projection": "polar"})
    fig_out, ax_out = plot_orientation_distribution(poses, resolution=0, ax=polar)
    assert fig_out is fig
    assert ax_out is polar


def test_replaces_cartesian_axes_in_place(poses):
    """Side by side in one figure: non-polar axes are swapped for polar ones."""
    fig, (left, right) = plt.subplots(1, 2)
    _, ax_left = plot_orientation_distribution(poses, resolution=0, ax=left)
    fig_out, ax_right = plot_orientation_distribution(
        poses, resolution=0, symmetry="C2", ax=right
    )
    assert fig_out is fig
    assert ax_left.name == ax_right.name == "polar"
    assert left not in fig.axes and right not in fig.axes
    assert ax_left.get_subplotspec().colspan == range(0, 1)
    assert ax_right.get_subplotspec().colspan == range(1, 2)


def test_matplotlib_colormap_and_no_fold(poses):
    _, ax = plot_orientation_distribution(
        poses, resolution=0, colormap=plt.get_cmap("magma"), fold_antipodal=False
    )
    assert ax.collections[0].get_cmap().name == "magma"


def test_does_not_save(poses, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plot_orientation_distribution(poses, resolution=0)
    assert list(tmp_path.iterdir()) == []


def test_library_never_selects_a_backend():
    """The caller chooses the matplotlib backend, never the library."""
    src = Path(tod.__file__).parent
    for module in src.glob("*.py"):
        for node in ast.walk(ast.parse(module.read_text())):
            if isinstance(node, ast.Attribute) and node.attr == "use":
                raise AssertionError(f"{module.name}:{node.lineno} calls .use")
