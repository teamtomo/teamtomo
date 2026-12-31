import math

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from torch_cryo_image_models import TiltSeries
from torch_ctf import CTF
from torch_fourier_slice import project_3d_to_2d
from torch_grid_utils import coordinate_grid
from torch_so3 import uniform_grid_with_max_error

from ttts_membrane_template_matching import (
    MembraneTemplate,
    find_membrane_in_structure,
    match_membrane_template,
    membrane_orientation_limit,
    particles_to_star,
    template_from_map,
    template_from_structure,
)

DEVICES = ["cpu"]
if torch.backends.mps.is_available():
    DEVICES.append("mps")
elif torch.cuda.is_available():
    DEVICES.append("cuda")


def rotation(seed):
    return torch.tensor(Rotation.random(random_state=seed).as_matrix()).float()


def angle(a, b):
    """Degrees between lines along unit vectors."""
    return (a * b).sum(dim=-1).abs().clamp(max=1).acos().rad2deg()


def helix(n, start, up=1):
    """Alpha carbons `(n, 3)` in zyx Angstroms of a helix along z."""
    i = torch.arange(n)
    turn = torch.deg2rad(100.0 * i)
    zyx = torch.stack([up * 1.5 * i, 2.3 * turn.sin(), 2.3 * turn.cos()], dim=-1)
    return zyx + torch.tensor(start)


def membrane_protein():
    """Six hydrophobic helices across z = 0 and a polar domain above them."""
    ca, residues = [], []
    for k in range(6):
        up = (-1) ** k
        ca.append(helix(20, [-14.25 * up, 10.0 * (k % 3), 10.0 * (k // 3)], up))
        residues += ["LEU"] * 20
    for k in range(8):
        ca.append(helix(20, [25.0, 10.0 * (k % 4), 10.0 * (k // 4)]))
        residues += ["LYS", "LEU"] * 10
    return torch.cat(ca), residues


def as_atoms(zyx, residues):
    z, y, x = zyx.T.numpy()
    return pd.DataFrame(
        {"x": x, "y": y, "z": z, "atom": "CA", "residue": residues, "element": "C",
         "atomic_number": 6, "b_isotropic": 30.0, "occupancy": 1.0, "charge": 0}
    )  # fmt: skip


def test_finds_the_membrane_in_a_turned_structure():
    zyx, residues = membrane_protein()
    r, shift = rotation(3), torch.tensor([30.0, -80.0, 55.0])
    normal, centre = find_membrane_in_structure(as_atoms(zyx @ r.T + shift, residues))
    expected = r @ torch.tensor([1.0, 0.0, 0.0])
    assert normal @ expected > math.cos(math.radians(5))  # towards the domain
    assert abs((centre - shift) @ expected) < 2


def test_a_soluble_structure_has_no_membrane():
    atoms = as_atoms(helix(60, [0.0, 0.0, 0.0]), ["LYS", "LEU"] * 30)
    with pytest.raises(ValueError, match="no transmembrane helix"):
        find_membrane_in_structure(atoms)


def test_structure_template_has_the_membrane_at_its_centre():
    """Atoms end up where `source_poses` says they are."""
    zyx, residues = membrane_protein()
    r, shift = rotation(5), torch.tensor([30.0, -80.0, 55.0])
    atoms = zyx @ r.T + shift
    template = template_from_structure(
        as_atoms(atoms, residues), 4.0,
        normal=r @ torch.tensor([1.0, 0.0, 0.0]), centre=shift,
    )  # fmt: skip
    b = template.density.shape[-1]
    grid = (coordinate_grid((b,) * 3).float() - b // 2) * template.pixel_spacing
    mass = template.density[..., None]
    found = (grid * mass).sum(dim=(0, 1, 2)) / mass.sum()

    position, pose = torch.tensor([[7.0, 8.0, 9.0]]), rotation(6)[None]
    moved, turned = template.source_poses(position, pose)
    expected = atoms.mean(dim=0) @ turned[0].T + moved[0]
    assert torch.allclose(found @ pose[0].T + position[0], expected, atol=0.5)
    assert found[0] == pytest.approx(zyx[:, 0].mean().item(), abs=0.5)


def test_map_template_has_the_membrane_at_its_centre():
    centre, normal = torch.tensor([20.0, 24.0, 28.0]), rotation(1)[0]
    grid = coordinate_grid((48,) * 3).float()
    blob = centre + 10 * normal  # voxels
    density = torch.exp(-(grid - blob).square().sum(dim=-1) / 18)
    template = template_from_map(density, 2.0, 4.0, normal, 2 * centre, box=24)
    peak = (template.density == template.density.max()).nonzero()[0]
    assert peak.tolist() == [12 + 5, 12, 12]
    turned = template.rotation @ (2 * blob - template.centre)
    assert torch.allclose(turned, torch.tensor([20.0, 0.0, 0.0]), atol=1e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_limit_follows_a_spherical_membrane(device):
    pixel, radius = 10.0, 20.0
    zyx = coordinate_grid((56,) * 3, device=device).float() - 28
    probabilities = ((zyx.norm(dim=-1) - radius).abs() <= 2).float()
    probabilities[2:5, 2:5, 2:5] = 1  # too small to be a membrane
    limit = membrane_orientation_limit(probabilities, pixel, 30, max_offset=25)
    centred = limit.voxels - 28.0
    distance = centred.norm(dim=-1)
    assert ((distance - radius).abs() < 3.2).all()
    assert angle(limit.directions, F.normalize(centred)).max() < 4
    expected = 4 / 3 * math.pi * ((radius + 2.5) ** 3 - (radius - 2.5) ** 3)
    assert len(limit.voxels) == pytest.approx(expected, rel=0.1)


def relion_matrix(rot, tilt, psi):
    """RELION's `Euler_angles2matrix`: particle to tomogram, on xyz column vectors."""
    (ca, cb, cg), (sa, sb, sg) = (
        f(np.deg2rad([rot, tilt, psi])) for f in (np.cos, np.sin)
    )
    return np.array([
        [cg * cb * ca - sg * sa, cg * cb * sa + sg * ca, -cg * sb],
        [-sg * cb * ca - cg * sa, -sg * cb * sa + cg * ca, sg * sb],
        [sb * ca, sb * sa, cb],
    ])  # fmt: skip


def test_star_table_places_a_point_where_relion_does():
    rotations = torch.stack([rotation(i) for i in range(5)])
    positions = torch.randn(5, 3)
    table = particles_to_star(positions, rotations, torch.arange(5.0), "TS_01")
    point = torch.tensor([1.0, 2.0, 5.0])  # zyx in the particle
    ours = (rotations @ point + positions).flip(1).numpy()
    angles = table[["rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"]].to_numpy()
    centres = table[[f"rlnCenteredCoordinate{a}Angst" for a in "XYZ"]].to_numpy()
    relion = [relion_matrix(*a) @ point.flip(0).numpy() for a in angles] + centres
    assert np.allclose(ours, relion, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_finds_particles_on_a_membrane_but_not_beside_it(device):
    """Three particles: upright in the membrane, lying in it, and away from it."""
    torch.manual_seed(0)
    b, shape, size = 16, (48, 80, 80), 128
    zyx = coordinate_grid((b,) * 3).float() - b // 2
    blobs = torch.tensor([[0, 0, 0], [4, 0, 0], [4, 3, 0], [2, 0, 4.0]])
    density = sum(torch.exp(-(zyx - c).square().sum(-1) / 3) for c in blobs)
    template = MembraneTemplate(density, 10.0, torch.eye(3), torch.zeros(3))
    rotations = uniform_grid_with_max_error(25).float()
    height = rotations[:, 0, 0]  # of the template's normal, along the membrane's
    upright, lying = height.sub(0.9).abs().argmin(), height.abs().argmin()
    poses = rotations[torch.stack([upright, lying, upright])]
    voxels = torch.tensor([[2, -20, -20], [2, 15, 15], [-14, -15, 18]])

    n = 13
    in_focus = CTF(torch.zeros(n), 300.0, 0.0, 1.0, 0.0)  # -1 at every frequency
    tilt_series = TiltSeries(
        torch.linspace(-60, 60, n), 0.0, torch.zeros(n, 2), ctf=in_focus
    )
    volume_to_image = (tilt_series.projection_matrices @ tilt_series.tomo2stage)[
        :, :3, :3
    ]
    images = torch.zeros(n, size, size)
    big = F.pad(density, [8] * 6)
    yx = tilt_series.project_points(voxels.float()) + size // 2
    for i, pose in enumerate(poses):
        patches = project_3d_to_2d(
            big, volume_to_image @ pose, shifts_2d=yx[i] - yx[i].round()
        )
        for t, (y, x) in enumerate((yx[i].round().long() - 16).tolist()):
            images[t, y : y + 32, x : x + 32] -= patches[t]
    images += 0.2 * torch.randn_like(images)

    membrane = torch.zeros(shape)
    membrane[24:29] = 1  # its middle is 2 voxels above the centre
    # `images` are in pixels of 10 Angstroms
    tilt_series.to(device)
    matches = match_membrane_template(
        images.to(device), tilt_series, template, membrane, rotations, shape, 25,
        max_tilt=30, low_resolution=1e9, membrane_options={"min_area": 0},
    )  # fmt: skip
    positions, found, _ = matches.find_particles(min_distance=60, n=20)
    assert (positions[0].cpu() / 10 - voxels[0]).norm() <= 1
    assert torch.allclose(found[0].cpu(), poses[0])
    assert (found[:, 0, 0].abs() >= math.cos(math.radians(31))).all()
    assert (positions.cpu() / 10 - voxels[2]).norm(dim=1).min() > 6
    searched = matches.scores.isfinite().any(dim=2).any(dim=1).nonzero()
    assert searched.min() >= 23
    assert searched.max() <= 29
