"""Load the networks and run them over tomograms."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import torch

from torch_segment_tomogram import _ais, _centre, _tiled
from torch_segment_tomogram._fetch import fetch_weights
from torch_segment_tomogram._keras import read_h5_weights, read_scnm
from torch_segment_tomogram._models import (
    ezm_2d_centre,
    load_ezm,
    load_unet_groupnorm,
)
from torch_segment_tomogram._registry import MODELS, ModelSpec

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from torch import nn


def resolve_device(device: str | torch.device | None) -> torch.device:
    """``None`` picks CUDA, then MPS, then CPU."""
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model_from_file(spec: ModelSpec, path: str | Path) -> nn.Module:
    """Build the torch network for ``spec`` from a local weight file.

    Parameters
    ----------
    spec: ModelSpec
        Registry entry of the network.
    path: str | Path
        Local ``.scnm``, ``.h5`` or (``ezm-2d-centre``) ``.pt`` weight file.

    Returns
    -------
    model: nn.Module
        Network in eval mode, on the CPU.
    """
    if spec.architecture == "unet-groupnorm":
        return load_unet_groupnorm(read_h5_weights(path))
    if spec.architecture == "ezm-2d-centre":
        centre = ezm_2d_centre()
        # a plain state dict; weights_only, so nothing else is unpickled
        centre.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return centre.eval()
    scnm = read_scnm(path)
    meta = scnm.metadata
    if (
        meta.get("arch") != spec.architecture
        or float(meta["apix"]) != spec.pixel_spacing
    ):
        raise ValueError(f"{path} does not match the registry entry for {spec.feature}")
    if int(meta["model_depth"]) != 16 or int(meta["z_jitter"]) not in (8, 16):
        raise ValueError(f"unexpected model depth / jitter in {path}: {meta}")
    return load_ezm(scnm)


@functools.lru_cache(maxsize=2)
def _cached_model(feature: str, variant: str, device: str) -> nn.Module:
    spec = MODELS[(feature, variant)]
    return load_model_from_file(spec, fetch_weights(spec)).to(device)


def load_model(spec: ModelSpec, device: str | torch.device | None = None) -> nn.Module:
    """Download (if needed) and build the network for ``spec``.

    Parameters
    ----------
    spec: ModelSpec
        Registry entry of the network.
    device: str | torch.device | None
        Device; ``None`` picks CUDA, then MPS, then CPU.

    Returns
    -------
    model: nn.Module
        The network in eval mode. The two most recently used are cached.
    """
    return _cached_model(spec.feature, spec.variant, str(resolve_device(device)))


@torch.no_grad()
def run_network(
    spec: ModelSpec,
    tomogram: torch.Tensor,
    pixel_spacing: float,
    *,
    tta: int = 2,
    tile_size: int | Sequence[int] | None = None,
    tile_overlap: int | None = None,
    batch_size: int = 1,
    device: str | torch.device | None = None,
    model: nn.Module | None = None,
    z_spacing: float | None = None,
) -> torch.Tensor:
    """Run one network over a tomogram, returning per-voxel probabilities.

    sv2 networks run with Ais's scheme (XY resampling, slab or 2.5D
    inference), sv3 networks with easymode's 3D tiled scheme and the
    membrane-complex networks on Z slabs; see the module docstrings of
    ``_ais``, ``_tiled`` and ``_centre``.

    Parameters
    ----------
    spec: ModelSpec
        Registry entry of the network.
    tomogram: torch.Tensor
        ``(d, h, w)`` tomogram.
    pixel_spacing: float
        Isotropic pixel spacing of the tomogram in Å.
    tta: int
        Test-time augmentation passes (easymode's default is 2).
    tile_size: int | Sequence[int] | None
        Tile size: an XY size for sv2 slab models (default 512) or a
        ``(d, h, w)`` size for sv3 models (default ``(160, 256, 256)``, or
        ``(96, 192, 192)`` on MPS).
        Ignored by 2.5D models. Smaller tiles need less memory.
    tile_overlap: int | None
        Discarded border of each tile (default 64 for sv2, 32 for sv3).
    batch_size: int
        Tiles (or slices, for 2.5D models) per network call.
    device: str | torch.device | None
        Device to run on; ``None`` picks CUDA, then MPS, then CPU.
    model: nn.Module | None
        Use this network instead of downloading the registered one.
    z_spacing: float | None
        Resample sv2 inputs whose slices are further apart than this, in Å;
        ``None`` keeps z, as Ais does. Ignored by sv3 networks, which resample all
        three axes, and by the membrane-complex networks, which cut their own slabs.

    Returns
    -------
    probabilities: torch.Tensor
        ``(d, h, w)`` float32 probabilities in [0, 1], on the input's device.
    """
    if tomogram.ndim != 3:
        raise ValueError(
            f"expected a (d, h, w) tomogram, got shape {tuple(tomogram.shape)}"
        )
    run_device = resolve_device(device)
    if model is None:
        model = load_model(spec, run_device)
    else:
        model = model.to(run_device).eval()
    network: Callable[[torch.Tensor], torch.Tensor] = model
    if run_device.type == "mps":
        network = _synchronized(model)

    if spec.pipeline == "centre":
        # slabs are cut where the tomogram is; only tiles move to the device
        result = _centre.predict_centres(
            network,
            tomogram,
            pixel_spacing,
            spec.pixel_spacing,
            tta=tta,
            batch_size=batch_size,
            device=run_device,
        )
    elif spec.pipeline == "tiled-3d":
        if tile_size is None:
            tile_size = (
                _tiled.MPS_DEFAULT_TILE_SIZE
                if run_device.type == "mps"
                else _tiled.DEFAULT_TILE_SIZE
            )
        tile = tile_size
        if isinstance(tile, int):
            tile = (tile, tile, tile)
        result = _tiled.predict_tiled(
            network,
            tomogram.to(run_device),
            pixel_spacing,
            spec.pixel_spacing,
            tta=tta,
            tile_size=tile,
            tile_overlap=_tiled.DEFAULT_TILE_OVERLAP
            if tile_overlap is None
            else tile_overlap,
            batch_size=batch_size,
        )
    else:
        if tile_size is not None and not isinstance(tile_size, int):
            raise ValueError("sv2 models take a single XY tile size")
        result = _ais.predict_ais(
            network,
            tomogram.to(run_device),
            pixel_spacing,
            spec.pixel_spacing,
            slab=spec.pipeline == "slab",
            tta=tta,
            tile_size=_ais.DEFAULT_TILE_SIZE if tile_size is None else tile_size,
            tile_overlap=_ais.DEFAULT_TILE_OVERLAP
            if tile_overlap is None
            else tile_overlap,
            batch_size=batch_size,
            z_spacing=z_spacing,
        )
    result = result.to(tomogram.device)
    _release_cached_memory(run_device)
    return result


def _synchronized(
    model: Callable[[torch.Tensor], torch.Tensor],
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Wait for the GPU after each call.

    Without this, the tile loops queue MPS work faster than it runs and the
    pending temporaries reach the Metal memory limit (seen on a 24 GB M4 Pro at
    every tile size).
    """

    def run(x: torch.Tensor) -> torch.Tensor:
        y = model(x)
        torch.mps.synchronize()
        return y

    return run


def _release_cached_memory(device: torch.device) -> None:
    """Return the allocator's cached blocks; 3D activations are large."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()
