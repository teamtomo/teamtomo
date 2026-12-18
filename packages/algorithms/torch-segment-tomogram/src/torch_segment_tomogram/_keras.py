"""Read Keras 2 HDF5 weight files without TensorFlow.

Two containers are used by easymode:

- ``.scnm`` (Ais): a tar archive holding ``<title>_weights.h5``, a full Keras 2
  functional model (JSON config in the ``model_config`` attribute plus weights),
  and ``<title>_metadata.json``.
- ``.h5`` (easymode sv3): a weights-only Keras 2 file of a subclassed model.

Only tar members, a JSON attribute and numeric HDF5 datasets are read (with
``tarfile`` and ``h5py``); nothing is unpickled and no Keras code runs.
"""

from __future__ import annotations

import io
import json
import tarfile
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import torch

if TYPE_CHECKING:
    from pathlib import Path


@dataclass
class KerasLayer:
    """One layer of a Keras functional model config, with its weights."""

    class_name: str
    name: str
    config: dict[str, Any]
    inbound: list[str]
    weights: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class ScnmModel:
    """Contents of an Ais ``.scnm`` model file."""

    metadata: dict[str, Any]
    layers: list[KerasLayer]
    output_layer: str


def _decode(x: bytes | str) -> str:
    return x.decode() if isinstance(x, bytes) else x


def read_scnm(path: str | Path) -> ScnmModel:
    """Read the Keras config, weights and metadata from an Ais ``.scnm`` file.

    Parameters
    ----------
    path: str | Path
        Path to the ``.scnm`` file.

    Returns
    -------
    model: ScnmModel
        Metadata, layers (in config order, with weights) and output layer name.
    """
    with tarfile.open(path, "r") as tar:
        members = [m for m in tar.getmembers() if m.isfile()]
        meta_member = next(m for m in members if m.name.endswith("_metadata.json"))
        h5_member = next(m for m in members if m.name.endswith("_weights.h5"))
        metadata = json.loads(tar.extractfile(meta_member).read())  # type: ignore[union-attr]
        h5_bytes = tar.extractfile(h5_member).read()  # type: ignore[union-attr]

    with h5py.File(io.BytesIO(h5_bytes), "r") as f:
        config = json.loads(_decode(f.attrs["model_config"]))
        weight_groups = f["model_weights"]
        layers = []
        for layer in config["config"]["layers"]:
            name = layer["config"]["name"]
            inbound = (
                [n[0] for n in layer["inbound_nodes"][0]]
                if layer["inbound_nodes"]
                else []
            )
            weights = {}
            if name in weight_groups:
                group = weight_groups[name]
                for wname in group.attrs.get("weight_names", []):
                    wname = _decode(wname)
                    key = wname.split("/")[-1].split(":")[0]  # e.g. "kernel"
                    weights[key] = np.asarray(group[wname])
            layers.append(
                KerasLayer(layer["class_name"], name, layer["config"], inbound, weights)
            )
    output_layer = config["config"]["output_layers"][0][0]
    return ScnmModel(metadata=metadata, layers=layers, output_layer=output_layer)


def read_h5_weights(path: str | Path) -> dict[str, np.ndarray]:
    """Read every dataset of a weights-only Keras HDF5 file.

    Parameters
    ----------
    path: str | Path
        Path to the ``.h5`` file.

    Returns
    -------
    weights: dict[str, np.ndarray]
        Datasets keyed by their path inside the file.
    """
    weights: dict[str, np.ndarray] = {}

    def visit(name: str, obj: Any) -> None:
        if isinstance(obj, h5py.Dataset):
            weights[name] = np.asarray(obj)

    with h5py.File(path, "r") as f:
        f.visititems(visit)
    return weights


def conv_kernel(kernel: np.ndarray) -> torch.Tensor:
    """Convert a Keras conv kernel to torch layout.

    Keras stores ``(*k, C_in, C_out)`` for convolutions and ``(*k, C_out, C_in)``
    for transposed convolutions; torch wants ``(C_out, C_in, *k)`` and
    ``(C_in, C_out, *k)`` respectively. Both are the same axis move.
    """
    return torch.from_numpy(np.ascontiguousarray(np.moveaxis(kernel, [-1, -2], [0, 1])))
