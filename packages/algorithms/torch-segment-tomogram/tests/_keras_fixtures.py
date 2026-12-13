"""Write synthetic Keras-2-layout weight files from torch modules (for tests).

These mimic the on-disk layout of Ais ``.scnm`` and easymode sv3 ``.h5`` files
so that the loaders can be tested without downloading the real weights.
"""

from __future__ import annotations

import io
import json
import tarfile
from typing import TYPE_CHECKING

import h5py
import numpy as np
import torch

if TYPE_CHECKING:
    from pathlib import Path

    from torch_segment_tomogram._models import EzmUNet, UNetGroupNorm


def keras_kernel(weight: torch.Tensor) -> np.ndarray:
    """Torch conv weight -> Keras kernel layout (inverse of ``conv_kernel``)."""
    return np.ascontiguousarray(np.moveaxis(weight.detach().numpy(), [0, 1], [-1, -2]))


def write_scnm(model: EzmUNet, path: Path, metadata: dict) -> None:
    """Write ``model`` as an Ais ``.scnm`` (functional Keras config + weights)."""
    d = f"{model.ndim}D"
    counters: dict[str, int] = {}

    def name(prefix: str) -> str:
        i = counters.get(prefix, 0)
        counters[prefix] = i + 1
        return prefix if i == 0 else f"{prefix}_{i}"

    conv_prefix = f"conv{model.ndim}d"
    layers: list[dict] = []
    weights: dict[str, dict[str, np.ndarray]] = {}
    in_channels = model.encoder[0][0].conv.in_channels
    shape = [1, None, None, in_channels] if model.ndim == 2 else [1, None, None, 16, 1]
    layers.append(
        {
            "class_name": "InputLayer",
            "config": {"name": "input_1", "batch_input_shape": shape},
            "inbound_nodes": [],
        }
    )
    prev = "input_1"

    def add(
        cls: str, prefix: str, config: dict, inbound: list[str], w: dict | None = None
    ) -> str:
        n = name(prefix)
        layers.append(
            {
                "class_name": cls,
                "config": {"name": n, **config},
                "inbound_nodes": [[[i, 0, 0, {}] for i in inbound]],
            }
        )
        if w:
            weights[n] = w
        return n

    def conv_bn(layer, prev: str) -> str:
        c = layer.conv
        prev = add(
            f"Conv{d}",
            conv_prefix,
            {
                "filters": c.out_channels,
                "kernel_size": list(c.kernel_size),
                "strides": [1] * model.ndim,
                "padding": "same",
                "activation": "relu",
                "use_bias": True,
            },
            [prev],
            {"kernel": keras_kernel(c.weight), "bias": c.bias.detach().numpy()},
        )
        bn = layer.norm
        return add(
            "BatchNormalization",
            "batch_normalization",
            {"axis": [model.ndim + 1], "epsilon": 1e-3, "center": True, "scale": True},
            [prev],
            {
                "gamma": bn.weight.detach().numpy(),
                "beta": bn.bias.detach().numpy(),
                "moving_mean": bn.running_mean.numpy(),
                "moving_variance": bn.running_var.numpy(),
            },
        )

    skips = []
    for level, block in enumerate(model.encoder):
        if level > 0:
            size, padding = model.pools[level - 1]
            prev = add(
                f"MaxPooling{d}",
                f"max_pooling{model.ndim}d",
                {"pool_size": list(size), "strides": list(size), "padding": padding},
                [prev],
            )
        for layer in block:
            prev = conv_bn(layer, prev)
        skips.append(prev)
    skips.pop()
    prev = add("Dropout", "dropout", {"rate": 0.25}, [prev])
    for up, block in zip(model.upsample, model.decoder, strict=True):
        prev = add(
            f"Conv{d}Transpose",
            f"{conv_prefix}_transpose",
            {
                "filters": up.out_channels,
                "kernel_size": list(up.kernel_size),
                "strides": list(up.stride),
                "padding": "same",
                "activation": "linear",
                "use_bias": True,
            },
            [prev],
            {"kernel": keras_kernel(up.weight), "bias": up.bias.detach().numpy()},
        )
        prev = add("Concatenate", "concatenate", {"axis": -1}, [prev, skips.pop()])
        for layer in block:
            prev = conv_bn(layer, prev)
    o = model.output
    prev = add(
        f"Conv{d}",
        conv_prefix,
        {
            "filters": 1,
            "kernel_size": list(o.kernel_size),
            "strides": [1] * model.ndim,
            "padding": "valid",
            "activation": "sigmoid",
            "use_bias": True,
        },
        [prev],
        {"kernel": keras_kernel(o.weight), "bias": o.bias.detach().numpy()},
    )
    config = {
        "class_name": "Functional",
        "config": {"layers": layers, "output_layers": [[prev, 0, 0]]},
    }

    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as f:
        f.attrs["model_config"] = json.dumps(config)
        group = f.create_group("model_weights")
        for layer_name, w in weights.items():
            g = group.create_group(layer_name)
            names = [f"{layer_name}/{k}:0" for k in w]
            g.attrs["weight_names"] = [n.encode() for n in names]
            for n, v in zip(names, w.values(), strict=True):
                g.create_dataset(n, data=v)
    with tarfile.open(path, "w") as tar:
        for member, data in (
            ("model_weights.h5", buffer.getvalue()),
            ("model_metadata.json", json.dumps(metadata).encode()),
        ):
            info = tarfile.TarInfo(member)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def write_sv3_h5(model: UNetGroupNorm, path: Path) -> None:
    """Write ``model`` with the layer naming of easymode's sv3 ``.h5`` files.

    Keras numbers layers with global counters in creation order; the residual
    blocks create their shortcut conv/GroupNorm in ``build()``, i.e. after all
    other layers, so those get the largest numbers.
    """
    counters = {
        "conv3d": 0,
        "group_normalization": 0,
        "conv3d_transpose": 0,
        "res_block3d": 0,
    }
    deferred = []

    def name(prefix: str) -> str:
        i = counters[prefix]
        counters[prefix] = i + 1
        return prefix if i == 0 else f"{prefix}_{i}"

    datasets: dict[str, np.ndarray] = {}

    def gn(path: str, norm) -> None:
        datasets[f"{path}/gamma:0"] = norm.weight.detach().numpy()
        datasets[f"{path}/beta:0"] = norm.bias.detach().numpy()

    def block(top: str, b) -> None:
        rb = f"{top}/{name('res_block3d')}"
        datasets[f"{rb}/{name('conv3d')}/kernel:0"] = keras_kernel(b.conv1.weight)
        gn(f"{rb}/{name('group_normalization')}", b.norm1)
        datasets[f"{rb}/{name('conv3d')}/kernel:0"] = keras_kernel(b.conv2.weight)
        gn(f"{rb}/{name('group_normalization')}", b.norm2)
        if not isinstance(b.shortcut, torch.nn.Identity):
            deferred.append((rb, b.shortcut))

    for i, level in enumerate(model.encoder):
        top = f"encoder_{i}/u_net/encoder_{i}"
        if not isinstance(level.down, torch.nn.Identity):
            datasets[f"{top}/{name('conv3d')}/kernel:0"] = keras_kernel(
                level.down[0].weight
            )
            gn(f"{top}/{name('group_normalization')}", level.down[1])
        block(top, level.block)
    for i, level in enumerate(model.decoder):
        top = f"decoder_{i}/u_net/decoder_{i}"
        datasets[f"{top}/{name('conv3d_transpose')}/kernel:0"] = keras_kernel(
            level.up[0].weight
        )
        gn(f"{top}/{name('group_normalization')}", level.up[1])
        block(top, level.block)
    datasets["output/u_net/output/kernel:0"] = keras_kernel(model.output.weight)
    datasets["output/u_net/output/bias:0"] = model.output.bias.detach().numpy()
    for rb, shortcut in deferred:
        datasets[f"{rb}/{name('conv3d')}/kernel:0"] = keras_kernel(shortcut[0].weight)
        gn(f"{rb}/{name('group_normalization')}", shortcut[1])
    with h5py.File(path, "w") as f:
        f.create_group("top_level_model_weights")
        for k, v in datasets.items():
            f.create_dataset(k, data=v)
