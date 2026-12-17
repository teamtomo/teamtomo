"""Generate golden outputs with the reference TensorFlow easymode/Ais code.

This script is NOT part of the package. It runs the original easymode and Ais
code (GPL-3.0, used here only as an external reference, loaded at runtime from
source checkouts you provide) to produce outputs that the slow tests compare
against. It needs an environment with TensorFlow 2.18, tf-keras, scipy,
scikit-image and h5py.

Usage::

    TF_USE_LEGACY_KERAS=1 python -I make_goldens.py \
        --ais-src /path/to/Ais --easymode-src /path/to/easymode/src \
        --slab TS_026_slab.raw --weights /dir/with/weight/files --out goldens/ \
        --case ribosome_sv2-3d

The input is a (60, 928, 960) int16 slab of CZI cryoET data portal dataset
10000, run TS_026 (13.48 Å/px), stored as raw little-endian bytes.

Cases write ``<case>.npy`` (float32 probabilities) and ``<case>.json``
(parameters) to ``--out``, plus the input crop as ``input_<crop>.npy``.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import sys
import tarfile
import types
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

PIXEL_SPACING = 13.48
CROPS = {
    "c256": (slice(None), slice(300, 556), slice(300, 556)),
    "full": (slice(None), slice(None), slice(None)),
    # the region with the most membrane in this tomogram
    "c256_membrane": (slice(None), slice(432, 688), slice(128, 384)),
    "c128": (slice(None), slice(300, 428), slice(300, 428)),
}
CASES = {
    # name: (weight file, kind, crop, kwargs)
    "ribosome_sv2-3d": (
        "ribosome_sv2-3d.scnm",
        "ais",
        "c256",
        {"tta": 2, "tile": 256, "overlap": 32},
    ),
    "membrane_sv2-3d": (
        "membrane_sv2-3d.scnm",
        "ais",
        "c256_membrane",
        {"tta": 2, "tile": 256, "overlap": 32},
    ),
    "nucleus_sv2-2.5d": ("nucleus_sv2-2.5d.scnm", "ais", "full", {"tta": 2}),
    "ribosome_sv3-3d": (
        "ribosome_sv3-3d.h5",
        "easymode",
        "c256",
        {"tta": 2, "tile": [96, 192, 192], "overlap": 32},
    ),
    # whole pipeline in float64 (one tile): separates TF float32 GroupNorm
    # round-off from any pipeline difference
    "ribosome_sv3-3d_fp64": (
        "ribosome_sv3-3d.h5",
        "easymode",
        "c128",
        {"tta": 2, "tile": [160, 256, 256], "overlap": 32, "float64": True},
    ),
    "ribosome_sv3-3d_box_fp64": ("ribosome_sv3-3d.h5", "box64", None, {}),
}


def _extract(path: Path, names: set[str], namespace: dict) -> dict:
    """Exec selected top-level functions/assignments of a source file."""
    tree = ast.parse(path.read_text())
    keep = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in names for t in node.targets
        ):
            keep.append(node)
    module = ast.Module(body=keep, type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


def _static_methods(path: Path, cls: str, names: set[str]) -> type:
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in names]
    node.body, node.bases, node.keywords, node.decorator_list = body, [], [], []
    ns: dict = {"np": np}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    return ns[cls]


class _FakeMrc:
    """Stands in for mrcfile/zarrfile: serves an in-memory array."""

    data: np.ndarray
    apix: float

    def __init__(self, data: np.ndarray, apix: float):
        self.data, self.voxel_size = data, types.SimpleNamespace(x=apix, y=apix, z=apix)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fake_mrcfile(data: np.ndarray, apix: float) -> types.ModuleType:
    mod = types.ModuleType("zarrfile")
    mod.open = lambda *a, **k: _FakeMrc(data, apix)  # type: ignore[attr-defined]
    return mod


def run_ais(
    args, volume: np.ndarray, weights: Path, kw: dict
) -> tuple[np.ndarray, dict]:
    """Run an sv2 model with Ais's preprocessing and slab/2.5D inference."""
    import tf_keras
    from scipy.ndimage import zoom

    ais = Path(args.ais_src) / "Ais" / "core"
    ns: dict = {"np": np, "mrcfile": _fake_mrcfile(volume, PIXEL_SPACING)}
    _extract(
        ais / "normalization.py",
        {"global_stats", "NORM_GLOBAL_MAD", "NORM_GLOBAL_STD"},
        ns,
    )
    ns["SEModel"] = _static_methods(
        ais / "se_model.py", "SEModel", {"slab_stride", "reflect_z"}
    )
    _extract(
        ais / "cli_fn.py",
        {
            "scale_volume_xy",
            "_pad_volume",
            "_remove_padding",
            "_tile_starts",
            "_infer_slab",
            "_parse_input_for_slice",
            "_preprocess_tomo",
            "INFERENCE_TILE_3D",
            "INFERENCE_OVERLAP_PX_3D",
        },
        ns,
    )
    xdir = Path(args.out) / "_extract"
    xdir.mkdir(exist_ok=True)
    with tarfile.open(weights) as tar:
        h5m = next(m for m in tar.getmembers() if m.name.endswith("_weights.h5"))
        mm = next(m for m in tar.getmembers() if m.name.endswith("_metadata.json"))
        meta = json.loads(tar.extractfile(mm).read())
        h5_path = xdir / Path(h5m.name).name
        h5_path.write_bytes(tar.extractfile(h5m).read())
    model = tf_keras.models.load_model(str(h5_path), compile=False)
    model = tf_keras.Model(model.inputs, model.outputs)
    slab = len(model.output_shape) == 5
    depth = int(meta["model_depth"])

    prepared = ns["_preprocess_tomo"](
        "in-memory", float(meta["apix"]), meta["normalization"]
    )
    vol, padding = prepared["volume"], prepared["padding"]
    pt, pb, pl, pr = padding
    r, f = [0, 1, 2, 3, 0, 1, 2, 3], [0, 0, 0, 0, 1, 1, 1, 1]
    seg = np.zeros(
        (vol.shape[0], vol.shape[1] - pt - pb, vol.shape[2] - pl - pr), np.float32
    )
    for k in range(kw["tta"]):
        vi = np.rot90(vol, k=r[k], axes=(1, 2))
        if f[k]:
            vi = np.flip(vi, axis=2)
        if slab:
            si = ns["_infer_slab"](
                model,
                vi,
                depth,
                0,
                vi.shape[0],
                meta["z_jitter"] // 2,
                kw["tile"],
                kw["overlap"],
            )
        else:
            si = np.zeros_like(vi, dtype=np.float32)
            for j in range(vi.shape[0]):
                inp = ns["_parse_input_for_slice"](vi, j, depth, 2.5)[None]
                si[j] = np.squeeze(model(inp, training=False).numpy())
        if f[k]:
            si = np.flip(si, axis=2)
        si = np.rot90(si, k=-r[k], axes=(1, 2))
        seg += ns["_remove_padding"](si, padding)
    seg = np.clip(seg / kw["tta"], 0.0, 1.0)
    shape = prepared["original_shape"]
    seg = zoom(
        seg,
        (1.0, shape[1] / seg.shape[1], shape[2] / seg.shape[2]),
        order=1,
        prefilter=False,
    )
    return seg.astype(np.float32), {
        "metadata": {k: meta[k] for k in ("apix", "arch", "model_depth", "z_jitter")}
    }


def _load_sv3_tf(args, weights: Path, dtype: str = "float32"):
    import tensorflow as tf

    tf.keras.backend.set_floatx(dtype)
    stub = types.ModuleType("easymode.segmentation.losses")
    for n in (
        "combined_masked_bce_dice_loss",
        "masked_bce_loss",
        "masked_dice",
        "masked_dice_loss",
        "masked_precision",
        "masked_recall",
    ):
        setattr(stub, n, lambda *a, **k: tf.constant(0.0))
    for pkg in ("easymode", "easymode.segmentation", "easymode.segmentation.models"):
        sys.modules.setdefault(pkg, types.ModuleType(pkg))
    sys.modules["easymode.segmentation.losses"] = stub
    src = (
        Path(args.easymode_src)
        / "easymode"
        / "segmentation"
        / "models"
        / "unet_membrain_groupnorm.py"
    )
    spec = importlib.util.spec_from_file_location("gnmod", src)
    gnmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gnmod)
    model = gnmod.create()
    _ = model(tf.zeros((1, 32, 32, 32, 1), dtype=dtype))
    model.load_weights(str(weights))
    return model


def run_easymode(
    args, volume: np.ndarray, weights: Path, kw: dict
) -> tuple[np.ndarray, dict]:
    """Run an sv3 model with easymode's own ``segment_tomogram``."""
    em = Path(args.easymode_src) / "easymode"
    model = _load_sv3_tf(args, weights, "float64" if kw.get("float64") else "float32")
    sys.modules["zarrfile"] = _fake_mrcfile(volume, PIXEL_SPACING)
    sys.modules["psutil"] = types.ModuleType("psutil")
    dist = types.ModuleType("easymode.core.distribution")
    dist.get_model = dist.load_model = lambda *a, **k: None  # type: ignore[attr-defined]
    vols = types.ModuleType("easymode.core.volumes")
    for n in (
        "segmentation_format",
        "volume_ext",
        "is_volume",
        "remove_volume",
        "is_placeholder",
    ):
        setattr(vols, n, lambda *a, **k: None)
    vols.PLACEHOLDER_SHAPE = (1, 1, 1)  # type: ignore[attr-defined]
    sys.modules.setdefault("easymode.core", types.ModuleType("easymode.core"))
    sys.modules["easymode.core.distribution"] = dist
    sys.modules["easymode.core.volumes"] = vols
    for name, rel in (
        ("easymode.segmentation.normalization", "segmentation/normalization.py"),
        ("easymode_inference", "segmentation/inference.py"),
    ):
        spec = importlib.util.spec_from_file_location(name, em / rel)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    inference = sys.modules["easymode_inference"]
    seg, _ = inference.segment_tomogram(
        model,
        "in-memory",
        tta=kw["tta"],
        batch_size=1,
        model_apix=10.0,
        input_apix=None,
        model_apix_z=10.0,
        tile_size=tuple(kw["tile"]),
        overlap=kw["overlap"],
        normalization="global_mad",
    )
    return seg.astype(np.float32), {}


def run_box64(args, weights: Path) -> tuple[np.ndarray, dict]:
    """Run the sv3 network alone in float64 on a random box."""
    model = _load_sv3_tf(args, weights, "float64")
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 32, 64, 64, 1))
    np.save(Path(args.out) / "box64_input.npy", x)
    return model(x, training=False).numpy(), {"input": "box64_input.npy"}


def main() -> None:
    """Generate one golden case."""
    parser = argparse.ArgumentParser(description=__doc__)
    for a in ("--ais-src", "--easymode-src", "--slab", "--weights", "--out"):
        parser.add_argument(a, required=a != "--ais-src" and a != "--easymode-src")
    parser.add_argument("--case", choices=sorted(CASES), required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    filename, kind, crop, kw = CASES[args.case]
    weights = Path(args.weights) / filename
    if kind == "box64":
        seg, extra = run_box64(args, weights)
    else:
        slab = np.fromfile(args.slab, "<i2").reshape(60, 928, 960)
        volume = np.ascontiguousarray(slab[CROPS[crop]])
        np.save(out / f"input_{crop}.npy", volume)
        run = run_ais if kind == "ais" else run_easymode
        seg, extra = run(
            args,
            volume.astype(np.float32) if kind == "easymode" else volume,
            weights,
            kw,
        )
    np.save(out / f"{args.case}.npy", seg)
    info = {
        "case": args.case,
        "weights": filename,
        "kind": kind,
        "crop": crop,
        "pixel_spacing": PIXEL_SPACING,
        **kw,
        **extra,
    }
    (out / f"{args.case}.json").write_text(json.dumps(info, indent=2))
    print(
        args.case,
        seg.shape,
        float(seg.min()),
        float(seg.max()),
        float((seg > 0.5).mean()),
    )


if __name__ == "__main__":
    main()
