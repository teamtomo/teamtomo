"""Fast tests: architectures and weight loading on synthetic Keras files."""

import numpy as np
import pytest
import torch
from _keras_fixtures import write_scnm, write_sv3_h5

from torch_segment_tomogram._inference import load_model_from_file
from torch_segment_tomogram._keras import read_h5_weights, read_scnm
from torch_segment_tomogram._models import (
    EzmUNet,
    UNetGroupNorm,
    ezm_2d,
    ezm_2d_centre,
    ezm_3d,
    load_ezm,
    load_unet_groupnorm,
    unet_groupnorm_state_dict,
)
from torch_segment_tomogram._registry import get_model_spec


def n_params(model):
    # Keras also counts BatchNorm moving statistics as (non-trainable) weights
    stats = sum(
        b.numel()
        for n, b in model.named_buffers()
        if n.endswith(("running_mean", "running_var"))
    )
    return sum(p.numel() for p in model.parameters()) + stats


def test_parameter_counts_match_easymode():
    # counts reported by Keras for the published models
    with torch.device("meta"):
        assert n_params(ezm_3d()) == 19_579_265
        assert n_params(ezm_2d()) == 43_643_329
        assert n_params(UNetGroupNorm()) == 128_897_505


def small_ezm_3d():
    return EzmUNet(
        3,
        1,
        (4, 8, 8, 8, 8),
        2,
        1,
        [((2, 2, 2), "same")] * 2 + [((2, 2, 1), "valid")] * 2,
    )


def small_ezm_2d():
    return EzmUNet(2, 16, (4, 8, 8, 8, 8), 3, 2, [((2, 2), "valid")] * 4)


def randomize_bn(model):
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 1.5)
            torch.nn.init.uniform_(m.weight, 0.5, 1.5)
            torch.nn.init.uniform_(m.bias, -0.5, 0.5)
    return model.eval()


@pytest.mark.parametrize(
    ("factory", "shape", "meta"),
    [
        (small_ezm_3d, (2, 1, 32, 48, 16), {"arch": "ezm-3d", "model_depth": 16}),
        (small_ezm_2d, (2, 16, 32, 48), {"arch": "ezm-2d", "model_depth": 16}),
    ],
)
def test_ezm_scnm_round_trip(tmp_path, factory, shape, meta):
    torch.manual_seed(0)
    reference = randomize_bn(factory())
    write_scnm(reference, tmp_path / "m.scnm", meta)
    scnm = read_scnm(tmp_path / "m.scnm")
    assert scnm.metadata == meta
    loaded = load_ezm(scnm, model=factory())
    x = torch.randn(shape)
    with torch.no_grad():
        expected = reference(x)
        assert expected.shape == (shape[0], 1, *shape[2:])
        torch.testing.assert_close(loaded(x), expected)


def test_ezm_rejects_wrong_architecture(tmp_path):
    write_scnm(
        small_ezm_2d(), tmp_path / "m.scnm", {"arch": "ezm-2d", "model_depth": 16}
    )
    with pytest.raises(ValueError, match="layer sequence mismatch"):
        load_ezm(read_scnm(tmp_path / "m.scnm"), model=small_ezm_3d())


def test_ezm_2d_centre_state_dict_round_trip(tmp_path):
    torch.manual_seed(0)
    model = randomize_bn(ezm_2d_centre())
    torch.save(model.state_dict(), tmp_path / "m.pt")
    spec = get_model_spec("flagellar_motor", "centre-2.5d")
    loaded = load_model_from_file(spec, tmp_path / "m.pt")
    assert not loaded.training
    x = torch.rand(1, 5, 32, 48)
    with torch.no_grad():
        torch.testing.assert_close(loaded(x), model(x))
    assert loaded(x).shape == (1, 1, 32, 48)


def test_unet_groupnorm_h5_round_trip(tmp_path):
    torch.manual_seed(0)
    filters = (8, 16, 16, 24)
    reference = UNetGroupNorm(filters).eval()
    for m in reference.modules():
        if isinstance(m, torch.nn.GroupNorm):
            torch.nn.init.uniform_(m.weight, 0.5, 1.5)
            torch.nn.init.uniform_(m.bias, -0.5, 0.5)
    write_sv3_h5(reference, tmp_path / "m.h5")
    loaded = UNetGroupNorm(filters).eval()
    loaded.load_state_dict(
        unet_groupnorm_state_dict(read_h5_weights(tmp_path / "m.h5")), strict=True
    )
    x = torch.randn(1, 1, 16, 24, 32)
    with torch.no_grad():
        torch.testing.assert_close(loaded(x), reference(x))


def test_unet_groupnorm_odd_sizes_use_tf_same_padding():
    # TF 'same' stride-2 convs pad (0, 1) on even sizes; output keeps input size
    model = UNetGroupNorm((8, 16, 16)).eval()
    with torch.no_grad():
        assert model(torch.randn(1, 1, 8, 12, 16)).shape == (1, 1, 8, 12, 16)


def test_load_unet_groupnorm_is_strict(tmp_path):
    write_sv3_h5(UNetGroupNorm((8, 16)), tmp_path / "m.h5")
    with pytest.raises(RuntimeError):  # missing levels for the full-size network
        load_unet_groupnorm(read_h5_weights(tmp_path / "m.h5"))


def test_conv_kernel_layout():
    from torch_segment_tomogram._keras import conv_kernel

    k = np.arange(3 * 3 * 3 * 2 * 5, dtype=np.float32).reshape(3, 3, 3, 2, 5)
    t = conv_kernel(k)
    assert t.shape == (5, 2, 3, 3, 3)
    assert t[4, 1, 0, 1, 2] == k[0, 1, 2, 1, 4]
