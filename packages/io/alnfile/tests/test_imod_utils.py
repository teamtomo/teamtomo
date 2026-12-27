import numpy as np

import alnfile


def test_translation_calculation(simple_df):
    """Test that translations are calculated correctly."""
    # Use second row (rot=45, tx=10, ty=5)
    df = simple_df.iloc[[1]]
    xf = alnfile.df_to_xf(df, yx=False)

    # With θ = -45° (from rot=45):
    # DX = A11*(-10) + A12*(-5) = cos(-45°)*(-10) + (-sin(-45°))*(-5)
    # DY = A21*(-10) + A22*(-5) = sin(-45°)*(-10) + cos(-45°)*(-5)
    sqrt2_inv = 1.0 / np.sqrt(2.0)
    expected_dx = sqrt2_inv * (-10) + sqrt2_inv * (-5)
    expected_dy = (-sqrt2_inv) * (-10) + sqrt2_inv * (-5)

    assert abs(xf[0, 0, 2] - expected_dx) < 1e-6  # DX
    assert abs(xf[0, 1, 2] - expected_dy) < 1e-6  # DY


def test_same_xf_as_aretomo(data_dir, file_no_local):
    """The .xf file was made with the code that writes them in AreTomo2.

    That is ``CSaveXF::mSaveForWarp``, compiled on its own and given the .aln file.
    """
    a11, a12, a21, a22, dx, dy = np.loadtxt(data_dir / "global_no_local.xf").T
    expected = np.stack([a11, a12, dx, a21, a22, dy], axis=-1).reshape(-1, 2, 3)
    xf = alnfile.df_to_xf(alnfile.read(file_no_local))
    # AreTomo writes 3 decimals for the matrix and 2 for the shifts
    np.testing.assert_allclose(xf[..., :2], expected[..., :2], atol=6e-4)
    np.testing.assert_allclose(xf[..., 2], expected[..., 2], atol=6e-3)


def test_yx_matrices_are_the_same_transform_of_yx_points(simple_df):
    """With ``yx=True`` the matrices map yx points as the xy ones map xy points."""
    point_xy = np.array([3.0, -7.0])
    xf_xy = alnfile.df_to_xf(simple_df, yx=False)
    xf_yx = alnfile.df_to_xf(simple_df, yx=True)
    out_xy = xf_xy[:, :, :2] @ point_xy + xf_xy[:, :, 2]
    out_yx = xf_yx[:, :, :2] @ point_xy[::-1] + xf_yx[:, :, 2]
    np.testing.assert_allclose(out_yx, out_xy[:, ::-1])
