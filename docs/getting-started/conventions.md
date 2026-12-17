# Conventions

TeamTomo packages share a small set of conventions. Knowing them up front avoids
the most common mistakes when passing data between packages.

## Array layout

Images are `(h, w)` tensors and volumes are `(d, h, w)` tensors, matching
`torch.fft` and NumPy indexing. Batches are expressed with leading dimensions,
`(..., h, w)` and `(..., d, h, w)`, and most functions accept any number of them.

## Coordinate order

Coordinates follow the array dimensions they index: `[y, x]` for images and
`[z, y, x]` for volumes. A point is stored in the last dimension, so `n` points in a
volume are a `(n, 3)` tensor of `zyx` coordinates. Shifts follow the same order:
`torch_fourier_shift.fourier_shift_image_2d` takes `(..., 2)` shifts in `h` and `w`.

Coordinates are in pixels (voxels) unless a parameter says otherwise, and the
centre of pixel `i` is at coordinate `i`.

## The centre of an image

The centre of a box of size `n` is pixel `n // 2` in each dimension; for a
`(64, 64)` image that is `[32, 32]`. This is where the DC component of a centred
(`fftshift`ed) Fourier transform lands, so rotations about the image centre and
Fourier-space operations agree. Use `torch_grid_utils.image_center` rather than
computing it by hand.

## Transformation matrices

Affine transforms are matrices that left-multiply homogeneous column vectors, so
in `A @ B @ x` the transform `B` is applied first. Like coordinates, their rows
and columns are ordered like the array axes: 4x4 matrices act on `[z, y, x, 1]`
and 3x3 matrices on `[y, x, 1]`, and rotation matrices are 3x3 (2x2) blocks
acting on `zyx` (`yx`) vectors. Every package that takes or returns matrices
uses this order; there is no `xyz` option.

`torch_affine_utils.transforms_3d` and `torch_affine_utils.transforms_2d` build
them. Their rotations are active and right-handed: `Rz` turns x towards y, `Ry`
turns z towards x and `Rx` turns y towards z, so a positive angle is
anticlockwise when viewed from the positive end of the axis, looking towards the
origin.

Most other libraries, scipy included, order matrices for `xyz` vectors. Reverse
both axes of such a matrix to get the same transform of `zyx` vectors,
`torch.flip(R_xyz, dims=(-2, -1))`, and reverse the vectors themselves with
`v.flip(-1)`.

## Rotations and Euler angles

A rotation matrix can be read as an **active** rotation, which rotates the object,
or as a **passive** one, which rotates the coordinate frame; the two are transposes
of each other. Functions that take rotation matrices say which they expect. In
`torch-fourier-slice`, for example, the real-space functions (`project_3d_to_2d`,
`backproject_2d_to_3d`) take the active rotation of the volume and the
Fourier-space functions (`extract_central_slices_rfft_3d`,
`insert_central_slices_rfft_3d`) take the passive one, so the same projection
needs `R` in one and `R.mT` in the other. See its
[rotation convention](../primitives/torch-fourier-slice/index.md#rotation-convention).

Where Euler angles are used, for example by `torch-so3`, they are intrinsic,
proper ZYZ Euler angles given in degrees in the order $(\phi, \theta, \psi)$.
They stand for the rotation matrix
$R = R_z(\phi)\,R_y(\theta)\,R_z(\psi)$, built from the right-handed rotations
of `torch_affine_utils.transforms_3d` above (scipy's
`Rotation.from_euler("ZYZ", (phi, theta, psi), degrees=True)`, with both axes
reversed). The sense of rotation (anticlockwise for positive angles) and whether
`R` is active or passive are separate questions: the angles fix the matrix, and
the function that consumes it says whether it rotates the object or the frame.

## CTF sign

Positive defocus is underfocus. CTFs from `torch-ctf` are `sin(chi)`, with the sign
chosen so that a projection of positive potential multiplied by the CTF at
underfocus gives a dark particle, as in a raw micrograph: with no phase shift the
CTF is `-amplitude_contrast` at zero frequency and its first extremum is -1.
Multiply images by -1 for white particles on a dark background. See the
[sign convention](../primitives/torch-ctf/index.md#sign-convention) of
`torch-ctf`.

## Fourier space

- **Frequencies are in cycles per pixel** (`fftfreq`), between -0.5 and 0.5, as
  returned by `torch.fft.fftfreq`. Parameters named `fftfreq_*` use these units.
  Convert to and from cycles per Å with
  `torch_grid_utils.fftfreq_to_spatial_frequency` and
  `torch_grid_utils.spatial_frequency_to_fftfreq`.
- **Each function documents its Fourier layout.** A function that takes or
  returns a Fourier-space array says whether it is a full DFT or an `rfft`, and
  whether it is `fftshift`ed (DC at the centre) or not (DC at index 0). Many
  that build Fourier-space arrays (filters, CTFs, frequency grids) take
  `rfft: bool` and `fftshift: bool` so the output matches the transform you will
  multiply it with; others work on one fixed layout. An `rfft` of an `(h, w)`
  image has shape `(h, w // 2 + 1)`; `torch_grid_utils.rfft_shape` computes it.
- **The real-space shape travels with a DFT.** Widths `2k` and `2k + 1` give
  the same number of rfft columns, so the real-space shape cannot be recovered
  from an rfft. Functions that need the frequencies of a DFT also take
  `image_shape` (or a more specific name such as `patch_shape`), and every
  inverse transform passes it: `torch.fft.irfftn(dft, s=image_shape)`.
  `torch_grid_utils.image_shape_from_dft_shape` checks that the two agree.
- **The centre is `n // 2` for either parity**, which is where `fftshift` puts
  DC. To transform an image centred at `n // 2`, `ifftshift` it before the
  forward transform and `fftshift` the result of the inverse transform. For odd
  `n` the two shifts differ by one pixel, so test Fourier code on both an even
  and an odd size. The
  [Fourier conventions](../developer/index.md#fourier-conventions) in the
  contributing guide list the rules TeamTomo code follows.
- **Physical units** are Å for lengths and pixel sizes, µm for defocus, mm for
  spherical aberration, kV for voltage and degrees for angles, unless a parameter
  says otherwise.
