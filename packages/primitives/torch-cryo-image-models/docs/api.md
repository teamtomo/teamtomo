# API reference

Everything below is importable from `torch_cryo_image_models` directly. The loaders
are also available as class methods, `TiltSeries.from_aretomo_output(...)`,
`TiltSeries.from_etomo_directory(...)` and `TiltSeries.from_warp_xml(...)`. They need
the optional IO dependencies: `pip install torch-cryo-image-models[io]`.

## Exposures

::: torch_cryo_image_models.exposure.Exposure
    options:
      show_root_heading: true
      heading_level: 3

## Detector corrections

::: torch_cryo_image_models.detector.orient_reference
    options:
      show_root_heading: true
      heading_level: 3

::: torch_cryo_image_models.detector.orientation_from_motioncor
    options:
      show_root_heading: true
      heading_level: 3

::: torch_cryo_image_models.detector.find_reference_orientation
    options:
      show_root_heading: true
      heading_level: 3

::: torch_cryo_image_models.detector.subtract_dark
    options:
      show_root_heading: true
      heading_level: 3

::: torch_cryo_image_models.detector.apply_gain
    options:
      show_root_heading: true
      heading_level: 3

::: torch_cryo_image_models.detector.correct_defects
    options:
      show_root_heading: true
      heading_level: 3

::: torch_cryo_image_models.detector.find_hot_pixels
    options:
      show_root_heading: true
      heading_level: 3

::: torch_cryo_image_models.detector.remove_hot_pixels
    options:
      show_root_heading: true
      heading_level: 3

## Loading tilt series

::: torch_cryo_image_models.io.from_aretomo_output
    options:
      show_root_heading: true
      heading_level: 3

::: torch_cryo_image_models.io.from_etomo_directory
    options:
      show_root_heading: true
      heading_level: 3

::: torch_cryo_image_models.io.from_warp_xml
    options:
      show_root_heading: true
      heading_level: 3

::: torch_cryo_image_models.io.load_tilt_series_images
    options:
      show_root_heading: true
      heading_level: 3

::: torch_cryo_image_models.provenance.loader_provenance
    options:
      show_root_heading: true
      heading_level: 3

## Tilt series

::: torch_cryo_image_models.tilt_series.TiltSeries
    options:
      show_root_heading: true
      heading_level: 3

## CTF

The conventions are in [CTF conventions](ctf_conventions.md).

::: torch_cryo_image_models.ctf.calculate_defocus_at_points
    options:
      show_root_heading: true
      heading_level: 3

::: torch_cryo_image_models.ctf.calculate_defocus_gradient
    options:
      show_root_heading: true
      heading_level: 3

::: torch_cryo_image_models.ctf.calculate_ctf_at_points
    options:
      show_root_heading: true
      heading_level: 3

## Preprocessing

::: torch_cryo_image_models.preprocessing.preprocess_tilt_series_images
    options:
      show_root_heading: true
      heading_level: 3

::: torch_cryo_image_models.utils.normalize_on_central_crop
    options:
      show_root_heading: true
      heading_level: 3

::: torch_cryo_image_models.utils.subtract_plane
    options:
      show_root_heading: true
      heading_level: 3

## Movement of the tilt images

::: torch_cryo_image_models.movement_grid.MovementGrid
    options:
      show_root_heading: true
      heading_level: 3
