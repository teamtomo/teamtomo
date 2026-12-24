# API reference

Everything below is importable from `torch_tilt_series` directly. The loaders are
also available as class methods, `TiltSeries.from_aretomo_output(...)`,
`TiltSeries.from_etomo_directory(...)` and `TiltSeries.from_warp_xml(...)`. They
need the optional IO dependencies:
`pip install torch-tilt-series[io]`.

## Loading

::: torch_tilt_series.io.from_aretomo_output
    options:
      show_root_heading: true
      heading_level: 3

::: torch_tilt_series.io.from_etomo_directory
    options:
      show_root_heading: true
      heading_level: 3

::: torch_tilt_series.io.from_warp_xml
    options:
      show_root_heading: true
      heading_level: 3

::: torch_tilt_series.io.load_tilt_series_images
    options:
      show_root_heading: true
      heading_level: 3

::: torch_tilt_series.provenance.loader_provenance
    options:
      show_root_heading: true
      heading_level: 3

## Tilt series

::: torch_tilt_series.tilt_series.TiltSeries
    options:
      show_root_heading: true
      heading_level: 3

## CTF

The conventions are in [CTF conventions](ctf_conventions.md).

::: torch_tilt_series.ctf.calculate_defocus_at_points

::: torch_tilt_series.ctf.calculate_defocus_gradient
    options:
      show_root_heading: true
      heading_level: 3

::: torch_tilt_series.ctf.calculate_ctf_at_points
    options:
      show_root_heading: true
      heading_level: 3

## Preprocessing

::: torch_tilt_series.preprocessing.preprocess_tilt_series_images
    options:
      show_root_heading: true
      heading_level: 3

::: torch_tilt_series.utils.normalize_on_central_crop
    options:
      show_root_heading: true
      heading_level: 3

::: torch_tilt_series.utils.subtract_plane
    options:
      show_root_heading: true
      heading_level: 3
