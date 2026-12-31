# Style guide for the viz packages

Figures from the packages in `packages/viz/` should look like they belong together, and
should show at a glance whether something is wrong. The style is **light ink on a dark
surface, with colour only where it carries meaning**, so that micrographs and errors stand
out.

`ttviz-tilt-series-alignment` is the worked example: its `_style.py` holds the values
below.

## Principles

1. **Say the result first.** A summary figure opens with a title and one line of
   numbers: the overall quality and where it is worst.
2. **Never cover the evidence.** Mark a particle or bead with an open ring that leaves it
   visible. Put titles, scale bars and legends outside the image.
3. **Colour means something.** Cyan is the data. Coral is what to look at: errors and
   the tilts or particles picked out. Everything else is grey.
4. **Show everything, quietly.** Draw rejected or missing data in white or crossed
   out, and leave it out of the statistics; do not drop it without saying so.
5. **Use real units.** Å below 10 nm, nm above, ° for angles. Give a scale bar, not a
   magnification such as "x50".

## Colours

| Role | Colour | Use |
|---|---|---|
| Surface | `#0d1420` | the background |
| Ink | `#eaf0f8` | titles, scale bars |
| Secondary | `#8fa0b5` | all other text, zero lines |
| Hairline | `#223044` | grid lines and axes |
| Data, series 1 | `#1fa3cf` | the data |
| Highlight, series 2 | `#ee5f45` | errors, and what is picked out |
| Series 3 | `#9179ea` | |
| Series 4 | `#c4920f` | |
| Series 5 | `#e069b4` | |
| Series 6 | `#3fae6a` | |
| Error scale | `#1c3049` `#23527c` `#1fa3cf` `#f3d27a` `#ee5f45` | from good to bad |
| Tilt scale | `#35c6f4` `#6f8fe8` `#e9e4ee` `#f0915e` `#ff4f5e` | from negative to positive tilt |

- All figures are dark. Never invert the contrast of an image to match.
- **Several series** take the series colours in order. In this order, neighbours can be told
  apart with colour-vision deficiency. Never repeat colours: with more than six
  series, make several plots. Scattered points of different series can touch in any
  combination, so use only the first two there, or give each series its own marker.
- **Errors** use the error scale: blue is fine, yellow and coral stand out. End it at a
  fixed value, not at the maximum of the data, so that figures can be compared.
- **Magnitudes** (densities, resolution) use a perceptually uniform colormap, `viridis`
  by default. **Signed values** use a diverging one with a neutral middle at zero.
  Never use `jet` or another rainbow.
- **Micrographs and slices** are grey, with the contrast cut at the 0.5 and 99.5
  percentiles. Low-pass filter micrographs lightly (50 Å for tilt images), and let users
  turn that off.
- Text is ink or secondary, never the colour of a series.

## Type

- A plain sans-serif: the first installed of Inter, Helvetica Neue, Helvetica, Arial and
  Liberation Sans, else matplotlib's DejaVu Sans.
- Figure title 17 pt bold, panel title 10.5 pt bold, everything else about 9.5 pt.
- Titles are left-aligned, in sentence case. The unit follows the panel title in
  secondary grey, instead of a rotated axis label.
- Use a real minus sign (−60°, not -60°).

## Lines and axes

- Data lines are 2 pt. Grid lines are horizontal hairlines. No box, no tick marks.
- Marks over an image have a thin edge of the opposite brightness, to show on both light
  and dark areas.
- Ticks step by 1, 2, 2.5 or 5 times a power of ten; tilt angles by 20°.
- One y axis per panel. Stack panels that share an x axis instead of adding a second one.
- Panels about the same thing share a scale, such as the residuals in every image.

## Functions

- Take tensors or TeamTomo objects, return `(fig, ax)`, or `fig` for a whole page.
- Accept `ax` wherever the plot is a single panel, so that users can compose figures.
- Never call `savefig` or `show`, select a backend, or change the global `rcParams`: set
  the style in an `rc_context`.
- Leave the computation to a primitive, or a public function that returns the numbers.
- Check a new figure on real data, including a case that went wrong.
