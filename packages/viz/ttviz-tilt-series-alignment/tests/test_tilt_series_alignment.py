import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import torch
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection, PathCollection
from matplotlib.colors import to_rgb
from matplotlib.text import Text
from torch_cryo_image_models import TiltSeries
from torch_tsa_fit_to_tracks import fit_tilt_series

from ttviz_tilt_series_alignment import (
    alignment_shifts,
    plot_alignment,
    plot_alignment_comparison,
    plot_alignment_shifts,
    plot_point_paths,
    plot_point_residuals,
    plot_tilt_residuals,
    plot_tracked_points,
    residuals_on_tracks,
    rms_per_tilt,
)

TILT_ANGLES = torch.arange(-60.0, 61.0, 6.0)
N_TILTS = len(TILT_ANGLES)
BAD_TILT = 2


def make_series(shifts=None, axis=85.0, **kwargs):
    return TiltSeries(
        tilt_angles=TILT_ANGLES,
        tilt_axis_angle=torch.tensor(axis),
        sample_translations=torch.zeros(N_TILTS, 2) if shifts is None else shifts,
        pixel_spacing=10.0,
        **kwargs,
    )


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def result():
    """A fit to noisy tracks where half the points are mistracked in one tilt."""
    generator = torch.Generator().manual_seed(0)
    points = (torch.rand(12, 3, generator=generator) - 0.5) * 1000
    tracks = make_series().project_points(points)
    tracks += torch.randn(tracks.shape, generator=generator)
    tracks[:6, BAD_TILT] += 60 * torch.randn(6, 2, generator=generator)
    tracks[0, 5] = torch.nan
    return fit_tilt_series(make_series(), tracks, robust=False)


@pytest.fixture
def images():
    return torch.randn(N_TILTS, 120, 130, generator=torch.Generator().manual_seed(1))


class TestAlignmentShifts:
    @pytest.mark.parametrize("axis", [0.0, 85.0, 175.6])
    @pytest.mark.parametrize("scale", [1.0, 1.02])
    def test_directions_follow_the_tilt_axis(self, axis, scale):
        """A stage point on the tilt axis moves along it by the same amount."""
        series = make_series(axis=axis)
        on_axis = series.project_points(torch.tensor([[0.0, 100.0, 0.0]]))[0]
        shifts = alignment_shifts(make_series(on_axis, axis=axis, scales=scale))
        expected = torch.tensor([100.0, 0.0]).double().expand(N_TILTS, 2)
        torch.testing.assert_close(shifts, expected, atol=1e-3, rtol=0)

    def test_moving_the_tomogram_is_not_a_difference(self):
        shifts = torch.randn(N_TILTS, 2, generator=torch.Generator().manual_seed(0))
        reference = make_series(shifts)
        moved = make_series(shifts)
        moved.stage2tomo[:3, 3] = torch.tensor([300.0, -120.0, 80.0])
        assert alignment_shifts(moved).abs().max() > 50
        assert alignment_shifts(moved, reference).abs().max() < 1e-2

    @pytest.mark.parametrize(
        ("direction", "remains"), [("along", False), ("across", True)]
    )
    def test_a_constant_shift_matters_only_across_the_axis(self, direction, remains):
        """Along the axis it moves the tomogram; across, it misplaces the axis."""
        shift = {"along": [100.0, 0.0], "across": [0.0, 100.0]}[direction]
        shifted = make_series(torch.tensor(shift).expand(N_TILTS, 2), axis=0.0)
        difference = alignment_shifts(shifted, make_series(axis=0.0))
        assert (difference.abs().max() > 10) == remains

    def test_an_error_in_one_tilt_remains(self):
        shifts = torch.zeros(N_TILTS, 2)
        shifts[BAD_TILT] = 40.0
        lengths = alignment_shifts(make_series(shifts), make_series()).norm(dim=-1)
        assert lengths.argmax() == BAD_TILT
        assert lengths[BAD_TILT] > 40
        assert lengths.sort().values[-2] < 20

    def test_different_tilts_are_rejected(self):
        other = TiltSeries(TILT_ANGLES[1:], torch.tensor(85.0), torch.zeros(20, 2))
        with pytest.raises(ValueError, match=r"21 tilts .* 20"):
            alignment_shifts(make_series(), other)


class TestPlotAlignmentShifts:
    def test_draws_shifts_by_tilt_angle(self):
        order = torch.randperm(N_TILTS, generator=torch.Generator().manual_seed(0))
        shifts = torch.randn(N_TILTS, 2)
        series = make_series(shifts[order])
        series.tilt_angles = TILT_ANGLES[order]
        _, (across, along) = plot_alignment_shifts(series)
        expected = alignment_shifts(make_series(shifts))
        for ax, column in ((along, 0), (across, 1)):
            [line] = ax.lines
            np.testing.assert_allclose(line.get_xdata(), TILT_ANGLES)
            np.testing.assert_allclose(line.get_ydata(), expected[:, column], atol=1e-4)
        assert across.get_legend() is None

    def test_names_several_alignments(self):
        fig, axes = plt.subplots(1, 2)
        named = {"a": make_series(), "b": make_series(torch.eye(N_TILTS, 2) * 50)}
        fig_out, (across, _) = plot_alignment_shifts(named, make_series(), axes=axes)
        assert fig_out is fig
        assert across is axes[0]
        labels = [t.get_text() for t in across.get_legend().get_texts()]
        rms = alignment_shifts(named["b"], make_series()).square().sum(1).mean().sqrt()
        assert labels == ["a  0.0 Å", f"b  {rms:.1f} Å"]

    def test_more_alignments_than_colours_are_rejected(self):
        with pytest.raises(ValueError, match="at most 6"):
            plot_alignment_shifts({str(i): make_series() for i in range(7)})


def test_plots_leave_the_global_style_alone(result):
    before = dict(matplotlib.rcParams)
    plot_alignment(result)
    assert dict(matplotlib.rcParams) == before


class TestBackground:
    def test_text_contrasts_with_it(self, result, images):
        fig = plot_alignment(result, images)
        fig.canvas.draw()
        assert np.mean(to_rgb(fig.get_facecolor())) < 0.2
        # tick labels of the images exist but are switched off
        hidden = {
            t
            for ax in fig.axes
            if ax.images
            for a in (ax.xaxis, ax.yaxis)
            for t in a.findobj(Text)
        }
        texts = [t for t in fig.findobj(Text) if t.get_text() and t not in hidden]
        for text in texts:
            assert np.mean(to_rgb(text.get_color())) > 0.5, text

    def test_figure_of_given_axes_gets_the_background(self, result):
        fig, ax = plt.subplots()
        plot_tilt_residuals(result.residuals_yx, TILT_ANGLES, ax=ax)
        assert np.mean(to_rgb(fig.get_facecolor())) < 0.5


def test_rms_per_tilt():
    residuals = torch.tensor([[[3.0, 4.0], [0.0, 1.0]], [[0.0, 0.0], [6.0, 8.0]]])
    residuals = torch.cat([residuals, torch.full((1, 2, 2), torch.nan)])
    weights = torch.tensor([[1.0, 0.5], [1.0, 0.0], [0.0, 0.0]])
    torch.testing.assert_close(
        rms_per_tilt(residuals), torch.tensor([12.5, 50.5]).sqrt()
    )
    torch.testing.assert_close(
        rms_per_tilt(residuals, weights), torch.tensor([12.5, 1.0]).sqrt()
    )


class TestResidualPlots:
    @pytest.fixture
    def shuffled(self, result):
        """The fit with its tilts out of order, and one tilt rejected for 6 points."""
        order = torch.randperm(N_TILTS, generator=torch.Generator().manual_seed(0))
        weights = result.weights.clone()
        weights[:6, BAD_TILT] = 0
        return result.residuals_yx[:, order], TILT_ANGLES[order], weights[:, order]

    def test_bars_are_the_rms_of_their_tilt(self, result, shuffled):
        fig, ax = plt.subplots()
        fig_out, ax_out = plot_tilt_residuals(*shuffled, ax=ax)
        assert fig_out is fig
        assert ax_out is ax
        centres = [bar.get_x() + bar.get_width() / 2 for bar in ax.patches]
        np.testing.assert_allclose(centres, TILT_ANGLES, atol=1e-5)
        weights = result.weights.clone()
        weights[:6, BAD_TILT] = 0
        np.testing.assert_allclose(
            [bar.get_height() for bar in ax.patches],
            rms_per_tilt(result.residuals_yx, weights),
            rtol=1e-5,
        )

    def test_map_is_sorted_by_tilt_and_by_residual(self, result, shuffled):
        residuals, angles, _ = shuffled
        _, ax = plot_point_residuals(residuals, angles)
        lengths = result.residuals_yx.norm(dim=-1)
        expected = lengths[lengths.nanmean(dim=1).argsort()]
        cells = ax.collections[0].get_array()
        np.testing.assert_allclose(cells.filled(np.nan), expected, rtol=1e-5)
        assert ax.get_ylim()[0] > ax.get_ylim()[1]  # the last row at the bottom

    def test_crosses_lie_on_the_rejected_cells(self, shuffled):
        residuals, angles, weights = shuffled
        _, ax = plot_point_residuals(residuals, angles, weights)
        [crosses] = (c for c in ax.collections if isinstance(c, PathCollection))
        rows = residuals.norm(dim=-1).nanmean(dim=1).argsort().argsort()[:6]
        expected = {(float(TILT_ANGLES[BAD_TILT]), float(row)) for row in rows}
        assert {tuple(xy) for xy in crosses.get_offsets().tolist()} == expected

    def test_many_points_are_drawn_without_crosses(self):
        residuals = torch.ones(50, N_TILTS, 2)
        weights = torch.ones(50, N_TILTS)
        weights[0, 0] = 0
        _, ax = plot_point_residuals(residuals, TILT_ANGLES, weights)
        assert not any(isinstance(c, PathCollection) for c in ax.collections)
        assert any("rejected" in text.get_text() for text in ax.texts)

    def test_a_point_that_was_never_observed(self, result):
        residuals = result.residuals_yx.clone()
        residuals[3] = torch.nan
        fig, _ = plot_point_residuals(residuals, TILT_ANGLES)
        fig.canvas.draw()

    def test_a_single_tilt(self):
        residuals = torch.ones(3, 1, 2)
        plot_tilt_residuals(residuals, torch.zeros(1))
        fig, _ = plot_point_residuals(residuals, torch.zeros(1))
        fig.canvas.draw()


class TestPlotPointPaths:
    def test_shifts_of_the_tilts_do_not_show(self, images):
        """Paths only depend on the points, not on the shift of each tilt."""
        points = torch.tensor([[100.0, 200.0, -300.0], [0.0, -100.0, 50.0]])
        segments = []
        for shifts in (torch.zeros(N_TILTS, 2), 50 * torch.randn(N_TILTS, 2)):
            shifts[N_TILTS // 2] = 0
            series = make_series(shifts)
            fit = fit_tilt_series(series, series.project_points(points), robust=False)
            _, ax = plot_point_paths(fit, images[N_TILTS // 2])
            [lines] = (c for c in ax.collections if isinstance(c, LineCollection))
            segments.append(np.stack(lines.get_segments()))
        assert segments[0].shape == (2 * (N_TILTS - 1), 2, 2)
        np.testing.assert_allclose(segments[0], segments[1], atol=0.5)

    def test_colours_follow_the_tilt_angle(self, result, images):
        _, ax = plot_point_paths(result, images[N_TILTS // 2])
        [lines] = (c for c in ax.collections if isinstance(c, LineCollection))
        middles = (TILT_ANGLES[1:] + TILT_ANGLES[:-1]) / 2
        np.testing.assert_allclose(lines.get_array()[-(N_TILTS - 1) :], middles)
        assert lines.norm(0.0) == 0.5


class TestResidualsOnTracks:
    def test_only_an_error_of_the_alignment_counts(self):
        points = torch.randn(8, 3, generator=torch.Generator().manual_seed(0)) * 300
        tracks = make_series().project_points(points)
        tracks[0, 3] = torch.nan
        assert residuals_on_tracks(make_series(), tracks).nan_to_num().abs().max() < 0.1

        shifts = torch.zeros(N_TILTS, 2)
        shifts[BAD_TILT] = 40.0
        rms = rms_per_tilt(residuals_on_tracks(make_series(shifts), tracks))
        assert rms.argmax() == BAD_TILT
        assert rms[BAD_TILT] > 40

    def test_local_shifts_count(self):
        points = torch.randn(8, 3, generator=torch.Generator().manual_seed(0)) * 300
        tracks = make_series().project_points(points)
        warped = make_series(local_shifts_2d=lambda yx: 1e-4 * yx**2)
        assert residuals_on_tracks(warped, tracks).abs().max() > 1

    def test_unused_observations_are_nan(self):
        tracks = make_series().project_points(torch.randn(4, 3) * 300)
        tracks[1, 3] += 500
        weights = torch.ones(4, N_TILTS)
        weights[1, 3] = 0
        residuals = residuals_on_tracks(make_series(), tracks, weights)
        assert residuals.isnan().any(dim=-1).nonzero().tolist() == [[1, 3]]
        assert residuals.nan_to_num().abs().max() < 0.1


class TestPlotAlignmentComparison:
    def test_every_alignment_has_a_row(self, result):
        shifts = result.tilt_series.sample_translations.clone()
        shifts[BAD_TILT] += 200
        named = {"bad": make_series(shifts)}
        fig = plot_alignment_comparison(named, result, tracks_name="gold")
        fig.canvas.draw()
        [ax] = (
            ax for ax in fig.axes if ax.get_title(loc="left") == "Error on the gold"
        )
        labels = [text.get_text() for text in ax.get_yticklabels()]
        assert [label.split("  ")[0] for label in labels] == ["gold", "bad"]
        rows = ax.collections[0].get_array()
        assert rows[1].argmax() == BAD_TILT
        assert rows[1, BAD_TILT] > rows[0, BAD_TILT]

    def test_a_name_used_twice_is_rejected(self, result):
        with pytest.raises(ValueError, match="'fiducials' names both"):
            plot_alignment_comparison({"fiducials": make_series()}, result)


class TestPlotTrackedPoints:
    @pytest.mark.parametrize("shape", [(8, 10), (9, 11)])
    def test_points_lie_on_their_pixels(self, shape):
        """The centre of pixel (2, 7) is at (2, 7) - size // 2 pixels."""
        image = torch.zeros(shape)
        image[2, 7] = 1
        position = (torch.tensor([2, 7]) - torch.tensor(shape) // 2) * 5.0
        _, ax = plot_tracked_points(image, position[None], pixel_spacing=5.0)
        [picture] = ax.images
        left, right, bottom, top = picture.get_extent()
        row = (float(position[0]) - top) / (bottom - top) * shape[0]
        column = (float(position[1]) - left) / (right - left) * shape[1]
        assert (row, column) == pytest.approx((2.5, 7.5))
        assert ax.get_ylim()[0] > ax.get_ylim()[1]  # row 0 at the top

    @staticmethod
    def drawn(image, pixel_spacing=10.0, **kwargs):
        point = torch.zeros(1, 2)
        _, ax = plot_tracked_points(image, point, pixel_spacing, **kwargs)
        return np.ma.filled(ax.images[0].get_array(), np.nan)

    @pytest.mark.parametrize(
        ("period", "kept"), [(20, True), (6, True), (3, False), (2.5, False)]
    )
    def test_images_are_low_pass_filtered_to_50_angstroms(self, period, kept):
        """Waves of 200 and 60 Angstroms stay; 30 and 25 go."""
        wave = torch.cos(2 * torch.pi * torch.arange(120) / period).expand(100, 120)
        inside = (slice(20, -20), slice(20, -20))
        amplitude = np.abs(self.drawn(wave)[inside]).max()
        assert amplitude == pytest.approx(1.0 if kept else 0.0, abs=0.05)
        np.testing.assert_allclose(self.drawn(wave, lowpass_angstroms=None), wave)

    def test_filtering_does_not_move_features_or_join_edges(self):
        spot = torch.zeros(61, 80)
        spot[20, 33] = 1
        filtered = self.drawn(spot)
        assert np.unravel_index(filtered.argmax(), filtered.shape) == (20, 33)
        step = torch.zeros(60, 80)
        step[:, 40:] = 1
        assert abs(self.drawn(step)[:, 0]).max() < 0.02

    def test_filtering_keeps_missing_pixels_missing(self):
        image = torch.randn(40, 40)
        image[:5] = torch.nan
        missing = np.isnan(self.drawn(image))
        assert missing[:5].all()
        assert not missing[5:].any()

    def test_coarse_images_are_not_filtered(self):
        image = torch.randn(40, 40)
        np.testing.assert_allclose(self.drawn(image, 30.0), image)

    def test_lines_run_from_the_ring_along_the_residual(self):
        points = torch.tensor([[10.0, 20.0], [torch.nan, torch.nan]])
        residuals = torch.tensor([[3.0, -4.0], [torch.nan, torch.nan]])
        _, ax = plot_tracked_points(
            torch.randn(20, 20), points, 5.0, residuals, residual_scale=3.0
        )
        lines = [c for c in ax.collections if isinstance(c, LineCollection)]
        [segment] = [s for c in lines for s in c.get_segments()]
        # the ring has 2% of the 100 Angstrom field of view as its radius
        np.testing.assert_allclose(segment, [[18.4, 11.2], [6.4, 20.2]])  # xy

    def test_scale_bars_have_the_length_they_name(self):
        points, residuals = torch.zeros(1, 2), torch.ones(1, 2)
        _, ax = plot_tracked_points(
            torch.randn(100, 100), points, 10.0, residuals, residual_scale=50.0
        )
        lengths = [np.ptp(line.get_xdata()) * 1000 for line in ax.lines]
        labels = [text.get_text() for text in ax.texts]
        assert labels == ["20 nm", "2 Å residual"]
        assert lengths == pytest.approx([200, 2 * 50])


class TestPlotAlignment:
    def test_shows_the_worst_tilt(self, result, images, tmp_path):
        fig = plot_alignment(result, images)
        fig.savefig(tmp_path / "alignment.png", dpi=50)
        titles = [ax.get_title(loc="left") for ax in fig.axes if ax.images]
        assert len(titles) == 4  # three tilts and the paths
        assert {"\N{MINUS SIGN}48°", "0°"} <= set(titles)

    def test_circles_the_tracked_positions(self, result, images):
        fig = plot_alignment(result, images, tilts=[5])
        ax = next(ax for ax in fig.axes if ax.images)
        with torch.no_grad():
            projected = result.tilt_series.project_points(result.points_zyx)
        tracked = (projected - result.residuals_yx)[1:, 5].flip(-1)  # 0 is missing
        rings = next(c for c in ax.collections if isinstance(c, PatchCollection))
        centres = [
            path.get_extents().get_points().mean(0) for path in rings.get_paths()
        ]
        np.testing.assert_allclose(centres, tracked, atol=1e-3)

    def test_without_images(self, result):
        fig = plot_alignment(result)
        assert len(fig.axes) == 3  # tilts, points and the colour scale
        assert not any(ax.images for ax in fig.axes)

    def test_wrong_number_of_images_is_rejected(self, result, images):
        with pytest.raises(ValueError, match="20 images for 21 tilts"):
            plot_alignment(result, images[1:])
