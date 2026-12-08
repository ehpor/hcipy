from hcipy import *
from hcipy.aperture import make_wedge_annular_aperture
import numpy as np
import os
import warnings
import pytest
import functools

def check_aperture(aperture_function, diameter, name, check_normalization=False, check_segmentation=False, **aperture_args):
    fname = os.path.join(os.path.dirname(__file__), 'baseline_for_apertures/' + name + '.fits.gz')

    grid = make_uniform_grid(256, [diameter, diameter])
    field = evaluate_supersampled(aperture_function(**aperture_args), grid, 8)

    if check_normalization:
        grid_norm = grid.scaled(1 / diameter)
        field_norm = evaluate_supersampled(aperture_function(normalized=True, **aperture_args), grid_norm, 8)

        assert np.allclose(field, field_norm)

    if check_segmentation:
        aperture, segments = aperture_function(**aperture_args, return_segments=True)

        aperture = evaluate_supersampled(aperture, grid, 1)
        segments = evaluate_supersampled(segments, grid, 1)

        aperture_from_segments = segments.linear_combination(np.ones(len(segments)))

        assert np.allclose(aperture, aperture_from_segments)

    if os.path.isfile(fname):
        reference = read_fits(fname).ravel()

        assert np.allclose(field, reference)
    else:
        warnings.warn('Baseline aperture %s not available. Writing reference now...' % fname)

        if not os.path.exists(os.path.dirname(fname)):
            os.makedirs(os.path.dirname(fname))
        write_fits(field, fname)

@pytest.mark.parametrize('num_sides', [6, 5])
@pytest.mark.parametrize('angle', [0, 15])
def test_regular_polygon_aperture(num_sides, angle):
    pupil_diameter = 1

    name = 'polygon/pupil'
    name += '_rotated' if angle != 0 else ''
    name += '_hex' if num_sides == 6 else '_pent'

    check_aperture(
        make_regular_polygon_aperture, pupil_diameter, name,
        circum_diameter=pupil_diameter, num_sides=num_sides, angle=angle
    )

@pytest.mark.parametrize('rotate', [0.0, 0.37])
def test_wedge_annular_aperture_with_mask(rotate):
    grid = make_uniform_grid(256, [2, 2])
    if rotate != 0:
        grid = grid.rotated(rotate)

    segment_shape = make_regular_polygon_aperture(5, 0.6)

    def segment_shape_without_mask(grid):
        return segment_shape(grid)

    segment_positions = CartesianGrid(UnstructuredCoords((
        np.array([0.5, -0.5, 0.0]),
        np.array([0.0, 0.0, 0.5]),
    )))
    segment_transmissions = np.array([1.0, 0.5, 0.25])

    aperture_with_mask = make_wedge_annular_aperture(
        segment_shape, segment_positions, segment_transmissions=segment_transmissions
    )
    aperture_without_mask = make_wedge_annular_aperture(
        segment_shape_without_mask, segment_positions, segment_transmissions=segment_transmissions
    )

    result_with_mask = aperture_with_mask(grid)
    result_without_mask = aperture_without_mask(grid)

    assert np.any(result_with_mask > 0)
    assert np.allclose(result_with_mask, result_without_mask)

@pytest.mark.parametrize('num_sides', [3, 5, 7])
@pytest.mark.parametrize('angle', [0, np.pi / 2, 0.3])
def test_regular_polygon_aperture_separated_matches_unstructured(num_sides, angle):
    pupil_diameter = 1

    grid = make_uniform_grid(32, [pupil_diameter, pupil_diameter])

    points = grid.points.reshape(-1, 2)
    unstructured_grid = CartesianGrid(UnstructuredCoords((points[:, 0], points[:, 1])))

    aperture = make_regular_polygon_aperture(num_sides, pupil_diameter, angle=angle)

    field_separated = aperture(grid)
    field_unstructured = aperture(unstructured_grid)

    np.testing.assert_array_equal(field_separated, field_unstructured)

@pytest.mark.parametrize('diameter', [1, 0.5])
def test_circular_aperture(diameter):
    pupil_diameter = 1

    name = 'circular/pupil'
    name += '_small' if diameter < 0.7 else '_large'

    # Use a functools.partial() here to avoid the name collision of the diameter argument.
    check_aperture(functools.partial(make_circular_aperture, diameter=diameter), pupil_diameter, name)

@pytest.mark.parametrize('size', [[0.5, 0.5], [1, 0.5]])
def test_rectangular_aperture(size):
    pupil_diameter = 1

    name = 'rectangular/pupil'
    name += '_square' if size[0] == size[1] else '_elongated'

    check_aperture(make_rectangular_aperture, pupil_diameter, name, size=size)

@pytest.mark.parametrize('diameters', [[0.5, 0.5], [1, 0.5]])
def test_elliptical_aperture(diameters):
    pupil_diameter = 1

    name = 'ellipse/pupil'
    name += '_round' if diameters[0] == diameters[1] else '_elongated'

    check_aperture(make_elliptical_aperture, pupil_diameter, name, diameters=diameters)

@pytest.mark.parametrize('central_obscuration_ratio', [0.1, 0.3])
@pytest.mark.parametrize('num_spiders', [3, 5])
@pytest.mark.parametrize('spider_width', [0.01, 0.03])
def test_obstructed_circular_aperture(central_obscuration_ratio, num_spiders, spider_width):
    pupil_diameter = 1

    name = 'obstructed_circular/pupil'
    name += '_small_obscuration' if central_obscuration_ratio < 0.2 else '_large_obscuration'
    name += f'_{num_spiders}spiders'
    name += '_thinspiders' if spider_width < 0.02 else '_thickspiders'

    check_aperture(
        make_obstructed_circular_aperture, pupil_diameter, name,
        pupil_diameter=pupil_diameter, central_obscuration_ratio=central_obscuration_ratio, num_spiders=num_spiders, spider_width=spider_width
    )

@pytest.mark.parametrize('full_width_half_maximum', [0.5, 1.0])
@pytest.mark.parametrize('shape_parameter', [1., 10.0])
@pytest.mark.parametrize('center', [[0.0, 0.0], [0.25, -0.3]])
def test_super_gaussian_aperture(full_width_half_maximum, shape_parameter, center):
    pupil_diameter = 1.0
    name = 'super_gaussian/pupil'
    name += '_small' if full_width_half_maximum < 0.7 else '_large'
    name += '_smallshape' if shape_parameter < 5.0 else '_largeshape'
    name += '_noshift' if np.linalg.norm(center) < 0.1 else '_shifted'

    check_aperture(
        functools.partial(make_super_gaussian_aperture, full_width_half_maximum=full_width_half_maximum),
        pupil_diameter, name,
        check_normalization=False,
        check_segmentation=False, shape_parameter=shape_parameter, center=center
    )

@pytest.mark.parametrize('num_rings', [3, 5])
@pytest.mark.parametrize('segment_flat_to_flat', [0.04, 0.07])
@pytest.mark.parametrize('gap_size', [0.01, 0.02])
@pytest.mark.parametrize('starting_ring', [0, 2])
def test_hexagonal_segmented_aperture(num_rings, segment_flat_to_flat, gap_size, starting_ring):
    name = 'hexagonal_segmented/pupil'
    name += '_smallgap' if gap_size < 0.015 else '_largegap'
    name += f'_{num_rings}rings'
    name += '_smallsegment' if segment_flat_to_flat < 0.05 else '_largesegment'
    name += '_withcenter' if starting_ring == 0 else '_withoutcenter'

    check_aperture(
        make_hexagonal_segmented_aperture, 1, name,
        check_segmentation=True,
        num_rings=num_rings, segment_flat_to_flat=segment_flat_to_flat, gap_size=gap_size, starting_ring=starting_ring
    )

@pytest.mark.parametrize('telescope', ['ut1', 'ut2', 'ut3', 'antu', 'kueyen', 'melipal'])
@pytest.mark.parametrize('with_spiders', [True, False])
def test_vlt_ut_123_aperture(telescope, with_spiders):
    name = 'vlt/pupil_ut123'
    name += '_without_spiders' if not with_spiders else ''

    check_aperture(
        make_vlt_aperture, 8.0, name,
        check_normalization=True,
        check_segmentation=True,
        telescope=telescope, with_spiders=with_spiders
    )

@pytest.mark.parametrize('telescope', ['ut4', 'yepun'])
@pytest.mark.parametrize('with_spiders', [True, False])
@pytest.mark.parametrize('with_M3_cover', [True, False])
def test_vlt_ut_4_aperture(telescope, with_spiders, with_M3_cover):
    name = 'vlt/pupil_ut4'
    name += '_without_spiders' if not with_spiders else ''
    name += '_with_M3_cover' if with_M3_cover else ''

    check_aperture(
        make_vlt_aperture, 8.1196, name,
        check_normalization=True,
        check_segmentation=True,
        telescope=telescope, with_spiders=with_spiders, with_M3_cover=with_M3_cover
    )

def test_invalid_vlt_apertures():
    for telescope in ['ut1', 'ut2', 'ut3']:
        with pytest.warns(UserWarning, match='Using the M3 cover on a telescope other than UT4 is not realistic.'):
            make_vlt_aperture(telescope=telescope, with_M3_cover=True)

    with pytest.raises(ValueError):
        make_vlt_aperture(telescope='nonexistent_vlt_telescope')


@pytest.mark.parametrize('with_spiders', [True, False])
def test_vlti_aperture(with_spiders):
    name = 'vlti/pupil'
    name += '_without_spiders' if not with_spiders else ''

    check_aperture(
        make_vlti_aperture, 125.0, name,
        check_normalization=False, check_segmentation=True,
        with_spiders=with_spiders, zenith_angle=0.0, azimuth=0.0
    )

    name = 'vlti/pupil_non_zenith'
    name += '_without_spiders' if not with_spiders else ''

    check_aperture(
        make_vlti_aperture, 125.0, name,
        check_normalization=False, check_segmentation=True,
        with_spiders=with_spiders, zenith_angle=np.pi / 4, azimuth=np.pi / 4
    )

@pytest.mark.parametrize('with_spiders', [True, False])
def test_magellan_aperture(with_spiders):
    name = 'magellan/pupil'
    name += '_without_spiders' if not with_spiders else ''

    check_aperture(
        make_magellan_aperture, 6.5, name,
        check_normalization=True,
        with_spiders=with_spiders
    )

@pytest.mark.parametrize('with_spiders', [True, False])
def test_hale_aperture(with_spiders):
    name = 'hale/pupil'
    name += '_without_spiders' if not with_spiders else ''

    check_aperture(
        make_hale_aperture, 5.08, name,
        check_normalization=True,
        with_spiders=with_spiders
    )

@pytest.mark.parametrize('with_spiders', [True, False])
@pytest.mark.parametrize('with_segment_gaps', [True, False])
def test_luvoir_a_aperture(with_spiders, with_segment_gaps):
    name = 'luvoir_a/pupil'
    name += '_without_spiders' if not with_spiders else ''
    name += '_without_segment_gaps' if not with_segment_gaps else ''

    check_aperture(
        make_luvoir_a_aperture, 15, name,
        check_normalization=True, check_segmentation=True,
        with_spiders=with_spiders, with_segment_gaps=with_segment_gaps
    )

def test_luvoir_a_lyot_stop():
    for with_spiders in [True, False]:
        for spider_oversize in [1, 3]:
            for outer_diameter_fraction in [0.8, 0.9]:
                name = 'luvoir_a_lyot/pupil'
                name += '_withoutspiders' if not with_spiders else ''
                name += f'_{spider_oversize}spideroversize'
                name += f'_{int(outer_diameter_fraction * 100)}od'

                check_aperture(
                    make_luvoir_a_lyot_stop, 15, name,
                    check_normalization=True,
                    with_spiders=with_spiders, spider_oversize=spider_oversize, outer_diameter_fraction=outer_diameter_fraction
                )

@pytest.mark.parametrize('with_segment_gaps', [True, False])
def test_luvoir_b_aperture(with_segment_gaps):
    name = 'luvoir_b/pupil'
    name += '_without_segment_gaps' if not with_segment_gaps else ''

    check_aperture(
        make_luvoir_b_aperture, 8, name,
        check_normalization=True, check_segmentation=True,
        with_segment_gaps=with_segment_gaps
    )

@pytest.mark.parametrize('with_spiders', [True, False])
@pytest.mark.parametrize('with_segment_gaps', [True, False])
def test_hicat_aperture(with_spiders, with_segment_gaps):
    name = 'hicat_pupil/pupil'
    name += '_without_spiders' if not with_spiders else ''
    name += '_without_segment_gaps' if not with_segment_gaps else ''

    check_aperture(
        make_hicat_aperture, 0.019725, name,
        check_normalization=True, check_segmentation=True,
        with_spiders=with_spiders, with_segment_gaps=with_segment_gaps
    )

@pytest.mark.parametrize('with_spiders', [True, False])
def test_hicat_lyot(with_spiders):
    name = 'hicat_lyot/pupil'
    name += '_without_spiders' if not with_spiders else ''

    check_aperture(
        make_hicat_lyot_stop, 0.01915751488095238, name,
        check_normalization=True,
        with_spiders=with_spiders
    )

@pytest.mark.parametrize('with_spiders', [True, pytest.param(False, marks=pytest.mark.slow)])
def test_elt_aperture(with_spiders):
    name = 'elt/pupil'
    name += '_without_spiders' if not with_spiders else ''

    check_aperture(
        make_elt_aperture, 39.14634, name,
        check_normalization=True, check_segmentation=True,
        with_spiders=with_spiders
    )

@pytest.mark.parametrize('with_spiders', [True, pytest.param(False, marks=pytest.mark.slow)])
def test_tmt_aperture(with_spiders):
    name = 'tmt/pupil'
    name += '_without_spiders' if not with_spiders else ''

    check_aperture(
        make_tmt_aperture, 30.0, name,
        check_normalization=True, check_segmentation=True,
        with_spiders=with_spiders
    )

@pytest.mark.parametrize('with_spiders', [True, False])
def test_gmt_aperture(with_spiders):
    name = 'gmt/pupil'
    name += '_without_spiders' if not with_spiders else ''

    check_aperture(
        make_gmt_aperture, 25.448, name,
        check_normalization=True, check_segmentation=True,
        with_spiders=with_spiders
    )

def test_habex_aperture():
    name = 'habex/pupil'

    check_aperture(make_habex_aperture, 4.0, name)

@pytest.mark.parametrize('with_spiders', [True, False])
@pytest.mark.parametrize('with_pads', [True, False])
def test_hst_aperture(with_spiders, with_pads):
    name = 'hst/pupil'
    name += '_without_spiders' if not with_spiders else ''
    name += '_without_pads' if not with_pads else ''

    check_aperture(
        make_hst_aperture, 2.4, name,
        check_normalization=True,
        with_spiders=with_spiders, with_pads=with_pads
    )

@pytest.mark.parametrize('with_spiders', [True, False])
def test_jwst_aperture(with_spiders):
    name = 'jwst/pupil'
    name += '_without_spiders' if not with_spiders else ''

    check_aperture(
        make_jwst_aperture, 6.603464, name,
        check_normalization=True, check_segmentation=True,
        with_spiders=with_spiders
    )

def test_shifted_aperture():
    grid = make_pupil_grid(256, 2.0)
    aperture1 = make_circular_aperture(1.0, center=[0.25, 0.25])(grid)
    aperture2 = make_shifted_aperture(make_circular_aperture(1.0), np.array([0.25, 0.25]))(grid)

    assert np.allclose(aperture1, aperture2)

def test_inverted_aperture():
    grid = make_pupil_grid(32, 1.0)
    aperture1 = 1 - make_circular_aperture(1.0)(grid)
    aperture2 = make_inverted_aperture(make_circular_aperture(1.0))(grid)

    assert np.allclose(aperture1, aperture2)

@pytest.mark.parametrize('with_spiders', [True, False])
@pytest.mark.parametrize('with_segment_gaps', [True, False])
def test_keck_aperture(with_spiders, with_segment_gaps):
    name = 'keck/pupil'
    name += '_without_spiders' if not with_spiders else ''
    name += '_without_segment_gaps' if not with_segment_gaps else ''

    check_aperture(
        make_keck_aperture, 10.95, name,
        check_normalization=True, check_segmentation=True,
        with_spiders=with_spiders, with_segment_gaps=with_segment_gaps
    )


@pytest.mark.parametrize('aperture', [make_rectangular_aperture([0.5, 0.2]), make_keck_aperture(True)])
def test_rotated_aperture(aperture):
    pupil_grid = make_pupil_grid(128)
    rotated_aperture = make_rotated_aperture(aperture, np.pi)

    # Check whether rotation evaluates without errors. TODO: we should test for whether the rotation is done correctly too.
    _ = aperture(pupil_grid)
    _ = rotated_aperture(pupil_grid)

@pytest.mark.parametrize('with_segment_gaps', [True, False])
def test_eac2_aperture(with_segment_gaps):
    name = 'eac2/pupil'
    name += '_without_segment_gaps' if not with_segment_gaps else ''

    check_aperture(
        make_eac2_aperture, 6, name,
        check_normalization=True, check_segmentation=True,
        with_segment_gaps=with_segment_gaps
    )

@pytest.mark.parametrize('with_segment_gaps', [True, False])
def test_eac1_aperture(with_segment_gaps):
    name = 'eac1/pupil'
    name += '_without_segment_gaps' if not with_segment_gaps else ''

    check_aperture(
        make_eac1_aperture, 7.168709581221617, name,
        check_normalization=True, check_segmentation=True,
        with_segment_gaps=with_segment_gaps
    )

@pytest.mark.parametrize('with_spiders', (True, False))
def test_subaru_aperture(with_spiders):
    name = 'subaru/pupil'
    name += '_without_spiders' if not with_spiders else ''
    check_aperture(
        make_subaru_aperture, diameter=7.95, name=name,
        check_normalization=True, with_spiders=with_spiders
    )

@pytest.mark.parametrize('with_spiders', (True, False))
@pytest.mark.parametrize('with_masks', (True, False))
def test_scexao_aperture(with_spiders, with_masks):
    name = 'scexao/pupil'
    name += '_without_spiders' if not with_spiders else ''
    name += '_without_masks' if not with_masks else ''
    check_aperture(
        make_scexao_aperture, diameter=7.95, name=name,
        check_normalization=True, with_spiders=with_spiders
    )


@pytest.mark.parametrize('with_spiders', (True, False))
@pytest.mark.parametrize('outer_diameter_fraction', (0.9, 0.95))
@pytest.mark.parametrize('inner_diameter_fraction', (0.3, 0.35))
@pytest.mark.parametrize('spider_fraction', (1, 1.5))
def test_subaru_lyot_stop(with_spiders, outer_diameter_fraction, inner_diameter_fraction, spider_fraction):
    name = 'subaru/lyot_stop'
    name += '_without_spiders' if not with_spiders else ''
    name += 'outer={:.02f}_inner={:.02f}_spider={:.02f}'.format(
        outer_diameter_fraction,
        inner_diameter_fraction,
        spider_fraction
    )
    check_aperture(
        make_subaru_lyot_stop, diameter=7.95, name=name,
        check_normalization=True,
        with_spiders=with_spiders,
        outer_diameter_fraction=outer_diameter_fraction,
        inner_diameter_fraction=inner_diameter_fraction,
        spider_fraction=spider_fraction
    )

@pytest.mark.parametrize('with_spiders', (True, False))
@pytest.mark.parametrize('with_masks', (True, False))
@pytest.mark.parametrize('outer_diameter_fraction', (0.9, 0.95))
@pytest.mark.parametrize('inner_diameter_fraction', (0.3, 0.35))
@pytest.mark.parametrize('spider_fraction', (1, 1.5))
@pytest.mark.parametrize('mask_fraction', (1, 1.5))
def test_scexao_lyot_stop(with_spiders, with_masks, outer_diameter_fraction, inner_diameter_fraction, spider_fraction, mask_fraction):
    name = 'scexao/lyot_stop'
    name += '_without_spiders' if not with_spiders else ''
    name += '_without_masks' if not with_masks else ''
    name += 'outer={:.02f}_inner={:.02f}_spider={:.02f}_mask={:.02f}'.format(
        outer_diameter_fraction,
        inner_diameter_fraction,
        spider_fraction,
        mask_fraction
    )
    check_aperture(
        make_scexao_lyot_stop, diameter=7.95, name=name,
        check_normalization=True,
        with_spiders=with_spiders,
        with_masks=with_masks,
        outer_diameter_fraction=outer_diameter_fraction,
        inner_diameter_fraction=inner_diameter_fraction,
        spider_fraction=spider_fraction,
        mask_fraction=mask_fraction
    )
