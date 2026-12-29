import numpy as np
import pytest

from hcipy import azimutal_profile, binned_profile, get_fringe_visibility, make_pupil_grid, radial_profile


@pytest.mark.parametrize(
    'intensity, expected',
    [
        ([0, 1, 0, 1], 1.0),
        ([1, 3, 1, 3], 0.5),
        ([2, 2, 2, 2], 0.0),
    ]
)
def test_get_fringe_visibility(intensity, expected):
    visibility = get_fringe_visibility(intensity)

    assert visibility == pytest.approx(expected)


def test_get_fringe_visibility_is_scaling_invariant():
    intensity = np.array([1, 2, 5, 3], dtype=float)

    visibility = get_fringe_visibility(intensity)
    scaled_visibility = get_fringe_visibility(10 * intensity)

    assert scaled_visibility == pytest.approx(visibility)


@pytest.mark.parametrize(
    'intensity, error_message',
    [
        ([], 'must not be empty'),
        ([0, 0, 0], 'undefined'),
        ([-1, 1, 2], 'must be non-negative'),
        ([1, np.nan, 2], 'must be finite'),
        ([1, np.inf, 2], 'must be finite'),
    ]
)
def test_get_fringe_visibility_rejects_invalid_input(
    intensity,
    error_message
):
    with pytest.raises(ValueError, match=error_message):
        get_fringe_visibility(intensity)


def test_binned_profile_includes_last_bin_edge():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y = np.array([1.0, 1.0, 1.0, 1.0, 5.0])

    _, profile, std_profile, num_per_bin = binned_profile(y, x, bins=2)

    # The last bin contains x = 2, 3 and 4.
    assert np.array_equal(num_per_bin, [2, 3])
    assert np.allclose(profile, [1, np.mean([1, 1, 5])])
    assert np.allclose(std_profile, [0, np.std([1, 1, 5])])


def test_binned_profile_sum():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y = np.array([1.0, 2.0, np.nan, 3.0, 4.0])

    _, profile, _, _ = binned_profile(y, x, bins=2, statistic='sum')

    assert np.allclose(profile, [3, 7])


def test_radial_profile_includes_largest_radius():
    # The corners are at a radius of exactly sqrt(2), which is the last bin edge.
    grid = make_pupil_grid(3, 3)
    r = grid.as_('polar').r

    _, profile, _, num_per_bin = radial_profile(r, r.max() / 2)

    assert np.array_equal(num_per_bin, [1, 8])
    assert np.allclose(profile, [0, np.mean(r[r > 0])])


def test_azimutal_profile_includes_negative_x_axis():
    # The points on the negative x-axis have theta = pi, which is the last bin edge.
    grid = make_pupil_grid(5)
    image = grid.zeros()
    image[(grid.x < 0) & (grid.y == 0)] = 1

    _, profile, _, num_per_bin = azimutal_profile(image, 4)

    assert num_per_bin.sum() == grid.size
    assert np.allclose(np.sum(profile * num_per_bin), image.sum())
