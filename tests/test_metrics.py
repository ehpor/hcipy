import numpy as np
import pytest

from hcipy import get_fringe_visibility


@pytest.mark.parametrize(
    'intensity, expected',
    [
        ([0, 1, 0, 1], 1.0),
        ([1, 3, 1, 3], 0.5),
        ([2, 2, 2, 2], 0.0),
        (np.array([100, 200], dtype=np.uint8), 1 / 3),
        (np.array([30000, 60000], dtype=np.uint16), 1 / 3),
        (np.array([32768, 32768], dtype=np.uint16), 0.0),
        (np.array([1, 2], dtype=np.float16), 1 / 3),
        (np.array([9_999_999, 10_000_000], dtype=np.float32), 1 / 19_999_999),
        (np.array([2**64 - 2, 2**64 - 1], dtype=np.uint64), 1 / (2**65 - 3)),
        ([1e308, 1.5e308], 0.2),
    ]
)
def test_get_fringe_visibility(intensity, expected):
    visibility = get_fringe_visibility(intensity)

    assert float(visibility) == pytest.approx(expected, abs=0, rel=1e-6)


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
