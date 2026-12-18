import numpy as np
import pytest

from hcipy import *


@pytest.mark.parametrize('dims', [(12, 10), (11, 9), (12, 9), (11, 10)])
def test_phase_screen_spatial_psd(dims):
    # Use unequal sampling along the axes to check the conversion to cycles per meter.
    grid = make_pupil_grid(dims, [2, 3])
    spatial_psd = make_power_law_psd(-2.5, 0.4)
    screens = InfinitePhaseScreen(grid, spatial_psd, lambda f: 1, 0.1, history_length=1, seed=2)

    # Estimate the power in every mode, including Nyquist and self-conjugate bins.
    frames = np.array([next(screens) for _ in range(1024)]).reshape((1024,) + grid.shape)
    spectra = np.fft.fft2(frames, norm='ortho')
    measured = np.mean(np.abs(spectra)**2, axis=0) * np.prod(grid.delta)
    fx = np.fft.fftfreq(dims[0], grid.delta[0])
    fy = np.fft.fftfreq(dims[1], grid.delta[1])
    expected = (fx**2 + fy[:, None]**2 + 0.4**2)**(-2.5 / 2)
    expected[0, 0] = 0

    # Compare absolute power and verify that the piston has been removed.
    np.testing.assert_allclose(measured, expected, rtol=0.16, atol=1e-14)
    np.testing.assert_allclose(frames.mean(axis=(1, 2)), 0, atol=1e-14)


@pytest.mark.parametrize('method', ['ar', 'arma'])
def test_phase_screen_joint_psd(method):
    # Fit a fractional power law and collect stationary samples from the first frame.
    grid = make_pupil_grid(32, 2)
    spatial_psd = make_power_law_psd(-11 / 3, 1)
    temporal_psd = make_power_law_psd(-8 / 3, 5)
    screens = InfinitePhaseScreen(grid, spatial_psd, temporal_psd, 0.01, history_length=8, method=method, seed=42)
    frames = np.array([next(screens) for _ in range(512)]).reshape((512,) + grid.shape)

    # Whiten the spatial power and compare the temporal PSD in two spatial bands.
    fourier_grid = make_fft_grid(grid)
    radius = np.fft.ifftshift(fourier_grid.as_('polar').r.reshape(grid.shape)) / (2 * np.pi)
    expected = np.fft.ifftshift(spatial_psd(fourier_grid).shaped) / np.prod(grid.delta)
    spectra = np.fft.fft2(frames, norm='ortho')
    window = np.hanning(len(frames))
    frequencies = np.fft.fftfreq(len(frames), screens.dt)
    fitted = screens.fitted_temporal_psd(frequencies)
    for mask in [(radius > 0) & (radius < 6), radius >= 6]:
        # A window suppresses leakage from low frequencies in the temporal periodogram.
        modes = spectra[:, mask] / np.sqrt(expected[mask])
        measured = np.abs(np.fft.fft(modes * window[:, None], axis=0))**2 * screens.dt / np.sum(window**2)
        np.testing.assert_allclose(np.mean(measured, axis=1), fitted, rtol=0.25)
        np.testing.assert_allclose(np.mean(np.abs(modes[0])**2), 1, rtol=0.2)

    # Check the model against the requested spectrum independently of the realizations.
    target = temporal_psd(frequencies)
    target /= target.mean() / screens.dt
    np.testing.assert_allclose(fitted, target, rtol=0.15)


@pytest.mark.parametrize('method', ['ar', 'arma'])
def test_phase_screen_reset(method):
    # Check the ensemble normalization, precision and grid of the first frame.
    grid = make_pupil_grid(128)
    screens = InfinitePhaseScreen(grid, lambda g: 1, make_power_law_psd(-1, 1), 0.01, method=method, rms=3, dtype='float32', seed=1)
    first = next(screens)
    assert first.grid == grid
    assert first.dtype == np.float32
    np.testing.assert_allclose(np.mean(first**2), 9, rtol=0.05)

    # Replay the sequence after advancing beyond the stored history.
    frames = list(screens.generate(5)) + list(screens.generate(7))
    assert len(frames) == 12
    screens.reset()
    np.testing.assert_array_equal(next(screens), first)
    for frame in frames:
        np.testing.assert_array_equal(next(screens), frame)

    # An independent realization becomes the starting point for subsequent resets.
    screens.reset(make_independent_realization=True)
    independent = next(screens)
    assert not np.array_equal(independent, first)
    screens.reset()
    np.testing.assert_array_equal(next(screens), independent)


def test_phase_screen_continuation():
    # Use a known stable AR(2) spectrum to check both the prediction and lag order.
    grid = make_pupil_grid([13, 10])
    history = [Field(np.arange(grid.size), grid), Field(np.ones(grid.size), grid)]

    def temporal_psd(f):
        # The predictor has coefficients 0.7 and -0.2 in order of increasing lag.
        delay = np.exp(-2j * np.pi * f * 0.1)
        return 1 / np.abs(1 - 0.7 * delay + 0.2 * delay**2)**2

    # Cancel the innovation by comparing against a zero history with the same seed.
    screens = InfinitePhaseScreen(grid, lambda g: 1, temporal_psd, 0.1, 2, history, seed=4)
    reference = InfinitePhaseScreen(grid, lambda g: 1, temporal_psd, 0.1, 2, [0 * h for h in history], seed=4)
    prediction = 0.7 * history[1] - 0.2 * history[0]
    np.testing.assert_allclose(next(screens) - next(reference), prediction, atol=1e-12)
    np.testing.assert_allclose(next(screens) - next(reference), 0.7 * prediction - 0.2 * history[1], atol=1e-12)


def test_phase_screen_psd_tolerance():
    # Require the lowest order that fits a specified band to within 0.1 dB.
    grid = make_pupil_grid(8)
    temporal_psd = make_power_law_psd(-2, 1)
    screens = InfinitePhaseScreen(grid, lambda g: 1, temporal_psd, 0.001, psd_tolerance=0.1, frequency_range=(10, 200))
    assert screens.history_length == 4
    assert screens.max_psd_error <= 0.1

    # Report when the available history is too short for the requested accuracy.
    with pytest.raises(ValueError, match='tolerance'):
        InfinitePhaseScreen(grid, lambda g: 1, temporal_psd, 0.001, history_length=3, psd_tolerance=0.1, frequency_range=(10, 200))


@pytest.mark.parametrize('method', ['ar', 'arma'])
def test_phase_screen_temporal_modes(method):
    # Give modes of equal radius along different axes different temporal spectra.
    grid = make_pupil_grid([13, 12], [13, 12])
    fourier_grid = make_fft_grid(grid)
    modes = np.where(np.abs(fourier_grid.x) > np.abs(fourier_grid.y), 2, 15)
    spatial_psd = make_power_law_psd(-2, 0.2)

    def temporal_psd(f, turnover):
        # Vary the overall normalization as well as the temporal bandwidth.
        return turnover**3 / (f**2 + turnover**2)

    # Compare each mode with an independent single-filter calculation using identical innovations.
    screens = InfinitePhaseScreen(grid, spatial_psd, temporal_psd, 0.01, 4, seed=3, method=method, temporal_modes=Field(modes, fourier_grid))
    reference = {fc: InfinitePhaseScreen(grid, spatial_psd, make_power_law_psd(-2, fc), 0.01, 4, seed=3, method=method) for fc in (2, 15)}
    mask = np.fft.ifftshift(modes.reshape(grid.shape))
    for i in range(10):
        measured = np.fft.fft2(next(screens).shaped)
        for fc, generator in reference.items():
            expected = np.fft.fft2(next(generator).shaped)
            np.testing.assert_allclose(measured[mask == fc], expected[mask == fc], atol=1e-8, rtol=1e-6)

    # Verify the per-mode diagnostic and the worst-case error across both bands.
    frequencies = np.linspace(0, 50, 201)
    for fc, generator in reference.items():
        np.testing.assert_allclose(screens.fitted_temporal_psd(frequencies, fc), generator.fitted_temporal_psd(frequencies), rtol=1e-6)
    assert screens.max_psd_error == pytest.approx(max(g.max_psd_error for g in reference.values()), rel=1e-5)


def test_phase_screen_continuous_temporal_modes():
    # Assign a distinct AR(1) correlation to each spatial radius on a rectangular grid.
    grid = make_pupil_grid([11, 10], [4.1, 2.3])

    def correlation(grid):
        # Use the polar Field directly, including floating-point conjugate pairs.
        return np.exp(-0.2 * grid.as_('polar').r) * 0.8

    def temporal_psd(f, rho):
        # Use the exact spectrum of a discrete-time AR(1) process.
        return 1 / np.abs(1 - rho * np.exp(-2j * np.pi * f * 0.1))**2

    # Cancel the innovation and compare the conditional prediction for every Fourier mode.
    history = Field(np.random.default_rng(42).standard_normal(grid.size), grid)
    screens = InfinitePhaseScreen(grid, lambda g: 1, temporal_psd, 0.1, 1, [history], seed=2, temporal_modes=correlation)
    reference = InfinitePhaseScreen(grid, lambda g: 1, temporal_psd, 0.1, 1, [0 * history], seed=2, temporal_modes=correlation)
    rho = np.fft.ifftshift(correlation(make_fft_grid(grid)).reshape(grid.shape))
    np.testing.assert_allclose(np.fft.fft2((next(screens) - next(reference)).shaped), rho * np.fft.fft2(history.shaped), atol=1e-12)

    # Reject incompatible filters for the positive and negative members of a pair.
    with pytest.raises(ValueError, match='opposite'):
        InfinitePhaseScreen(grid, lambda g: 1, temporal_psd, 0.1, temporal_modes=lambda g: g.x)


def test_phase_screen_invalid_inputs():
    # Reject spectra that cannot produce a stationary real field.
    grid = make_pupil_grid(8)
    with pytest.raises(ValueError, match='turnover'):
        InfinitePhaseScreen(grid, lambda g: 1, make_power_law_psd(-2), 0.01)
    with pytest.raises(ValueError, match='non-negative'):
        InfinitePhaseScreen(grid, lambda g: -1, lambda f: 1, 0.01)

    # Check that the supplied history is compatible with the model and grid.
    history = [Field(np.ones(16), make_pupil_grid(4))]
    with pytest.raises(ValueError, match='input grid'):
        InfinitePhaseScreen(grid, lambda g: 1, lambda f: 1, 0.01, initial_history=history)
    with pytest.raises(ValueError, match='AR model'):
        InfinitePhaseScreen(grid, lambda g: 1, lambda f: 1, 0.01, initial_history=history, method='arma')
