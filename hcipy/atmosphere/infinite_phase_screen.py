import copy
from collections import deque
from itertools import islice

import numpy as np
from scipy import linalg, optimize

from .._math import fft
from ..field import Field, Grid
from ..fourier import make_fft_grid


def make_power_law_psd(exponent, turnover=0):
    '''Make a spatial or temporal power spectral density with a power-law tail.

    The power spectral density is proportional to (f^2 + turnover^2)^(exponent / 2).
    Spatial frequencies are converted from radians to cycles per unit length.
    The spatial piston is removed.

    Parameters
    ----------
    exponent : scalar
        The signed power-law exponent, for example -11 / 3.
    turnover : scalar
        The turnover frequency in cycles per unit length or Hz. A negative
        temporal exponent requires a positive turnover for finite power at zero.

    Returns
    -------
    callable
        A function of a Fourier grid for spatial noise, or frequencies in Hz
        for temporal noise.
    '''
    # Check the parameters shared by spatial and temporal spectra.
    if not np.isfinite(exponent) or not np.isfinite(turnover) or turnover < 0:
        raise ValueError('The exponent and turnover must be finite and the turnover must be non-negative.')

    def psd(frequency):
        # Evaluate a spatial spectrum on an HCIPy Fourier grid.
        if isinstance(frequency, Grid):
            radius = frequency.as_('polar').r / (2 * np.pi)
            power = np.zeros(frequency.size)
            mask = radius > 0
            power[mask] = (radius[mask]**2 + turnover**2)**(exponent / 2)
            return Field(power, frequency)

        # Evaluate a temporal spectrum in Hz.
        if turnover == 0 and exponent < 0:
            raise ValueError('A negative temporal exponent requires a positive turnover.')

        return (np.asarray(frequency)**2 + turnover**2)**(exponent / 2)

    return psd


def _sample_psd(psd, frequencies, shape):
    # Allow constant spectra and check the power before taking square roots.
    power = np.broadcast_to(np.asarray(psd(frequencies), dtype=float), shape)
    if not np.all(np.isfinite(power)) or np.any(power < 0) or not np.any(power > 0):
        raise ValueError('The power spectral density must be finite, non-negative and have non-zero power.')

    return power


def _temporal_covariance(psd, dt, order):
    # Resolve the low-frequency turnover independently of the duration of a run.
    previous = None
    size = max(4096, 16 * order)
    for _ in range(10):
        frequencies = np.fft.rfftfreq(size, dt)
        power = _sample_psd(psd, frequencies, frequencies.shape)
        covariance = fft.irfft(power)[:order + 1].copy()

        # Normalize the temporal spectrum to leave the spatial power unchanged.
        if previous is not None and np.allclose(covariance, previous, rtol=1e-8, atol=1e-12 * covariance[0]):
            return covariance / covariance[0], covariance[0] / dt

        previous = covariance
        size *= 2

    raise ValueError('Could not resolve the temporal PSD. Check the turnover frequency and time step.')


def _fit_ar(covariance):
    # Factor the joint covariance of the history and the next sample.
    try:
        factor = linalg.cholesky(linalg.toeplitz(covariance), lower=True)
    except linalg.LinAlgError as error:
        raise ValueError('The temporal covariance is singular. Reduce the order or increase the time step.') from error

    # Each row gives the conditional distribution given all preceding samples.
    whitening = linalg.solve_triangular(factor, np.eye(len(covariance)), lower=True)
    gains = factor.diagonal()
    coefficients = -whitening * gains[:, None]
    return coefficients, gains


def _fit_arma(frequencies, power, dt, order):
    # Fit a cascade of first-order sections to the logarithm of the spectrum.
    delay = np.exp(-2j * np.pi * frequencies * dt)
    target = np.log(power)
    target -= target.mean()

    def residual(parameters):
        # Parameterize the poles and zeros inside the unit circle.
        poles, zeros = np.tanh(parameters).reshape(2, order)
        numerator = np.log(np.abs(1 - zeros[:, None] * delay)).sum(axis=0)
        denominator = np.log(np.abs(1 - poles[:, None] * delay)).sum(axis=0)
        response = 2 * (numerator - denominator)
        return response - response.mean() - target

    def jacobian(parameters):
        # Differentiate the log power with respect to the transformed roots.
        roots = np.tanh(parameters)
        derivative = 2 * (1 - roots**2) * np.real(delay[:, None] / (1 - delay[:, None] * roots))
        derivative[:, order:] *= -1
        return derivative - derivative.mean(axis=0)

    # Start with cancelling pole-zero pairs spread over the fitted bandwidth.
    breaks = np.geomspace(frequencies[0], frequencies[-1], order + 2)[1:-1]
    initial = np.arctanh(np.exp(-2 * np.pi * dt * breaks))
    starts = [initial]

    # Negative roots allow the fit to resolve curvature near Nyquist.
    num_negative = order // 4
    if num_negative:
        alternate = initial.copy()
        alternate[-num_negative:] = np.linspace(-0.5, -1.5, num_negative)
        starts.append(alternate)

    # Keep the stable response with the smallest log power error.
    fits = [optimize.least_squares(residual, np.tile(start, 2), jac=jacobian, bounds=(-12, 12), ftol=1e-6, max_nfev=300) for start in starts]
    fit = min(fits, key=lambda result: result.cost)

    # Pair nearby poles and zeros to limit the gain of individual sections.
    poles, zeros = np.sort(np.tanh(fit.x).reshape(2, order))[:, ::-1]
    coupling = poles - zeros
    transition = np.diag(poles) + np.tril(np.broadcast_to(coupling[:, None], (order, order)), -1)
    covariance = linalg.solve_discrete_lyapunov(transition, np.outer(coupling, coupling))

    # Normalize the output variance and factor the stationary state covariance.
    gain = 1 / np.sqrt(1 + covariance.sum())
    values, vectors = linalg.eigh(covariance)
    factor = vectors * np.sqrt(np.maximum(values, 0)) * gain
    return poles, zeros, gain, factor


class _TemporalFilter:
    '''Fit a unit-variance temporal filter shared by a set of Fourier modes.'''
    def __init__(self, psd, dt, method, order, tolerance, frequency_range):
        # Keep the cadence and model for evaluating the fitted spectrum.
        self.dt = dt
        self.method = method

        # Check the diagnostic band independently of the frequencies used for fitting.
        nyquist = 0.5 / self.dt
        low, high = (0, nyquist) if frequency_range is None else frequency_range
        if not 0 <= low < high <= nyquist:
            raise ValueError('The frequency range must lie between zero and Nyquist.')
        if tolerance is not None and (not np.isfinite(tolerance) or tolerance < 0):
            raise ValueError('The PSD tolerance must be finite and non-negative.')

        # Integrate the target spectrum and prepare the temporal fit.
        covariance, variance = _temporal_covariance(psd, self.dt, order)
        frequencies = np.union1d(np.linspace(low, high, 4097), np.geomspace(max(low, high * 1e-7), high, 1024))
        target = _sample_psd(psd, frequencies, frequencies.shape) / variance
        if self.method == 'ar':
            self._coefficients, self._gains = _fit_ar(covariance)
        else:
            # Resolve both a low-frequency turnover and the response near Nyquist.
            fit_frequencies = np.union1d(np.geomspace(nyquist * 1e-5, nyquist, 384), np.linspace(nyquist / 128, nyquist, 128))
            fit_power = _sample_psd(psd, fit_frequencies, fit_frequencies.shape)
            if np.any(fit_power == 0):
                raise ValueError('The ARMA fit requires a positive PSD at non-zero frequencies.')

        # Choose the smallest acceptable order when a tolerance is given.
        for length in range(1 if tolerance is not None else order, order + 1):
            self.history_length = length
            if self.method == 'arma':
                self._poles, self._zeros, self._gain, self._state_factor = _fit_arma(fit_frequencies, fit_power, self.dt, length)

            # A zero in the target implies infinite relative error for a positive fit.
            with np.errstate(divide='ignore'):
                self.max_psd_error = np.max(np.abs(10 * np.log10(self.power_spectral_density(frequencies) / target)))
            if tolerance is None or self.max_psd_error <= tolerance:
                return

        raise ValueError(f'No temporal model up to order {order} reached the requested PSD tolerance of {tolerance} dB.')

    def power_spectral_density(self, frequencies):
        '''Evaluate the normalized two-sided temporal power spectral density.

        Parameters
        ----------
        frequencies : array_like
            The temporal frequencies in Hz.

        Returns
        -------
        ndarray
            The fitted temporal PSD in inverse Hz.
        '''
        # Evaluate the transfer function on the unit circle.
        delay = np.exp(-2j * np.pi * self.dt * np.asarray(frequencies))
        if self.method == 'ar':
            order = self.history_length
            coefficients = self._coefficients[order, :order]
            response = self._gains[order] / (1 - delay * np.polyval(coefficients, delay))
        else:
            response = self._gain
            for pole, zero in zip(self._poles, self._zeros):
                response = response * (1 - zero * delay) / (1 - pole * delay)

        return self.dt * np.abs(response)**2


class InfinitePhaseScreen:
    '''Generate a stationary sequence of phase screens of arbitrary length.

    Each independent spatial Fourier mode evolves with a unit-variance
    temporal filter. The spatial PSD sets its total power. By default all
    modes share a temporal spectrum. Use `temporal_modes` to vary the
    spectrum across spatial frequencies. Screens are periodic in space.

    The autoregressive (AR) model matches the requested autocovariance through
    the history length. The autoregressive moving-average (ARMA) model fits
    the log spectrum with a cascade of first-order filters. Both models start
    in their stationary distribution unless an initial history is supplied.

    Parameters
    ----------
    input_grid : Grid
        A regular two-dimensional Cartesian grid.
    spatial_psd : Field generator
        The spatial power spectral density evaluated on an HCIPy Fourier grid.
        Power is specified per unit area in spatial frequency (cycles per unit
        length). Opposite frequencies are averaged for a real phase screen.
    temporal_psd : callable
        The two-sided temporal power spectral density evaluated at non-negative
        frequencies in Hz. The spectrum is assumed even and normalized to unit
        integral between the negative and positive Nyquist frequencies.
        Called as `temporal_psd(f)` or, when `temporal_modes` is supplied,
        `temporal_psd(f, mode)` with one scalar mode value at a time.
    dt : scalar
        The time between consecutive phase screens in seconds.
    history_length : int
        The number of previous spectra for AR or filter sections for ARMA.
        With a PSD tolerance this is the maximum order. The default is 8.
    initial_history : sequence of Field, optional
        Consecutive real screens on the input grid, oldest first, for the AR
        model. The first generated screen follows the last supplied screen.
        Only the most recent screens up to the fitted order are used.
    seed : int or numpy.random.Generator, optional
        The seed for the random number generator.
    method : {'ar', 'arma'}
        The temporal model. The default is 'ar'.
    rms : scalar, optional
        The ensemble root mean square of the screens, including any piston.
        By default the spatial PSD sets the absolute power.
    dtype : numpy dtype, optional
        The precision of the phase screens, float32 or float64. Default: float64.
    psd_tolerance : scalar, optional
        Select the lowest order whose maximum absolute temporal PSD error
        on the sampled frequency range is within this tolerance in dB.
    frequency_range : pair of scalars, optional
        The frequency interval in Hz for measuring the fit error. The default
        is zero to Nyquist.
    temporal_modes : Field generator or Field, optional
        A scalar value per point on `make_fft_grid(input_grid)`, for example
        a turnover frequency or a band index. Opposite Fourier modes must
        have the same value to preserve Hermitian symmetry. Each distinct
        value requires one fit. For large grids, grouping nearby frequencies
        into bands reduces initialization time, especially for ARMA.

    Attributes
    ----------
    history_length : int
        The largest selected temporal model order across modes.
    max_psd_error : scalar
        The maximum absolute error in dB across modes and sampled frequencies.

    Examples
    --------
    >>> grid = make_pupil_grid(512, 8)
    >>> spatial_psd = make_power_law_psd(-11 / 3, 1 / 25)
    >>> temporal_psd = make_power_law_psd(-8 / 3, 1)
    >>> screens = InfinitePhaseScreen(grid, spatial_psd, temporal_psd, dt=1e-3, seed=42)
    >>> phase = next(screens)

    Give the fine spatial structure a higher temporal turnover frequency.

    >>> def turnover(grid):
    ...     return np.where(grid.as_('polar').r < 2 * np.pi, 1, 10)
    >>> def temporal_psd(f, fc):
    ...     return (f**2 + fc**2)**(-4 / 3)
    >>> screens = InfinitePhaseScreen(grid, spatial_psd, temporal_psd, dt=1e-3, temporal_modes=turnover)
    '''
    def __init__(self, input_grid, spatial_psd, temporal_psd, dt, history_length=8, initial_history=None, seed=None, *, method='ar', rms=None, dtype='float64', psd_tolerance=None, frequency_range=None, temporal_modes=None):
        # Check the sampling and temporal model.
        if not input_grid.is_regular or not input_grid.is_('cartesian') or input_grid.ndim != 2:
            raise ValueError('The input grid must be a regular two-dimensional Cartesian grid.')
        if not np.isfinite(dt) or dt <= 0 or history_length < 1:
            raise ValueError('The time step and history length must be positive.')
        if method not in ('ar', 'arma'):
            raise ValueError("The method must be 'ar' or 'arma'.")
        if initial_history is not None and method != 'ar':
            raise ValueError('An initial history requires the AR model.')
        if np.dtype(dtype) not in (np.dtype('float32'), np.dtype('float64')):
            raise ValueError('The dtype must be float32 or float64.')

        # Fit one temporal model per distinct value on the spatial Fourier grid.
        self.input_grid = input_grid
        self.dt = dt
        self.method = method
        self.dtype = np.dtype(dtype)
        fourier_grid = make_fft_grid(input_grid)
        self._fit_temporal_filters(fourier_grid, temporal_modes, temporal_psd, history_length, psd_tolerance, frequency_range)

        # Sample the spatial PSD and convert to power per orthonormal Fourier coefficient.
        power = _sample_psd(spatial_psd, fourier_grid, (input_grid.size,))
        power = np.fft.ifftshift(power.reshape(input_grid.shape)) / np.prod(input_grid.delta)
        if rms is not None:
            if rms < 0 or not np.isfinite(rms):
                raise ValueError('The rms must be finite and non-negative.')
            power *= rms**2 / power.mean()

        # Retain only the independent half of the Hermitian spectrum.
        nx = input_grid.shape[1]
        opposite = np.roll(power[::-1, ::-1], (1, 1), axis=(0, 1))
        self._amplitude = np.sqrt((power + opposite)[:, :nx // 2 + 1] / 4).astype(self.dtype)
        self._initial_history = self._transform_history(initial_history)
        self._original_rng = np.random.default_rng(seed)
        self.reset()

    def _fit_temporal_filters(self, fourier_grid, modes, psd, order, tolerance, frequency_range):
        # Map the centered Fourier grid to the storage order of the real FFT.
        self._mode_indices = None
        values = [None]
        if modes is not None:
            if callable(modes):
                modes = modes(fourier_grid)
            mode_grid = getattr(modes, 'grid', fourier_grid)
            if mode_grid != fourier_grid and mode_grid != fourier_grid.as_('polar'):
                raise ValueError('The temporal modes must be defined on the spatial Fourier grid.')

            # Use identical values for conjugate pairs despite roundoff in the grid coordinates.
            modes = np.fft.ifftshift(np.asarray(modes).reshape(fourier_grid.shape))
            opposite = np.roll(modes[::-1, ::-1], (1, 1), axis=(0, 1))
            if not np.all(np.isfinite(modes)) or not np.allclose(modes, opposite, rtol=1e-12, atol=0):
                raise ValueError('Temporal mode values must be finite and equal at opposite spatial frequencies.')
            half = np.minimum(modes, opposite)[:, :fourier_grid.shape[1] // 2 + 1]
            values, indices = np.unique(half, return_inverse=True)
            self._mode_indices = indices.reshape(half.shape)

        # Fit each normalized spectrum once, allowing different orders at a common tolerance.
        self._filters = {}
        for value in values:
            spectrum = psd if value is None else lambda f, mode=value: psd(f, mode)
            self._filters[value] = _TemporalFilter(spectrum, self.dt, self.method, order, tolerance, frequency_range)
        self.history_length = max(model.history_length for model in self._filters.values())
        self.max_psd_error = max(model.max_psd_error for model in self._filters.values())

        # Pad shorter cascades with identity sections so every step is vectorized.
        if self.method == 'arma':
            models = self._filters.values()
            padding = [self.history_length - model.history_length for model in models]
            self._poles = self._expand_modes([np.pad(model._poles, (0, n)) for model, n in zip(models, padding)])
            self._zeros = self._expand_modes([np.pad(model._zeros, (0, n)) for model, n in zip(models, padding)])
            self._gain = self._expand_modes([model._gain for model in models])
            self._state_factors = np.array([np.pad(model._state_factor, ((0, n), (0, n))) for model, n in zip(models, padding)], dtype=self.dtype)

    def _expand_modes(self, parameters):
        # Retain scalar coefficients for a shared filter and gather mode-dependent ones once.
        if self._mode_indices is None:
            return parameters[0]
        return np.take(np.stack(parameters, axis=-1), self._mode_indices, axis=-1)

    def _set_ar_predictor(self, order):
        # Use the conditional predictor for the available history, capped at each fitted order.
        coefficients = np.zeros((len(self._filters), order))
        gains = np.empty(len(self._filters))
        for i, model in enumerate(self._filters.values()):
            length = min(order, model.history_length)
            coefficients[i, :length] = model._coefficients[length, :length][::-1]
            gains[i] = model._gains[length]

        # Cache the full-size predictor until the history length changes.
        self._predictor = self._expand_modes(coefficients)
        self._gain = self._expand_modes(gains)

    def fitted_temporal_psd(self, frequencies, mode=None):
        '''Evaluate the fitted two-sided temporal power spectral density in inverse Hz.

        Parameters
        ----------
        frequencies : array_like
            The temporal frequencies in Hz.
        mode : scalar, optional
            The value assigned by `temporal_modes`. Omit for a shared spectrum.

        Returns
        -------
        ndarray
            The temporal power spectral density normalized to unit integral.
        '''
        # Select a fitted spectrum without building a space-time cube.
        if mode not in self._filters:
            raise ValueError('Specify a mode value used by the temporal filters.')
        return self._filters[mode].power_spectral_density(frequencies)

    def _transform_history(self, history):
        # Store the most recent supplied screen first, in the same normalization as the innovations.
        if history is None:
            return []

        # A tolerance-based fit may select an order shorter than the supplied history.
        spectra = []
        for screen in islice(reversed(history), self.history_length):
            if screen.grid != self.input_grid or not screen.is_scalar_field or np.iscomplexobj(screen):
                raise ValueError('Each initial screen must be a real scalar Field on the input grid.')
            spectra.append(fft.rfftn(np.asarray(screen.shaped, dtype=self.dtype), norm='ortho'))

        return spectra

    def _draw_spectrum(self):
        # Draw independent real and imaginary parts with half the power each.
        ny, nx = self.input_grid.shape
        spectrum = np.empty(self._amplitude.shape, dtype=np.result_type(self.dtype, np.complex64))
        self.rng.standard_normal(dtype=self.dtype, out=spectrum.view(self.dtype))
        spectrum *= self._amplitude

        # Enforce Hermitian symmetry on the zero and Nyquist columns.
        for column in (0, nx // 2) if nx % 2 == 0 else (0,):
            spectrum[(ny // 2 + 1):, column] = spectrum[1:(ny + 1) // 2, column][::-1].conj()
            spectrum[0, column] = np.sqrt(2) * spectrum[0, column].real
            if ny % 2 == 0:
                spectrum[ny // 2, column] = np.sqrt(2) * spectrum[ny // 2, column].real

        return spectrum

    def reset(self, make_independent_realization=False):
        '''Reset the generator to the start of the sequence.

        Parameters
        ----------
        make_independent_realization : boolean
            Start an independent realization if True. Otherwise replay the
            current realization. The supplied initial history is always kept.
        '''
        # Preserve the start of the current random stream for repeatable resets.
        if make_independent_realization:
            self._original_rng = copy.deepcopy(self.rng)
        self.rng = copy.deepcopy(self._original_rng)

        # The AR predictor conditions on the available history as it fills up.
        if self.method == 'ar':
            self._history = deque(self._initial_history, maxlen=self.history_length)
            self._set_ar_predictor(len(self._history))
            return

        # Draw correlated stationary filter states independently for each Fourier mode.
        noise = np.stack([self._draw_spectrum() for _ in range(self.history_length)])
        if self._mode_indices is None:
            self._states = np.einsum('ij,jyx->iyx', self._state_factors[0], noise)
        else:
            # Expand one row at a time to keep temporary storage linear in the filter order.
            self._states = np.empty_like(noise)
            for i, state in enumerate(self._states):
                weights = self._state_factors[:, i, :][self._mode_indices]
                np.einsum('yxj,jyx->yx', weights, noise, out=state)

    def __iter__(self):
        return self

    def generate(self, num_screens):
        '''Return an iterator over the next `num_screens` phase screens.

        Parameters
        ----------
        num_screens : int
            The number of consecutive screens to generate.

        Returns
        -------
        iterator
            The requested phase screens, generated one at a time.
        '''
        # Consume the same stream as repeated calls to next().
        return islice(self, num_screens)

    def __next__(self):
        '''Generate the next phase screen as a real Field on the input grid.
        '''
        # Generate the innovation directly in Fourier space.
        spectrum = self._draw_spectrum()

        if self.method == 'ar':
            # Accumulate in double precision to avoid cancellation for steep temporal spectra.
            order = len(self._history)
            prediction = spectrum.astype(np.complex128, copy=False)
            prediction *= self._gain
            for coefficient, previous in zip(self._predictor, self._history):
                prediction += coefficient * previous
            spectrum = prediction.astype(spectrum.dtype, copy=False)
            self._history.appendleft(spectrum)

            # Increase the prediction order during stationary startup.
            if order < self.history_length:
                self._set_ar_predictor(order + 1)
        else:
            # Advance the cascade with one state per section and Fourier mode.
            spectrum *= self._gain
            for pole, zero, state in zip(self._poles, self._zeros, self._states):
                spectrum += state
                state *= zero
                state += (pole - zero) * spectrum

        # Transform only the output spectrum, keeping the history in Fourier space.
        screen = fft.irfftn(spectrum, s=self.input_grid.shape, axes=(-2, -1), norm='ortho')
        return Field(screen.ravel(), self.input_grid)
