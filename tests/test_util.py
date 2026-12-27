import importlib
import numpy as np
import os
import pytest
from hcipy import *
from hcipy._math.backends import to_numpy

def test_grid_io():
    grid1 = make_pupil_grid(128)
    grid2 = CartesianGrid(SeparatedCoords(grid1.separated_coords))
    grid3 = grid1.as_('polar')

    grids = [grid1, grid2, grid3]
    formats = ['asdf', 'fits', 'fits.gz', 'pkl', 'pickle']
    filenames = ['grid_test.' + fmt for fmt in formats]

    for g in grids:
        for fmt, fname in zip(formats, filenames):
            write_fmt = 'pickle' if fmt in ('pkl', 'pickle') else None
            write_grid(g, fname, fmt=write_fmt)
            new_grid = read_grid(fname, fmt=write_fmt)

            assert hash(g) == hash(new_grid)

            os.remove(fname)

def test_field_io():
    grid = make_pupil_grid(128)
    field = make_circular_aperture(1)(grid)

    formats = ['asdf', 'fits', 'fits.gz', 'pkl', 'pickle']
    filenames = ['field_test.' + fmt for fmt in formats]

    for fmt, fname in zip(formats, filenames):
        write_fmt = 'pickle' if fmt in ('pkl', 'pickle') else None
        write_field(field, fname, fmt=write_fmt)
        new_field = read_field(fname, fmt=write_fmt)

        assert np.allclose(field, new_field)
        assert hash(field.grid) == hash(new_field.grid)

        os.remove(fname)

@pytest.mark.parametrize(('fmt', 'separated'), [('asdf', True), ('fits', True), ('fits', False)])
def test_new_style_field_file_io(fmt, separated, tmp_path, monkeypatch):
    import array_api_strict as xp

    field_io = importlib.import_module('hcipy.util.io')
    monkeypatch.setattr(field_io, 'Field', NewStyleField)
    grid = make_pupil_grid([4, 3], xp=np)
    if not separated:
        grid = grid.subset(np.arange(grid.size))
    values = np.arange(2 * 3 * grid.size, dtype=np.float32).reshape((2, 3, grid.size))
    if fmt == 'asdf':
        values = (values + 1j * (values + 1)).astype(np.complex64)
    field = NewStyleField(xp.asarray(values), grid)

    filename = str(tmp_path / f'field.{fmt}')
    write_field(field, filename)
    restored = read_field(filename)

    assert isinstance(restored.data, np.ndarray)
    assert restored.data.dtype.newbyteorder('=') == values.dtype
    np.testing.assert_array_equal(restored.data, values)
    assert restored.tensor_shape == (2, 3)
    assert restored.grid == grid

def test_new_style_field_pickle_io_preserves_backend(tmp_path):
    import array_api_strict as xp

    data = xp.asarray([1, 2, 3], dtype=xp.float32)
    grid = make_uniform_grid(3, 1)
    field = NewStyleField(data, grid)
    filename = str(tmp_path / 'field.pkl')
    with pytest.warns(DeprecationWarning):
        write_field(field, filename, fmt='pickle')
    with pytest.warns(DeprecationWarning):
        restored = read_field(filename, fmt='pickle')

    assert isinstance(restored, NewStyleField)
    assert restored.data.__array_namespace__() is xp
    assert restored.data.dtype == data.dtype
    np.testing.assert_array_equal(to_numpy(restored.data), to_numpy(data))
    assert restored.grid == grid

def test_mode_basis_io():
    grid = make_pupil_grid(128)
    mode_bases = [
        make_zernike_basis(20, 1, grid, 1),
        make_xinetics_influence_functions(grid, 8, 1 / 8)
    ]

    formats = ['asdf', 'fits', 'fits.gz', 'pkl', 'pickle']
    filenames = ['mode_basis_test.' + fmt for fmt in formats]

    for mode_basis in mode_bases:
        for fmt, fname in zip(formats, filenames):
            write_fmt = 'pickle' if fmt in ('pkl', 'pickle') else None
            write_mode_basis(mode_basis, fname, fmt=write_fmt)
            new_mode_basis = read_mode_basis(fname, fmt=write_fmt)

            assert hash(new_mode_basis.grid) == hash(mode_basis.grid)
            assert new_mode_basis.is_sparse == mode_basis.is_sparse

            for i in range(mode_basis.num_modes):
                assert np.allclose(mode_basis[i], new_mode_basis[i])

            os.remove(fname)


def test_finite_difference():

    grid = make_pupil_grid(16)
    surface = grid.ones()

    Dx = make_derivative_matrix(grid, axis='x')
    Dy = make_derivative_matrix(grid, axis='y')

    surface_dx = Dx.dot(surface)
    surface_dy = Dy.dot(surface)

    assert abs(np.median(surface_dx)) < 1e-10
    assert abs(np.median(surface_dy)) < 1e-10

    laplacian = make_laplacian_matrix(grid)
    surface_lap = laplacian.dot(surface)
    assert abs(np.median(surface_lap)) < 1e-10

    # Test if numpy array is handled correctly b
    laplacian_kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
    laplacian_operator = generate_convolution_matrix(grid, laplacian_kernel)
    surface_lap = laplacian_operator.dot(surface)
    assert abs(np.median(surface_lap)) < 1e-10

def test_poisson():
    num_trials = 100
    num_runs = 100000
    lam = 100.0
    sigma = np.sqrt(lam / num_trials)

    lam_realization = large_poisson(lam * np.ones((num_trials, num_runs)), thresh=1e6)

    assert (np.std(np.mean(lam_realization, axis=0) - lam) - sigma) / sigma < 1e-2

    num_trials = 100
    num_runs = 100000
    lam = 10000000.0
    sigma = np.sqrt(lam / num_trials)

    lam_realization = large_poisson(lam * np.ones((num_trials, num_runs)), thresh=1e6)

    assert (np.std(np.mean(lam_realization, axis=0) - lam) - sigma) / sigma < 1e-2

def test_gamma():
    num_trials = 100
    num_runs = 100000
    lam = 100.0
    theta = 1 / 10.0
    mean = lam * theta
    sigma = np.sqrt(lam * theta**2 / num_trials)

    lam_realization = large_gamma(lam * np.ones((num_trials, num_runs)), theta, thresh=1e6)

    assert (np.std(np.mean(lam_realization, axis=0) - mean) - sigma) / sigma < 1e-2

    num_trials = 100
    num_runs = 100000
    lam = 10000000.0
    theta = 1 / 10.0

    mean = lam * theta
    sigma = np.sqrt(lam * theta**2 / num_trials)

    lam_realization = large_gamma(lam * np.ones((num_trials, num_runs)), theta, thresh=1e6)

    assert (np.std(np.mean(lam_realization, axis=0) - mean) - sigma) / sigma < 1e-2

def test_emccd_noise():
    photo_electron_flux = 1000.0
    read_noise = 0
    emgain = 500

    num_trials = 100
    num_runs = 100000

    sigma = np.sqrt(2 * photo_electron_flux / num_trials)
    noise = make_emccd_noise(photo_electron_flux * np.ones((num_trials, num_runs)), read_noise, emgain)

    assert abs(np.std(np.mean(noise, axis=0) / emgain - photo_electron_flux) - sigma) / sigma < 1e-2

@pytest.mark.parametrize('time', [
    pytest.param(0, id='short term'),
    pytest.param(10, id='long term'),
])
def test_state_space_dynamics_stationary_distribution(time):
    ar_coeffs = np.array([0.5, -0.3])
    noise_variance = 0.01
    dt = 0.01
    A, B, C = ar_to_state_space(ar_coeffs, noise_variance, dt)

    samples = []
    for i in range(1000):
        dynamics = StateSpaceDynamics(A, B, C, seed=i)
        dynamics.evolve_until(time)
        samples.append(dynamics.state)

    samples = np.array(samples)
    empirical_cov = np.cov(samples.T)

    dynamics = StateSpaceDynamics(A, B, C)
    theoretical_cov = dynamics.stationary_covariance

    relative_error = np.linalg.norm(empirical_cov - theoretical_cov) / np.linalg.norm(theoretical_cov)
    assert relative_error < 0.1

def test_state_space_dynamics_explicit_initial_state():
    ar_coeffs = np.array([0.5, -0.3])
    noise_variance = 0.01
    dt = 0.01
    A, B, C = ar_to_state_space(ar_coeffs, noise_variance, dt)

    initial_state = np.array([0.1, 0.2])
    dynamics = StateSpaceDynamics(A, B, C, initial_state=initial_state, seed=42)

    assert np.allclose(dynamics.state, initial_state)

def test_state_space_dynamics_backwards_evolution():
    ar_coeffs = np.array([0.5, -0.3])
    noise_variance = 0.01
    dt = 0.01
    A, B, C = ar_to_state_space(ar_coeffs, noise_variance, dt)

    dynamics = StateSpaceDynamics(A, B, C, seed=42)
    dynamics.evolve_until(1.0)

    with pytest.raises(ValueError):
        dynamics.evolve_until(0.5)

def test_ar_to_state_space():
    ar_coeffs = np.array([0.5, -0.3])
    noise_variance = 0.01
    dt = 0.01
    A, B, C = ar_to_state_space(ar_coeffs, noise_variance, dt)

    # Check stability (all eigenvalues should have negative real parts)
    eigenvalues = np.linalg.eigvals(A)
    assert all(np.real(eigenvalues) < 0)

    # Check shapes
    assert A.shape == (2, 2)
    assert B.shape == (2, 1)
    assert C.shape == (1, 2)

    # Check that C selects first state
    assert np.allclose(C, np.array([[1, 0]]))

    # Check that noise goes to first state
    assert B[0, 0] > 0
    assert B[1, 0] == 0

def test_make_random_state_space():
    A = make_random_state_space(n_states=4, bandwidth=2.0, seed=42)

    eigenvalues = np.linalg.eigvals(A)
    assert all(np.real(eigenvalues) < 0)

def test_make_continuous_time_companion():
    poles = np.array([-0.5, -0.3])
    A, C = make_continuous_time_companion_matrix(poles)

    eigenvalues = np.linalg.eigvals(A)
    eigenvalues_sorted = np.sort(np.real(eigenvalues))
    poles_sorted = np.sort(poles)

    assert np.allclose(eigenvalues_sorted, poles_sorted)
    assert C.shape == (1, 2)
    assert np.allclose(C, np.array([[1, 0]]))

@pytest.mark.parametrize('factory_cls,kwargs', [
    pytest.param(SpectralNoiseFactoryFFT, {}, id='fft'),
    pytest.param(SpectralNoiseFactoryMultiscale, {'oversampling': 1}, id='multiscale'),
])
@pytest.mark.parametrize('shift', [
    pytest.param([0.35, 0], id='x'),
    pytest.param([0, 0.35], id='y'),
])
def test_spectral_noise_shift(factory_cls, kwargs, shift):
    grid = make_uniform_grid((15, 11), (1.5, 1.1))
    psd = power_spectral_density_von_karman(0.1, 10)

    factory = factory_cls(psd, grid, **kwargs)
    noise = factory.make_random(seed=0)

    shift = np.array(shift) * grid.delta
    unshifted = noise()
    shifted = noise.shifted(shift)()
    reference = FourierShift(grid, shift).forward(unshifted)

    assert np.allclose(shifted, reference, rtol=1e-10, atol=1e-10)
