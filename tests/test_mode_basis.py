from hcipy import *
from hcipy.mode_basis.disk_harmonic import get_disk_harmonic_orders_sorted
from hcipy.mode_basis.zernike import _keystone_geometry
import numpy as np
import scipy
import pytest

def test_zernike_modes():
    grid = make_pupil_grid(128)
    aperture_mask = make_circular_aperture(1)(grid) > 0

    modes = make_zernike_basis(200, 1, grid)

    assert np.abs(np.std(modes[0][aperture_mask])) < 2e-2

    for m in modes[1:]:
        assert np.abs(np.std(m[aperture_mask]) - 1) < 2e-2

    for i, m in enumerate(modes):
        zn, zm = noll_to_zernike(i + 1)
        assert np.allclose(m, zernike(zn, zm, grid=grid))

def test_zernike_indices():
    for i in range(1, 500):
        n, m = noll_to_zernike(i)
        assert i == zernike_to_noll(n, m)

    for i in range(500):
        n, m = ansi_to_zernike(i)
        assert i == zernike_to_ansi(n, m)

def test_zernike_ansi_starting_mode():
    grid = make_pupil_grid(32)
    piston = zernike(0, 0, grid=grid)

    assert ansi_to_zernike(0) == (0, 0)
    assert zernike_to_ansi(0, 0) == 0

    for ansi in [False, True]:
        basis = make_zernike_basis(3, 1, grid, ansi=ansi)
        assert np.allclose(basis[0], piston)

    basis_without_piston = make_zernike_basis(3, 1, grid, starting_mode=2)
    assert not np.allclose(basis_without_piston[0], piston)

    basis_without_piston = make_zernike_basis(3, 1, grid, starting_mode=1, ansi=True)
    assert not np.allclose(basis_without_piston[0], piston)

def test_hexike_modes():
    grid = make_pupil_grid(128)
    aperture_mask = make_hexagonal_aperture(1)(grid) > 0

    num_modes = 2 + 3 + 4 + 5 + 6
    modes = make_hexike_basis(grid, num_modes, 1)

    assert abs(np.std(modes[0][aperture_mask])) < 2e-2

    for m in modes[1:]:
        assert abs(np.std(m[aperture_mask]) - 1) < 2e-2

    for i, m in enumerate(modes):
        zn, zm = noll_to_zernike(i + 1)
        assert np.allclose(m, hexike(zn, zm, 1, grid=grid))

def test_keystone_modes():
    grid = make_pupil_grid(128, 6)
    keystone_angle = np.pi / 2
    aperture_mask = make_wedge_aperture(3.05, 6, 60, 0.05)(grid.rotated(-keystone_angle)) > 0

    num_modes = 2 + 3 + 4 + 5
    modes = make_keystone_basis(grid, num_modes, 3.05, 6, 60, 0.05, keystone_angle)

    assert np.all(modes.transformation_matrix[~aperture_mask] == 0)

    area = 3.4209428985748556
    gram_matrix = modes.transformation_matrix.T @ (modes.transformation_matrix * grid.weights) / area
    assert np.allclose(gram_matrix, np.eye(num_modes), atol=1e-12)

    assert abs(np.std(modes[0][aperture_mask])) < 2e-2

    for mode in modes[1:]:
        assert abs(np.std(mode[aperture_mask]) - 1) < 2e-2

def test_keystone_rank_deficient():
    grid = make_pupil_grid(3, 6)
    cache = {}

    for _ in range(2):
        with pytest.raises(ValueError, match='not supported by this grid'):
            make_keystone_basis(grid, 8, 3.05, 6, 60, 0.05, cache=cache)

@pytest.mark.parametrize('inner_diameter, outer_diameter, message', [
    (-1, 6, 'inner_diameter must be non-negative'),
    (6, 2, 'outer_diameter must be larger than inner_diameter')
])
def test_keystone_diameter_validation(inner_diameter, outer_diameter, message):
    grid = make_pupil_grid(8, 6)

    with pytest.raises(ValueError, match=message):
        make_keystone_basis(grid, 1, inner_diameter, outer_diameter, 60, 0.05)

@pytest.mark.parametrize('angle_width', [0, 361])
def test_keystone_angle_validation(angle_width):
    grid = make_pupil_grid(8, 6)

    with pytest.raises(ValueError, match='angle_width must be larger than zero and at most 360 degrees'):
        make_keystone_basis(grid, 1, 3.05, 6, angle_width, 0.05)

def test_keystone_spider_width_validation():
    grid = make_pupil_grid(8, 6)

    with pytest.raises(ValueError, match='spider_width must be non-negative'):
        make_keystone_basis(grid, 1, 3.05, 6, 60, -0.05)

@pytest.mark.parametrize('parameters, expected_area, expected_centroid_radius', [
    ((2, 6, 60, 0), 4.1887902047863905, 2.0690142601946393),
    ((2, 6, 60, 1.5), 1.2339921311218038, 2.4753899378819586),
    ((2, 6, 180, 1.5), 9.457835635644885, 1.7071801358577754),
    ((0, 6, 240, 2.5), 11.572604503974347, 1.469859085530058),
    ((2, 6, 240, 1.5), 13.646625840431275, 1.2444867175582508)
])
def test_keystone_geometry(parameters, expected_area, expected_centroid_radius):
    area, centroid_radius, _ = _keystone_geometry(*parameters)

    assert np.allclose(area, expected_area)
    assert np.allclose(centroid_radius, expected_centroid_radius)

def test_keystone_overlapping_spiders():
    grid = make_pupil_grid(128, 6)
    aperture_mask = make_wedge_aperture(2, 6, 60, 1.5)(grid) > 0
    modes = make_keystone_basis(grid, 8, 2, 6, 60, 1.5)

    assert np.any(aperture_mask)
    assert np.all(modes.transformation_matrix[~aperture_mask] == 0)

def test_zernike_ansi_noll():
    grid = make_pupil_grid(64)

    for index in [1, 4, 5, 6]:
        mode_ansi = zernike_ansi(index)(grid)

        n, m = ansi_to_zernike(index)
        mode_nm = zernike(n, m)(grid)

        assert np.allclose(mode_ansi, mode_nm)

        mode_noll = zernike_noll(index)(grid)

        n, m = noll_to_zernike(index)
        mode_nm = zernike(n, m)(grid)

        assert np.allclose(mode_noll, mode_nm)

def test_hexike_ansi_noll():
    grid = make_pupil_grid(64)

    for index in [1, 4, 5, 6]:
        mode_ansi = hexike_ansi(index, 1)(grid)

        n, m = ansi_to_zernike(index)
        mode_nm = hexike(n, m, 1)(grid)

        assert np.allclose(mode_ansi, mode_nm)

        mode_noll = hexike_noll(index, 1)(grid)

        n, m = noll_to_zernike(index)
        mode_nm = hexike(n, m, 1)(grid)

        assert np.allclose(mode_noll, mode_nm)

def test_keystone_ansi_noll():
    grid = make_pupil_grid(64, 6)

    for index in [1, 4, 5, 6]:
        mode_ansi = keystone_ansi(index, 3.05, 6, 60, 0.05, np.pi / 2)(grid)

        n, m = ansi_to_zernike(index)
        mode_nm = keystone(n, m, 3.05, 6, 60, 0.05, np.pi / 2, grid=grid)

        assert np.allclose(mode_ansi, mode_nm)

        mode_noll = keystone_noll(index, 3.05, 6, 60, 0.05, np.pi / 2)(grid)

        n, m = noll_to_zernike(index)
        mode_nm = keystone(n, m, 3.05, 6, 60, 0.05, np.pi / 2)(grid)

        assert np.allclose(mode_noll, mode_nm)

def test_hexike_cache():
    grid = make_pupil_grid(64)
    circum_diameter = 1
    n = 2
    m = 2

    cache = {}
    basis = make_hexike_basis(grid, 20, circum_diameter, cache=cache)

    m1 = hexike(n, m, circum_diameter, grid=grid, cache=cache)
    m2 = basis[zernike_to_noll(n, m) - 1]

    assert np.allclose(m1, m2)

def test_keystone_cache():
    grid = make_pupil_grid(64, 6)
    n = 2
    m = 2

    cache = {}
    basis = make_keystone_basis(grid, 20, 3.05, 6, 60, 0.05, np.pi / 2, cache)

    m1 = keystone(n, m, 3.05, 6, 60, 0.05, np.pi / 2, grid=grid, cache=cache)
    m2 = basis[zernike_to_noll(n, m) - 1]

    assert np.allclose(m1, m2)

def test_zernike_cache():
    grid = make_pupil_grid(64)
    circum_diameter = 1
    n = 2
    m = 2

    cache = {}
    basis = make_zernike_basis(20, circum_diameter, grid, cache=cache)

    m1 = zernike(n, m, circum_diameter, grid=grid, cache=cache)
    m2 = basis[zernike_to_noll(n, m) - 1]

    assert np.allclose(m1, m2)

def test_zernike_separated_polar():
    r = np.array([0, 0.25, 0.5, 1])
    theta = np.array([0, 1, 2])
    grid = PolarGrid(SeparatedCoords([r, theta]))

    for recurrence in ['andersen', 'chong']:
        for n, m in [(4, 0), (5, 1), (6, 0), (6, 2)]:
            mode = zernike(n, m, grid=grid, recurrence_relationship=recurrence)

            assert np.all(np.isfinite(mode))

    with pytest.raises(NotImplementedError):
        zernike(4, 0, grid=grid, recurrence_relationship='not_a_recurrence')

def test_radial_zernike():
    grid = make_pupil_grid(32)
    R = grid.as_('polar').r

    num_radial_max = 16
    indices = zernike_radial_indices(num_radial_max)

    cache_andersen = {}
    cache_chong = {}
    mask = make_circular_aperture(1)(grid) > 0
    for k in range(num_radial_max):
        n, m = indices[k]
        z_r_andersen = zernike_radial(n, m, 2 * R, cache_andersen, 'andersen')
        z_r_chong = zernike_radial(n, m, 2 * R, cache_chong, 'chong')
        assert np.allclose(z_r_andersen[mask], z_r_chong[mask])

@pytest.mark.parametrize('recurrence_relationship', ['andersen', 'chong'])
def test_radial_zernike_at_origin(recurrence_relationship):
    def zernike_at_origin(n, m):
        """Value of the standard Zernike radial polynomial R_n^m at rho=0."""
        if m != 0 or n % 2 != 0:
            return 0
        return (-1) ** (n // 2)

    num_radial_max = 16
    indices = zernike_radial_indices(num_radial_max)

    for k in range(num_radial_max):
        n, m = indices[k]
        z_r = zernike_radial(n, m, np.array([0, ]), recurrence_relationship=recurrence_relationship)
        assert z_r == zernike_at_origin(n, m)

@pytest.mark.parametrize('bc', ['dirichlet', 'neumann'])
def test_disk_harmonic_modes(bc):
    grid = make_pupil_grid(128)
    aperture_mask = make_circular_aperture(1)(grid) > 0

    num_modes = 20

    modes = make_disk_harmonic_basis(grid, num_modes, bc=bc)

    weights = grid.weights[aperture_mask] if np.ndim(grid.weights) > 0 else grid.weights
    area = np.pi * (1 / 2)**2

    for i, m1 in enumerate(modes):
        for j, m2 in enumerate(modes):
            product = np.sum((m1 * m2)[aperture_mask] * weights) / area
            assert np.abs(product - np.eye(num_modes)[i, j]) < 1e-2

@pytest.mark.parametrize('bc', ['dirichlet', 'neumann'])
def test_disk_harmonic_normalization_resolution(bc):
    rms_values = []

    for num_pixels in [64, 256]:
        grid = make_pupil_grid(num_pixels)
        aperture_mask = make_circular_aperture(1)(grid) > 0

        mode = disk_harmonic(1, 1, bc=bc, grid=grid)

        weights = grid.weights[aperture_mask] if np.ndim(grid.weights) > 0 else grid.weights
        area = np.pi * (1 / 2)**2
        rms = np.sqrt(np.sum((mode**2)[aperture_mask] * weights) / area)

        assert np.abs(rms - 1) < 1e-2
        rms_values.append(rms)

    assert np.abs(rms_values[0] - rms_values[1]) < 1e-2

def test_disk_harmonic_neumann_constant_mode():
    grid = make_pupil_grid(64)
    aperture_mask = make_circular_aperture(1)(grid) > 0

    orders = get_disk_harmonic_orders_sorted(5, bc='neumann')
    assert orders[0] == (0, 0)
    assert disk_harmonic_energy(0, 0, bc='neumann') == 0

    mode = disk_harmonic(0, 0, bc='neumann', grid=grid)
    values = np.asarray(mode)[aperture_mask]

    assert np.allclose(values, values[0])
    assert not np.allclose(values, 0)

    weights = grid.weights[aperture_mask] if np.ndim(grid.weights) > 0 else grid.weights
    area = np.pi * (1 / 2)**2
    rms = np.sqrt(np.sum((mode**2)[aperture_mask] * weights) / area)
    assert np.abs(rms - 1) < 1e-2

    dirichlet_orders = get_disk_harmonic_orders_sorted(5, bc='dirichlet')
    assert (0, 0) not in dirichlet_orders

def test_lp_modes():
    grid = make_pupil_grid(128)

    # Test for single-mode
    modes = make_lp_modes(grid, 2.4, 0.1, return_betas=False)
    assert len(modes) == 1

    # Test orthogonality
    modes = make_lp_modes(grid, 25, 0.1, return_betas=False)
    for i, m1 in enumerate(modes):
        for j, m2 in enumerate(modes):
            product = np.real(np.sum(m1 * m2.conj() * grid.weights))
            assert np.abs(product - 1 if i == j else 0) <= 1e-2

def test_sparse_mode_basis():
    transformation_matrix = np.empty((100 * 100, 100))
    for i in range(100):
        transformation_matrix[:, i] = np.random.randn(100 * 100)
        transformation_matrix[np.random.choice(100 * 100, 80 * 100, False), i] = 0

    mode_basis_1 = ModeBasis(transformation_matrix)

    assert mode_basis_1.is_dense
    assert not mode_basis_1.is_sparse
    assert not scipy.sparse.issparse(mode_basis_1.transformation_matrix)

    mode_basis_2 = mode_basis_1.to_dense(copy=False)

    assert mode_basis_2 is mode_basis_1

    mode_basis_3 = mode_basis_1.to_dense(copy=True)

    assert mode_basis_3 is not mode_basis_1
    assert np.allclose(mode_basis_1.transformation_matrix, mode_basis_3.transformation_matrix)

    mode_basis_4 = mode_basis_1.to_sparse()

    assert mode_basis_4.is_sparse
    assert not mode_basis_4.is_dense
    assert scipy.sparse.issparse(mode_basis_4.transformation_matrix)
    assert mode_basis_4.transformation_matrix.nnz < np.prod(mode_basis_4.transformation_matrix.shape)

    mode_basis_5 = mode_basis_4.to_dense()

    assert mode_basis_5.is_dense
    assert not mode_basis_5.is_sparse
    assert np.allclose(mode_basis_1.transformation_matrix, mode_basis_5.transformation_matrix)
    assert not scipy.sparse.issparse(mode_basis_5.transformation_matrix)

def test_gaussian_laguerre_modes():
    grid = make_focal_grid(32, 4)

    p_max = 5
    l_max = 5
    mode_field_diameter = 1

    modes = make_gaussian_laguerre_basis(grid, p_max, l_max, mode_field_diameter)
    num_modes = len(modes)

    for i, m1 in enumerate(modes):
        for j, m2 in enumerate(modes):
            product = np.sum((m1.conj() * m2) * grid.weights).real
            assert np.abs(product - np.eye(num_modes)[i, j]) < 1e-6

def test_gaussian_laguerre_basis_exclusive_pmax():
    grid = make_focal_grid(16, 4)

    pmin, pmax, lmax = 1, 3, 1
    mode_field_diameter = 1

    modes = make_gaussian_laguerre_basis(grid, pmax, lmax, mode_field_diameter, pmin=pmin)
    assert len(modes) == (pmax - pmin) * (2 * lmax + 1)

    for i, li in enumerate(range(-lmax, lmax + 1)):
        for j, pi in enumerate(range(pmin, pmax)):
            index = i * (pmax - pmin) + j
            expected = gaussian_laguerre(pi, li, mode_field_diameter, grid)
            assert np.allclose(modes[index], expected)

@pytest.mark.parametrize('num_radial, num_azimuthal', [(8, 8), (7, 11)])
def test_gaussian_laguerre_separated_polar_grid(num_radial, num_azimuthal):
    radial_coords = np.linspace(0.01, 1.0, num_radial)
    azimuthal_coords = np.linspace(0, 2 * np.pi, num_azimuthal, endpoint=False)

    separated_grid = PolarGrid(SeparatedCoords([radial_coords, azimuthal_coords]))
    separated_grid.weights = 1.0

    unstructured_grid = PolarGrid(UnstructuredCoords([
        np.tile(radial_coords, num_azimuthal),
        np.repeat(azimuthal_coords, num_radial),
    ]))
    unstructured_grid.weights = 1.0

    for p, l in [(0, 0), (1, 2), (2, -1)]:
        separated_mode = gaussian_laguerre(p, l, 1, separated_grid)
        unstructured_mode = gaussian_laguerre(p, l, 1, unstructured_grid)

        assert np.allclose(separated_mode, unstructured_mode)

def test_gaussian_hermite_modes():
    grid = make_focal_grid(32, 4)

    num_modes = 50
    mode_field_diameter = 1

    modes = make_gaussian_hermite_basis(grid, num_modes, mode_field_diameter)

    for i, m1 in enumerate(modes):
        for j, m2 in enumerate(modes):
            product = np.sum((m1.conj() * m2) * grid.weights).real
            assert np.abs(product - np.eye(num_modes)[i, j]) < 1e-6

def test_gaussian_hermite_separated_cartesian_grid():
    grid = make_chebyshev_grid((7, 11))
    x, y = grid.separated_coords

    unstructured_grid = CartesianGrid(UnstructuredCoords([
        np.tile(x, len(y)),
        np.repeat(y, len(x)),
    ]), grid.weights)

    for n, m in [(0, 0), (1, 2), (3, 1)]:
        separated_mode = gaussian_hermite(n, m, 1, grid)
        unstructured_mode = gaussian_hermite(n, m, 1, unstructured_grid)

        assert np.allclose(separated_mode, unstructured_mode)

def test_gaussian_hermite_unstructured_cartesian_grid():
    grid = make_focal_grid(16, 4)
    x, y = grid.as_('cartesian').coords

    unstructured_grid = CartesianGrid(UnstructuredCoords([x, y]), grid.weights)

    for n, m in [(0, 0), (1, 2), (3, 1)]:
        regular_mode = gaussian_hermite(n, m, 1, grid)
        unstructured_mode = gaussian_hermite(n, m, 1, unstructured_grid)

        assert np.allclose(regular_mode, unstructured_mode)

def test_gaussian_hermite_polar_grid():
    grid = make_focal_grid(16, 4)

    polar_grid = grid.as_('polar')
    polar_grid.weights = grid.weights

    for n, m in [(0, 0), (1, 2), (3, 1)]:
        cartesian_mode = gaussian_hermite(n, m, 1, grid)
        polar_mode = gaussian_hermite(n, m, 1, polar_grid)

        assert np.allclose(cartesian_mode, polar_mode)

def test_fourier_modes():
    grid = make_pupil_grid(32)
    fourier_grid = make_fft_grid(grid, 1, 0.2)

    # Cosine modes
    cosine_modes = make_cosine_basis(grid, fourier_grid)
    num_modes = len(cosine_modes)

    for i, m1 in enumerate(cosine_modes):
        for j, m2 in enumerate(cosine_modes):
            product = np.sum((m1.conj() * m2) * grid.weights).real
            assert np.abs(product - np.eye(num_modes)[i, j]) < 1e-12

    # Sine modes
    sine_modes = make_sine_basis(grid, fourier_grid)
    num_modes = len(sine_modes)

    for i, m1 in enumerate(sine_modes):
        for j, m2 in enumerate(sine_modes):
            product = np.sum((m1.conj() * m2) * grid.weights).real
            assert np.abs(product - np.eye(num_modes)[i, j]) < 1e-12

    # Fourier basis
    fourier_modes = make_fourier_basis(grid, fourier_grid)
    num_modes = len(fourier_modes)

    for i, m1 in enumerate(fourier_modes):
        for j, m2 in enumerate(fourier_modes):
            product = np.sum((m1.conj() * m2) * grid.weights).real
            assert np.abs(product - np.eye(num_modes)[i, j]) < 1e-12

    # Complex Fourier basis
    complex_fourier_modes = make_complex_fourier_basis(grid, fourier_grid)
    num_modes = len(complex_fourier_modes)

    for i, m1 in enumerate(complex_fourier_modes):
        for j, m2 in enumerate(complex_fourier_modes):
            product = np.sum((m1.conj() * m2) * grid.weights).real
            assert np.abs(product - np.eye(num_modes)[i, j]) < 1e-12

def test_mode_basis_coefficients_for_cholesky():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(50, 6))
    b = rng.normal(size=50)

    mode_basis = ModeBasis(A)
    x = mode_basis.coefficients_for(b)

    assert np.allclose(x, np.linalg.lstsq(A, b, rcond=None)[0])

    dampening_factor = 0.3
    x = mode_basis.coefficients_for(b, dampening_factor=dampening_factor)
    expected = np.linalg.solve(A.T @ A + dampening_factor**2 * np.eye(A.shape[1]), A.T @ b)

    assert np.allclose(x, expected)

def test_mode_basis_coefficients_for_cholesky_complex():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(50, 6)) + 1j * rng.normal(size=(50, 6))
    b = rng.normal(size=50) + 1j * rng.normal(size=50)

    mode_basis = ModeBasis(A)
    x = mode_basis.coefficients_for(b)

    assert np.allclose(x, np.linalg.lstsq(A, b, rcond=None)[0])

    dampening_factor = 0.3
    x = mode_basis.coefficients_for(b, dampening_factor=dampening_factor)
    expected = np.linalg.solve(A.conj().T @ A + dampening_factor**2 * np.eye(A.shape[1]), A.conj().T @ b)

    assert np.allclose(x, expected)

def test_mode_basis_coefficients_for_least_squares_dense():
    rng = np.random.default_rng(2)
    A = rng.normal(size=(50, 6))
    b = rng.normal(size=50)

    mode_basis = ModeBasis(A)
    x = mode_basis.coefficients_for(b, method='least_squares')

    assert np.allclose(x, np.linalg.lstsq(A, b, rcond=None)[0])

    dampening_factor = 0.3
    x = mode_basis.coefficients_for(b, dampening_factor=dampening_factor, method='least_squares')
    expected = np.linalg.solve(A.T @ A + dampening_factor**2 * np.eye(A.shape[1]), A.T @ b)

    assert np.allclose(x, expected, atol=1e-5)

def test_mode_basis_coefficients_for_sparse():
    rng = np.random.default_rng(3)
    A = np.zeros((60, 6))
    for i in range(6):
        A[i * 10:(i + 1) * 10, i] = rng.normal(size=10)
    b = rng.normal(size=60)

    mode_basis = ModeBasis(scipy.sparse.csc_matrix(A))

    x_cholesky = mode_basis.coefficients_for(b)
    x_least_squares = mode_basis.coefficients_for(b, method='least_squares')

    expected = np.linalg.lstsq(A, b, rcond=None)[0]

    assert np.allclose(x_cholesky, expected)
    assert np.allclose(x_least_squares, expected, atol=1e-5)

    dampening_factor = 0.3
    x_cholesky = mode_basis.coefficients_for(b, dampening_factor=dampening_factor)
    x_least_squares = mode_basis.coefficients_for(b, dampening_factor=dampening_factor, method='least_squares')
    expected = np.linalg.solve(A.T @ A + dampening_factor**2 * np.eye(A.shape[1]), A.T @ b)

    assert np.allclose(x_cholesky, expected)
    assert np.allclose(x_least_squares, expected, atol=1e-5)

def test_mode_basis_coefficients_for_caches_gram_matrix():
    rng = np.random.default_rng(4)
    A = rng.normal(size=(30, 3))
    b = rng.normal(size=30)

    mode_basis = ModeBasis(A.copy())
    x1 = mode_basis.coefficients_for(b)

    assert mode_basis._gram_matrix is not None
    assert mode_basis._cholesky_factor is not None
    gram_matrix = mode_basis._gram_matrix
    cholesky_factor = mode_basis._cholesky_factor

    x2 = mode_basis.coefficients_for(b)

    assert mode_basis._gram_matrix is gram_matrix
    assert mode_basis._cholesky_factor is cholesky_factor
    assert np.allclose(x1, x2)

    new_mode = rng.normal(size=30)
    mode_basis.extend(new_mode[:, np.newaxis])

    assert mode_basis._gram_matrix is None
    assert mode_basis._cholesky_factor is None
    assert mode_basis._factor_damping_squared is None

    x3 = mode_basis.coefficients_for(b)
    expected = np.linalg.lstsq(np.column_stack((A, new_mode)), b, rcond=None)[0]

    assert np.allclose(x3, expected)

    mode_basis.transformation_matrix = A.copy()

    assert mode_basis._gram_matrix is None
    assert mode_basis._cholesky_factor is None
    assert mode_basis._factor_damping_squared is None

def test_mode_basis_coefficients_for_caches_single_cholesky_factor():
    rng = np.random.default_rng(5)
    A = rng.normal(size=(30, 3))
    b = rng.normal(size=30)

    mode_basis = ModeBasis(A)
    x0 = mode_basis.coefficients_for(b)
    factor0 = mode_basis._cholesky_factor

    assert mode_basis._factor_damping_squared == 0

    x1 = mode_basis.coefficients_for(b, dampening_factor=0.3)
    factor1 = mode_basis._cholesky_factor

    assert factor1 is not factor0
    assert mode_basis._factor_damping_squared == 0.3**2

    x2 = mode_basis.coefficients_for(b, dampening_factor=-0.3)

    assert mode_basis._cholesky_factor is factor1
    assert np.allclose(x1, x2)

    x3 = mode_basis.coefficients_for(b)

    assert mode_basis._cholesky_factor is not factor0
    assert mode_basis._factor_damping_squared == 0
    assert np.allclose(x0, x3)

def test_mode_basis_coefficients_for_cholesky_rank_deficient():
    A = np.ones((10, 2))
    b = np.ones(10)
    mode_basis = ModeBasis(A)

    with pytest.raises(np.linalg.LinAlgError):
        mode_basis.coefficients_for(b)

    dampening_factor = 1.0
    x = mode_basis.coefficients_for(b, dampening_factor=dampening_factor)
    expected = np.linalg.solve(A.T @ A + dampening_factor**2 * np.eye(A.shape[1]), A.T @ b)

    assert np.allclose(x, expected)

def test_mode_basis_coefficients_for_empty():
    mode_basis = ModeBasis(np.zeros((10, 0)))
    x = mode_basis.coefficients_for(np.ones(10))

    assert x.shape == (0,)

def test_mode_basis_coefficients_for_invalid_method():
    mode_basis = ModeBasis(np.eye(3))

    with pytest.raises(ValueError):
        mode_basis.coefficients_for(np.ones(3), method='lstsq')
