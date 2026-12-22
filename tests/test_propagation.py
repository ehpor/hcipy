import numpy as np
from hcipy import *
import scipy.special
import pytest

def test_fraunhofer_propagation_circular():
    for num_pix in [512, 1024]:
        pupil_grid = make_pupil_grid(num_pix)
        focal_grid = make_focal_grid(16, 8)

        ind = focal_grid.closest_to((0, 0))

        for diameter in [1, 0.7]:
            aperture = evaluate_supersampled(make_circular_aperture(diameter), pupil_grid, 8)

            for focal_length in [1, 0.8]:
                prop = FraunhoferPropagator(pupil_grid, focal_grid, focal_length=focal_length)

                for wavelength in [1, 0.5]:
                    wf = Wavefront(aperture, wavelength)
                    img = prop(wf).electric_field
                    img /= img[np.argmax(np.abs(img))]

                    x = focal_grid.as_('polar').r * np.pi / wavelength * diameter / focal_length
                    x[ind] = 1
                    reference = 2 * scipy.special.jv(1, x) / x
                    reference[ind] = 1

                    if num_pix == 512:
                        assert np.abs(img - reference).max() < 3e-5
                    elif num_pix == 1024:
                        assert np.abs(img - reference).max() < 1e-5
                    else:
                        # This should never happen.
                        assert False

def test_fraunhofer_propagation_rectangular():
    for num_pix in [512, 1024]:
        pupil_grid = make_pupil_grid(num_pix)
        focal_grid = make_focal_grid(16, 8)

        for size in [[1, 1], [0.75, 1], [0.75, 0.75]]:
            aperture = evaluate_supersampled(make_rectangular_aperture(size), pupil_grid, 8)

            for focal_length in [1, 1.3]:
                prop = FraunhoferPropagator(pupil_grid, focal_grid, focal_length=focal_length)

                for wavelength in [1, 0.8]:
                    wf = Wavefront(aperture, wavelength)
                    img = prop(wf).electric_field
                    img /= img[np.argmax(np.abs(img))]

                    k_x, k_y = np.array(size) / wavelength / focal_length
                    reference = (np.sinc(k_x * focal_grid.x) * np.sinc(k_y * focal_grid.y))

                    if num_pix == 512:
                        assert np.abs(img - reference).max() < 5e-5
                    elif num_pix == 1024:
                        assert np.abs(img - reference).max() < 2e-5
                    else:
                        # This should never happen.
                        assert False

def test_closest_fft_wavelength():
    num_pix, num_pix2 = 512, 1024
    dx, dxp = 10.0 / num_pix, 0.025
    f = 1000.0

    pupil_grid = CartesianGrid(RegularCoords([dx, dx], [num_pix, num_pix], [-dx * num_pix / 2, -dx * num_pix / 2]))
    focal_grid = CartesianGrid(RegularCoords([dxp, dxp], [num_pix2, num_pix2], [-dxp * num_pix2 / 2, -dxp * num_pix2 / 2]))
    prop = FraunhoferPropagator(pupil_grid, focal_grid, focal_length=f)

    b = f / (dx * dxp)
    zp_min = max(num_pix, num_pix2)

    # A scalar input returns a scalar.
    wavelength = prop.closest_fft_wavelength(5.5e-4)
    assert isinstance(wavelength, float)
    assert np.isclose(wavelength, np.round(b * 5.5e-4) / b)

    # An array input returns an array of the same shape.
    targets = np.array([5.0e-4, 5.5e-4, 6.0e-4, 4.5e-4])
    wavelengths = prop.closest_fft_wavelength(targets)
    assert isinstance(wavelengths, np.ndarray)
    assert wavelengths.shape == targets.shape
    assert np.allclose(wavelengths, np.maximum(np.round(b * targets), zp_min) / b)

    # The returned wavelength is the closest native FFT grid.
    for target in np.linspace(5.1e-4, 6.5e-4, 10):
        wavelength = prop.closest_fft_wavelength(target)
        uv_grid = focal_grid.scaled(2 * np.pi / (f * wavelength))
        assert is_fft_grid(uv_grid, pupil_grid)
        assert isinstance(make_fourier_transform(pupil_grid, uv_grid), FastFourierTransform)

        # No closer wavelength that is a native FFT grid exists.
        for k in range(max(zp_min, int(np.floor(b * target)) - 5), int(np.ceil(b * target)) + 6):
            candidate = k / b
            if abs(candidate - target) >= abs(wavelength - target):
                continue
            uv_candidate = focal_grid.scaled(2 * np.pi / (f * candidate))
            assert not is_fft_grid(uv_candidate, pupil_grid)

    # Wavelengths that would round below the minimum are clamped to it.
    assert np.isclose(prop.closest_fft_wavelength(4.5e-4), zp_min / b)
    assert np.isclose(prop.closest_fft_wavelength(4.99e-4), zp_min / b)

    # An anisotropic grid with a consistent delta product works as well.
    pupil_aniso = CartesianGrid(RegularCoords([0.02, 0.03], [256, 512], [0, 0]))
    focal_aniso = CartesianGrid(RegularCoords([1.0, 2.0 / 3.0], [256, 512], [0, 0]))
    prop_aniso = FraunhoferPropagator(pupil_aniso, focal_aniso, focal_length=500.0)
    assert prop_aniso.closest_fft_wavelength([1e-3, 2e-3]).shape == (2,)

    # A delta product that is not equal over the axes raises a ValueError.
    focal_inconsistent = CartesianGrid(RegularCoords([0.05, 0.05], [512, 1024], [0, 0]))
    prop_bad = FraunhoferPropagator(pupil_aniso, focal_inconsistent, focal_length=500.0)
    with pytest.raises(ValueError):
        prop_bad.closest_fft_wavelength(1e-3)

@pytest.mark.parametrize('propagator', [FresnelPropagator, AngularSpectrumPropagator])
@pytest.mark.parametrize('number_of_pixels', [
    pytest.param(512),
    pytest.param(1024, marks=pytest.mark.slow)
])
@pytest.mark.parametrize('wavelength', [
    pytest.param(500e-9),
    pytest.param(700e-9, marks=pytest.mark.slow)
])
@pytest.mark.parametrize('a, b', [
    pytest.param(0.001, 0.001),
    pytest.param(0.0015, 0.001, marks=pytest.mark.slow)
])
@pytest.mark.parametrize('relative_distance,error_threshold', [
    pytest.param(0.2, 0.02),
    pytest.param(1, 0.01, marks=pytest.mark.slow),
    pytest.param(5, 0.01)
])
def test_nearfield_propagation_rectangular(propagator, number_of_pixels, wavelength, a, b, relative_distance, error_threshold):
    wavenumber = 2 * np.pi / wavelength

    pupil_grid = make_pupil_grid(number_of_pixels, [16 * a, 16 * b])
    threshold_distance = np.min(pupil_grid.delta * np.array([16 * a, 16 * b]) / wavelength)
    distance = relative_distance * threshold_distance

    prop_pos = propagator(pupil_grid, distance, num_oversampling=2)
    prop_neg = propagator(pupil_grid, -distance, num_oversampling=2)

    aperture = evaluate_supersampled(make_rectangular_aperture([2 * a, 2 * b]), pupil_grid, 2)

    img_forward = prop_pos.forward(Wavefront(aperture, wavelength)).intensity
    img_backward = prop_pos.backward(Wavefront(aperture, wavelength)).intensity

    img_forward_neg = prop_neg.forward(Wavefront(aperture, wavelength)).intensity
    img_backward_neg = prop_neg.forward(Wavefront(aperture, wavelength)).intensity

    assert np.allclose(img_forward, img_backward_neg)
    assert np.allclose(img_backward, img_forward_neg)

    def generate_reference_field(reference_grid):
        w_x1 = np.sqrt(2 / (distance * wavelength)) * (reference_grid.x - a)
        w_x2 = np.sqrt(2 / (distance * wavelength)) * (reference_grid.x + a)
        w_y1 = np.sqrt(2 / (distance * wavelength)) * (reference_grid.y - b)
        w_y2 = np.sqrt(2 / (distance * wavelength)) * (reference_grid.y + b)

        fresnel = scipy.special.fresnel

        ssa_x1, csa_x1 = fresnel(w_x1)
        ssa_x2, csa_x2 = fresnel(w_x2)
        ssa_y1, csa_y1 = fresnel(w_y1)
        ssa_y2, csa_y2 = fresnel(w_y2)

        F_x1 = csa_x1 + 1j * ssa_x1
        F_x2 = csa_x2 + 1j * ssa_x2
        F_y1 = csa_y1 + 1j * ssa_y1
        F_y2 = csa_y2 + 1j * ssa_y2

        reference = (F_x2 - F_x1) * (F_y2 - F_y1)
        reference *= -1j * np.exp(1j * wavenumber * distance) / 2
        reference *= np.exp(1j * wavenumber * (reference_grid.x**2 + reference_grid.y**2) / (2 * distance))
        reference = np.abs(Field(reference, reference_grid))**2

        return reference

    reference_image = evaluate_supersampled(generate_reference_field, pupil_grid, 2)

    img_forward = subsample_field(img_forward, 8)
    img_backward = subsample_field(img_backward, 8)
    reference_image = subsample_field(reference_image, 8)

    absolute_error_forward = np.abs(img_forward - reference_image).max()
    assert absolute_error_forward < error_threshold

    absolute_error_backward = np.abs(img_backward - reference_image).max()
    assert absolute_error_backward < error_threshold


@pytest.mark.parametrize('refractive_index', [1, 1.5, 2])
@pytest.mark.parametrize('relative_distance', [0.2, 1.2, 5])
@pytest.mark.parametrize('direction', ['forward', 'backward'])
@pytest.mark.parametrize('sign', [-1, 1])
def test_fresnel_propagation_refractive_index(refractive_index, relative_distance, direction, sign):
    grid = make_pupil_grid(64, 0.004)
    wavelength = 1e-6
    field = np.exp(-(grid.x**2 + grid.y**2) / (0.0002**2))
    threshold_distance = grid.delta[0] * 0.004 / wavelength
    distance = sign * relative_distance * threshold_distance

    # A homogeneous medium has the same propagation kernel as vacuum at lambda / n.
    medium = FresnelPropagator(grid, distance, refractive_index=refractive_index)
    vacuum = FresnelPropagator(grid, distance)
    actual = getattr(medium, direction)(Wavefront(field, wavelength))
    expected = getattr(vacuum, direction)(Wavefront(field, wavelength / refractive_index))

    np.testing.assert_allclose(actual.electric_field, expected.electric_field, rtol=1e-8, atol=1e-12)
    assert actual.wavelength == wavelength


def test_fresnel_propagation_dispersive_refractive_index():
    grid = make_pupil_grid(64, 0.004)
    wavelength = 1e-6
    field = np.exp(-(grid.x**2 + grid.y**2) / (0.0002**2))
    evaluated_wavelengths = []

    def refractive_index(wavelength):
        evaluated_wavelengths.append(wavelength)
        return 1 + 5e5 * wavelength

    medium = FresnelPropagator(grid, 1, refractive_index=refractive_index)
    actual = medium(Wavefront(field, wavelength))
    expected = FresnelPropagator(grid, 1)(Wavefront(field, wavelength / 1.5))

    np.testing.assert_allclose(actual.electric_field, expected.electric_field, rtol=1e-8, atol=1e-12)
    assert evaluated_wavelengths == [wavelength]
    assert actual.wavelength == wavelength


@pytest.mark.parametrize('distance', [0.05, 1])
@pytest.mark.parametrize('refractive_index', [1.5, 1.5 + 1e-8j])
def test_fresnel_propagation_gaussian_in_medium(distance, refractive_index):
    grid = make_pupil_grid(64, 0.004)
    wavelength = 1e-6
    waist = 0.0004
    r_squared = grid.x**2 + grid.y**2
    field = np.exp(-r_squared / waist**2)
    actual = FresnelPropagator(grid, distance, refractive_index=refractive_index)(Wavefront(field, wavelength))

    # Analytic paraxial propagation of a Gaussian waist on the infinite plane.
    wavenumber = 2 * np.pi / (wavelength / refractive_index)
    width_squared = waist**2 + 2j * distance / wavenumber
    expected = waist**2 / width_squared * np.exp(1j * wavenumber * distance - r_squared / width_squared)
    relative_error = np.linalg.norm(actual.electric_field - expected) / np.linalg.norm(expected)

    # Allow for the finite grid and the default averaging of the propagation kernel.
    assert relative_error < 0.003

@pytest.mark.parametrize('propagator', [FresnelPropagator, AngularSpectrumPropagator])
@pytest.mark.parametrize('relative_distance', [0.5, 2])
def test_nearfield_propagation_negative_distance(propagator, relative_distance):
    wavelength = 500e-9
    size = 16e-3

    pupil_grid = make_pupil_grid(128, size)

    # The propagators switch from transfer function to impulse response at this distance.
    threshold_distance = np.min(pupil_grid.delta) * size / wavelength
    distance = relative_distance * threshold_distance

    # Use a converging beam, as a field with a flat phase has the same intensity
    # after propagating forwards and backwards.
    aperture = evaluate_supersampled(make_circular_aperture(size / 4), pupil_grid, 2)
    phase = -np.pi * pupil_grid.as_('polar').r**2 / (wavelength * 4 * threshold_distance)
    wf = Wavefront(aperture * np.exp(1j * phase), wavelength)

    prop_pos = propagator(pupil_grid, distance)
    prop_neg = propagator(pupil_grid, -distance)

    assert np.allclose(prop_neg.forward(wf).electric_field, prop_pos.backward(wf).electric_field)
    assert np.allclose(prop_neg.backward(wf).electric_field, prop_pos.forward(wf).electric_field)
