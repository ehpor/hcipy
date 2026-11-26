from hcipy import *
import numpy as np
import pytest

def test_vortex_coronagraph():
    pupil_grid = make_pupil_grid(256)
    focal_grid = make_focal_grid(4, 32)
    prop = FraunhoferPropagator(pupil_grid, focal_grid)

    aperture = make_circular_aperture(1)
    aperture = evaluate_supersampled(aperture, pupil_grid, 8)

    lyot = make_circular_aperture(0.99)
    lyot = evaluate_supersampled(lyot, pupil_grid, 8) > 1 - 1e-5

    for charge in [2, 4, 6, 8]:
        vortex = VortexCoronagraph(pupil_grid, charge)

        wf = Wavefront(aperture)
        wf.total_power = 1

        img_ref = prop(wf)

        wf = vortex(wf)
        wf.electric_field *= lyot
        img = prop(wf)

        assert img.total_power < 1e-6
        assert img.intensity.max() / img_ref.intensity.max() < 1e-8

def test_fqpm_coronagraph():
    pupil_grid = make_pupil_grid(256)
    focal_grid = make_focal_grid(4, 32)
    prop = FraunhoferPropagator(pupil_grid, focal_grid)

    aperture = make_circular_aperture(1)
    aperture = evaluate_supersampled(aperture, pupil_grid, 8)

    lyot = make_circular_aperture(0.99)
    lyot = evaluate_supersampled(lyot, pupil_grid, 8) > 1 - 1e-5

    fqpm = FQPMCoronagraph(pupil_grid)

    wf = Wavefront(aperture)
    wf.total_power = 1

    img_ref = prop(wf)

    wf = fqpm(wf)
    wf.electric_field *= lyot
    img = prop(wf)

    assert img.total_power < 1e-6
    assert img.intensity.max() / img_ref.intensity.max() < 4e-8


def test_lyot_coronagraph_with_phase_apodizer_mask():
    pupil_grid = make_pupil_grid(32)
    focal_grid = make_focal_grid(4, 16)

    phase = make_circular_aperture(1.0)(focal_grid) * 0.3
    mask = PhaseApodizer(phase)

    coro = LyotCoronagraph(pupil_grid, mask)

    assert coro.prop.get_instance_data(pupil_grid, None, 1).output_grid is focal_grid


def test_lyot_coronagraph_with_polarization_mask():
    pupil_grid = make_pupil_grid(32)
    focal_grid = make_focal_grid(4, 16)

    phase_retardation = make_circular_aperture(1.0)(focal_grid) * 0.3
    fast_axis_orientation = Field(np.zeros(focal_grid.size), focal_grid)
    mask = LinearRetarder(phase_retardation, fast_axis_orientation)

    coro = LyotCoronagraph(pupil_grid, mask)

    assert coro.prop.get_instance_data(pupil_grid, None, 1).output_grid is focal_grid


def test_vector_vortex_coronagraph():
    pupil_grid = make_pupil_grid(256)
    focal_grid = make_focal_grid(4, 32)
    prop = FraunhoferPropagator(pupil_grid, focal_grid)

    aperture = make_circular_aperture(1)
    aperture = evaluate_supersampled(aperture, pupil_grid, 8)

    lyot = make_circular_aperture(0.99)
    lyot = evaluate_supersampled(lyot, pupil_grid, 8) > 1 - 1e-5

    for charge in [2, 4, 6, 8]:
        vortex = VectorVortexCoronagraph(charge)

        wf = Wavefront(aperture)
        wf.total_power = 1

        img_ref = prop(wf)

        wf = vortex(wf)
        wf.electric_field *= lyot
        img = prop(wf)

        assert img.total_power < 1e-6
        assert img.intensity.max() / img_ref.intensity.max() < 1e-8

        # Backward check
        # with input 2-tensor electric field
        img.electric_field[0, 1] *= 0
        img.electric_field[1, 0] *= 0
        img.electric_field[1, 1] *= 0
        wf_b = prop.backward(img)
        wf_input_b = vortex.backward(wf_b)

        # with input scalar electric field
        wf_c = prop.backward(Wavefront(img.electric_field[0, 0]))
        wf_input_c = vortex.backward(wf_c)
        assert np.allclose(wf_input_b.electric_field[0, 0], wf_input_c.electric_field[0, 0])

def test_vector_vortex_coronagraph_polarized():
    pupil_grid = make_pupil_grid(256)
    focal_grid = make_focal_grid(4, 32)
    prop = FraunhoferPropagator(pupil_grid, focal_grid)

    aperture = make_obstructed_circular_aperture(1, 0.2)
    aperture = evaluate_supersampled(aperture, pupil_grid, 8)

    lyot = make_obstructed_circular_aperture(0.99, 0.2 / 0.99)
    lyot = evaluate_supersampled(lyot, pupil_grid, 8) > 1 - 1e-5

    stokes_vector = (1, 0, 0, 1)
    for charge in [2]:
        vortex = VectorVortexCoronagraph(charge)

        wf = Wavefront(aperture, input_stokes_vector=stokes_vector)
        wf.total_power = 1

        wf = vortex(wf)
        wf.electric_field *= lyot
        img = prop(wf)

        # incident circular polarization is transfered to orthogonal state
        assert np.allclose(img.intensity, (-1) * img.V)

        # Backward check
        wf_b = prop.backward(img)
        wf_input_b = vortex.backward(wf_b)
        assert np.allclose(wf_input_b.intensity, (-1)**2 * wf_input_b.V)

def test_scalar_vortex_coronagraph_polarized():
    pupil_grid = make_pupil_grid(256)
    focal_grid = make_focal_grid(4, 32)
    prop = FraunhoferPropagator(pupil_grid, focal_grid)

    aperture = make_obstructed_circular_aperture(1, 0.2)
    aperture = evaluate_supersampled(aperture, pupil_grid, 8)

    lyot = make_obstructed_circular_aperture(0.99, 0.2 / 0.99)
    lyot = evaluate_supersampled(lyot, pupil_grid, 8) > 1 - 1e-5

    stokes_vector = (1, 0, 0, 1)
    for charge in [2]:
        vortex = VortexCoronagraph(pupil_grid, charge)

        wf = Wavefront(aperture, input_stokes_vector=stokes_vector)
        wf.total_power = 1

        wf = vortex(wf)
        wf.electric_field *= lyot
        img = prop(wf)

        # polarization state preserved
        assert np.allclose(img.intensity, img.V)

        wf_b = prop.backward(img)
        wf_input_b = vortex.backward(wf_b)
        assert np.allclose(wf_input_b.intensity, wf_input_b.V)

def test_coronagraph_pupil_diameter():
    pupil_grid = make_pupil_grid(32, 1.1)
    pupil_diameter = 1.0
    grid_extent = 1.1

    complex_mask = lambda grid: Field(np.exp(1j * grid.as_('polar').theta), grid)
    kwargs = dict(q=8, scaling_factor=2, window_size=8)

    default = MultiScaleCoronagraph(pupil_grid, complex_mask, **kwargs)
    explicit_default = MultiScaleCoronagraph(
        pupil_grid, complex_mask, pupil_diameter=grid_extent, **kwargs
    )
    undersized = MultiScaleCoronagraph(
        pupil_grid, complex_mask, pupil_diameter=pupil_diameter, **kwargs
    )

    np.testing.assert_allclose(default.focal_masks[0].grid.delta, explicit_default.focal_masks[0].grid.delta)
    np.testing.assert_allclose(
        default.focal_masks[0].grid.delta / undersized.focal_masks[0].grid.delta,
        pupil_diameter / grid_extent
    )

    vortex_default = VortexCoronagraph(pupil_grid, 2, **kwargs)
    vortex_undersized = VortexCoronagraph(pupil_grid, 2, pupil_diameter=pupil_diameter, **kwargs)

    np.testing.assert_allclose(
        vortex_default.focal_masks[0].grid.delta / vortex_undersized.focal_masks[0].grid.delta,
        pupil_diameter / grid_extent
    )

    vector_default = VectorVortexCoronagraph(2, **kwargs)
    vector_undersized = VectorVortexCoronagraph(2, pupil_diameter=pupil_diameter, **kwargs)

    default_data = vector_default.get_instance_data(pupil_grid, pupil_grid, 1)
    undersized_data = vector_undersized.get_instance_data(pupil_grid, pupil_grid, 1)

    np.testing.assert_allclose(
        default_data.jones_matrices[0].grid.delta / undersized_data.jones_matrices[0].grid.delta,
        pupil_diameter / grid_extent
    )

def test_ravc():
    pupil_grid = make_pupil_grid(256)
    focal_grid = make_focal_grid(4, 32)
    prop = FraunhoferPropagator(pupil_grid, focal_grid)

    for co in [0.1, 0.2, 0.3]:
        aperture = lambda grid: make_circular_aperture(1)(grid) - make_circular_aperture(co)(grid)
        aperture = evaluate_supersampled(aperture, pupil_grid, 16)

        aper = aperture > 1e-5

        for charge in [2, 4]:
            pupil, lyot = make_ravc_masks(co, charge, lyot_undersize=0.02)

            pupil = evaluate_supersampled(pupil, pupil_grid, 4)
            lyot = evaluate_supersampled(lyot, pupil_grid, 4)

            vortex = VortexCoronagraph(pupil_grid, charge)

            wf = Wavefront(aper)
            wf.total_power = 1
            img_ref = prop(wf)

            wf = Wavefront(aper)
            wf.total_power = 1
            wf.electric_field *= pupil
            wf = vortex(wf)
            wf.electric_field *= lyot
            img = prop(wf)

            assert img.total_power < 1e-6
            assert img.intensity.max() / img_ref.intensity.max() < 1e-8

            pupil, lyot = make_ravc_masks(co, charge)
            pupil = evaluate_supersampled(pupil, pupil_grid, 4)
            lyot = evaluate_supersampled(lyot, pupil_grid, 4)

            transmission = ((pupil * lyot)**2).sum() / (aperture**2).sum()
            transmission_theoretical = get_ravc_planet_transmission(co, charge)

            assert abs(transmission - transmission_theoretical) < 0.01

def test_ravc_zero_obscuration():
    pupil_grid = make_pupil_grid(128)
    radial_coords = np.asarray(pupil_grid.as_('polar').r)
    clear_aperture = np.asarray(make_circular_aperture(1)(pupil_grid))

    for charge in [2, 4]:
        for central_obscuration in [0.0, 1e-12]:
            pupil, lyot = make_ravc_masks(central_obscuration, charge)

            pupil = np.asarray(pupil(pupil_grid))
            lyot = np.asarray(lyot(pupil_grid))

            assert np.all(np.isfinite(pupil))
            assert np.all(np.isfinite(lyot))
            np.testing.assert_allclose(pupil, clear_aperture)
            np.testing.assert_allclose(lyot[(radial_coords > 0.04) & (radial_coords < 0.45)], 1)

        assert np.isclose(get_ravc_planet_transmission(0.0, charge), 1)
        assert np.isfinite(get_ravc_planet_transmission(1e-12, charge))

        pupil, lyot = make_ravc_masks(0.0, charge, lyot_undersize=0.1)
        lyot = np.asarray(lyot(pupil_grid))

        np.testing.assert_allclose(lyot[radial_coords < 0.03], 0)
        np.testing.assert_allclose(lyot[(radial_coords > 0.1) & (radial_coords < 0.4)], 1)
        np.testing.assert_allclose(lyot[radial_coords > 0.5], 0)

def test_app_keller():
    pupil_grid = make_pupil_grid(256)
    focal_grid = make_focal_grid(4, 32)
    propagator = FraunhoferPropagator(pupil_grid, focal_grid)

    aperture = evaluate_supersampled(make_circular_aperture(1), pupil_grid, 8)
    wavefront = Wavefront(aperture)
    wavefront.total_power = 1

    # reference PSF without APP
    img_ref = propagator.forward(wavefront)

    # small rectangular dark zone with 1e-7 contrast
    mask = make_rectangular_aperture(size=(6, 2), center=(9, 0))(focal_grid)
    contrast = 1 - mask + 1e-7

    # APP with aggressive acceleration
    app = generate_app_keller(wavefront, propagator, contrast, num_iterations=150, beta=0.98)
    img = propagator.forward(app)

    assert np.abs(img.intensity.max() / img_ref.intensity.max() - 0.947) < 0.01  # Strehl
    assert np.mean(img.intensity * mask) / np.mean(mask) < 1.6e-8  # contrast

def test_perfect_coronagraph():
    pupil_grid = make_pupil_grid(256)
    aperture = make_circular_aperture(1)(pupil_grid)

    tilts = np.logspace(-3, -2, 51)

    for order in [0, 0.5, 1, 1.5, 2, 2.5, 3.5, 4, 6, 6.5, 8]:
        coro = PerfectCoronagraph(aperture, order)

        # Test suppression for on-axis point source
        wf = Wavefront(aperture)
        wf.total_power = 1

        if order == 0:
            assert np.isclose(coro(wf).total_power, 1)
        elif order < 2:
            assert 0 < coro(wf).total_power < 1
        else:
            assert coro(wf).total_power < 1e-10

        # Test suppression off-axis
        coronagraph_leakage = []
        for tilt in tilts:
            leakage = coro(Wavefront(aperture * np.exp(2j * np.pi * pupil_grid.x * tilt))).total_power
            coronagraph_leakage.append(leakage)

        y = np.log10(coronagraph_leakage)
        x = np.log10(tilts)
        n = len(x)

        # Do a linear fit on the log-log data to get the power-law coefficient
        beta = ((x * y).sum() - x.sum() * y.sum() / n) / ((x * x).sum() - x.sum()**2 / n)

        # Fractional orders only partially suppress the highest-order modes, so the
        # power-law coefficient is that of the previous even order, while the
        # leakage amplitude is reduced.
        even_order = 2 * (order // 2)
        assert np.isclose(beta, even_order, rtol=1e-2, atol=1e-2)

        # For fractional orders, the leakage amplitude should be between those of
        # the neighbouring even orders.
        if order % 2 != 0:
            coro_even = PerfectCoronagraph(aperture, even_order)
            coro_next = PerfectCoronagraph(aperture, even_order + 2)
            leak = coro(Wavefront(aperture * np.exp(2j * np.pi * pupil_grid.x * tilts[-1]))).total_power
            leak_even = coro_even(Wavefront(aperture * np.exp(2j * np.pi * pupil_grid.x * tilts[-1]))).total_power
            leak_next = coro_next(Wavefront(aperture * np.exp(2j * np.pi * pupil_grid.x * tilts[-1]))).total_power
            assert leak_even > leak > leak_next

def test_perfect_coronagraph_negative_order():
    pupil_grid = make_pupil_grid(32)
    aperture = make_circular_aperture(1)(pupil_grid)

    with pytest.raises(ValueError):
        PerfectCoronagraph(aperture, -1)

def test_lyot_coronagraph():
    pupil_grid = make_pupil_grid(128, 1.1)
    aperture = evaluate_supersampled(make_circular_aperture(1.0), pupil_grid, 8)
    lyot_stop = evaluate_supersampled(make_circular_aperture(0.95), pupil_grid, 8)

    # Coronagraph 1 with the default internal focal length
    fpm_grid = make_focal_grid(q=32, num_airy=3)
    fpm = 1 - evaluate_supersampled(make_circular_aperture(5), fpm_grid, 8)
    cor = LyotCoronagraph(pupil_grid, fpm, lyot_stop)

    # Coronagraph 2 with a large focal length
    focal_length = 10.0
    fpm_grid2 = make_focal_grid(q=32, num_airy=3, spatial_resolution=focal_length)
    fpm2 = 1 - evaluate_supersampled(make_circular_aperture(5 * focal_length), fpm_grid2, 8)
    cor2 = LyotCoronagraph(pupil_grid, fpm2, lyot_stop, focal_length=focal_length)

    # Coronagraph 3 with optical element for focal plane mask
    cor3 = LyotCoronagraph(pupil_grid, Apodizer(fpm), lyot_stop)

    # The grid on which the performance is evaluated
    focal_grid = make_focal_grid(q=3, num_airy=25)
    prop = FraunhoferPropagator(pupil_grid, focal_grid)

    wf = Wavefront(aperture)
    wf.total_power = 1
    norm = prop(wf).power.max()
    wf_foc = prop(cor(wf))
    wf_foc2 = prop(cor2(wf))
    wf_foc3 = prop(cor3(wf))
    # Checks performance of the coronagraph and if the focal length does not introduce artifacts
    assert (wf_foc.power.max() / norm) < 5e-3
    np.testing.assert_allclose(wf_foc.power, wf_foc2.power)
    np.testing.assert_allclose(wf_foc.power, wf_foc3.power)

def test_vortex_fiber_nuller():
    pupil_grid = make_pupil_grid(256)
    focal_grid = make_focal_grid(4, 5)

    aperture = make_circular_aperture(1)
    aperture = evaluate_supersampled(aperture, pupil_grid, 8)

    fiber = SingleModeFiberInjection(focal_grid, make_gaussian_fiber_mode(1.4))

    for charge in [1, 2]:
        vfn = VortexFiberNuller(pupil_grid, fiber, charge)
        wf = Wavefront(aperture)
        wf.total_power = 1

        img = vfn(wf)

        assert img.total_power < 1e-8

def test_photonic_lantern_nuller():
    pupil_grid = make_pupil_grid(256)
    focal_grid = make_focal_grid(4, 5)

    aperture = make_circular_aperture(1)
    aperture = evaluate_supersampled(aperture, pupil_grid, 8)

    pln = PhotonicLanternNuller(pupil_grid, focal_grid, core_radius=1.31)

    wf = Wavefront(aperture)
    wf.total_power = 1

    img = pln(wf)

    assert np.allclose(img.intensity[1:5], np.zeros(4))

def test_photonic_lantern_nuller_core_radius():
    pupil_grid = make_pupil_grid(64)
    focal_grid = make_focal_grid(4, 5)
    core_radius = 0.7

    pln = PhotonicLanternNuller(pupil_grid, focal_grid, core_radius=core_radius)
    expected = PhotonicLantern(make_lp_modes(focal_grid, 1.5 * np.pi, core_radius))

    assert pln.core_radius == core_radius
    np.testing.assert_allclose(pln.fiber.projection_matrix, expected.projection_matrix)

    with pytest.warns(DeprecationWarning, match='mode_field_diameter'):
        pln_deprecated = PhotonicLanternNuller(pupil_grid, focal_grid, mode_field_diameter=core_radius)

    np.testing.assert_allclose(pln_deprecated.fiber.projection_matrix, expected.projection_matrix)

    with pytest.raises(TypeError):
        PhotonicLanternNuller(pupil_grid, focal_grid)

    with pytest.raises(TypeError):
        PhotonicLanternNuller(
            pupil_grid, focal_grid, core_radius=core_radius, mode_field_diameter=core_radius
        )

def test_knife_edge_coronagraph():
    grid = make_pupil_grid(64, 1.1)
    aperture = make_circular_aperture(1)(grid)

    focal_grid = make_focal_grid(q=5, num_airy=5)

    prop = FraunhoferPropagator(grid, focal_grid)
    lyot_aperture = make_circular_aperture(0.95)(grid)
    lyot_stop = Apodizer(lyot_aperture)

    wf = Wavefront(aperture)
    wf.total_power = 1.0
    norm = prop(lyot_stop(wf)).power.max()

    directions = ['+x', '-x', '+y', '-y']
    for direction in directions:
        knife_edge = KnifeEdgeLyotCoronagraph(grid, direction=direction, apodizer=None, lyot_stop=lyot_aperture)
        wf_cor = prop(knife_edge(wf))

        assert (wf_cor.power.max() / norm) < 0.3

    directions = ['+x', '-x', '+y', '-y']
    knife_edge_shifts = [-1.0 * grid.x, 1.0 * grid.x, -1.0 * grid.y, 1.0 * grid.y]
    for shift, direction in zip(knife_edge_shifts, directions):
        pre_apodizer = np.exp(1j * 2 * np.pi * shift)
        knife_edge = KnifeEdgeLyotCoronagraph(grid, direction=direction, apodizer=pre_apodizer, lyot_stop=lyot_aperture * np.conj(pre_apodizer))
        wf_cor = prop(knife_edge(wf))

        assert (wf_cor.power.max() / norm) < 1e-2

    # Test for symmetry between a left and right knige edge
    knife_edge_left = KnifeEdgeLyotCoronagraph(grid, direction='+x', lyot_stop=lyot_aperture)
    wf_left = prop(knife_edge_left(wf))

    knife_edge_right = KnifeEdgeLyotCoronagraph(grid, direction='-x', lyot_stop=lyot_aperture)
    wf_right = prop(knife_edge_right(wf))

    # The PSF needs to be flipped and shifted by 1 pixel because the focal grid is odd
    flipped_psf = np.roll(wf_right.power.shaped[:, ::-1], 1, axis=1)
    flipped_psf = Field(flipped_psf.ravel(), focal_grid)

    # Ignore the first column in the evaluation because of the roll over effect.
    assert (abs(wf_left.power.shaped[:, 1::] - flipped_psf.shaped[:, 1::]).max() / norm) < 1e-12

    # Test for symmetry between an up and down knige edge
    knife_edge_down = KnifeEdgeLyotCoronagraph(grid, direction='+y', lyot_stop=lyot_aperture)
    wf_down = prop(knife_edge_down(wf))

    knife_edge_up = KnifeEdgeLyotCoronagraph(grid, direction='-y', lyot_stop=lyot_aperture)
    wf_up = prop(knife_edge_up(wf))

    # The PSF needs to be flipped and shifted by 1 pixel because the focal grid is odd
    flipped_psf = np.roll(wf_up.power.shaped[::-1, :], 1, axis=0)
    flipped_psf = Field(flipped_psf.ravel(), focal_grid)

    # Ignore the first row in the evaluation because of the roll over effect.
    assert (abs(wf_down.power.shaped[1::, :] - flipped_psf.shaped[1::, :]).max() / norm) < 1e-12
