import numpy as np
import matplotlib.pyplot as plt
from hcipy import *
import pytest
import os
import warnings

def test_agnostic_apodizer():
    aperture_achromatic = make_circular_aperture(1)
    phase_achromatic = zernike(2, 0)
    filter_curve = lambda wavelength: np.sqrt(wavelength)

    for wl in [0.2, 0.4, 0.7]:
        for num_pix in [32, 64, 128]:
            for diameter in [0.5, 1, 2]:
                pupil_grid = make_pupil_grid(num_pix, diameter)
                wf = Wavefront(pupil_grid.ones(), wl)

                apod_achromatic = Apodizer(aperture_achromatic(pupil_grid))
                pup = apod_achromatic(wf).electric_field
                assert np.allclose(pup, aperture_achromatic(pupil_grid))

                apod_phase_achromatic = PhaseApodizer(phase_achromatic(pupil_grid))
                pup = apod_phase_achromatic(wf).electric_field
                assert np.allclose(pup, np.exp(1j * phase_achromatic(pupil_grid)))

                apod_filter = Apodizer(filter_curve)
                pup = apod_filter(wf).electric_field
                assert np.allclose(pup, filter_curve(wl))

def test_statistics_noisy_detector():
    N = 256
    grid = make_pupil_grid(N)

    field = Field(np.ones(N**2), grid)

    # First we test photon noise, dark current noise and read noise.
    flat_field = 0
    dark_currents = np.logspace(1, 6, 6)
    read_noises = np.logspace(1, 6, 6)
    photon_noise = True

    for dc in dark_currents:
        for rn in read_noises:
            # The test detector.
            detector = NoisyDetector(detector_grid=grid, include_photon_noise=photon_noise, flat_field=flat_field, dark_current_rate=dc, read_noise=rn)

            # The integration times we will test.
            integration_time = np.logspace(1, 6, 6)

            for t in integration_time:
                # integration
                detector.integrate(field, t)

                # read out
                measurement = detector.read_out()

                # The std of the data by the detector.
                std_measurement = np.std(measurement)

                # The std that we expect given the input.
                expected_std = np.sqrt(field[0] * t + rn**2 + dc * t)

                assert np.isclose(expected_std, std_measurement, rtol=2e-02, atol=1e-05)

    # Now we test the flat field separately.
    flat_fields = np.linspace(0, 1, 100)
    dark_current = 0
    read_noise = 0
    photon_noise = False

    for ff in flat_fields:
        detector = NoisyDetector(detector_grid=grid, include_photon_noise=photon_noise, flat_field=ff, dark_current_rate=dark_current, read_noise=read_noise)

        integration_times = np.logspace(1, 6, 6)

        for t in integration_times:
            # integration and read out
            detector.integrate(field, t)
            measurement = detector.read_out()

            # The std of the data by the detector.
            std_measurement = np.std(measurement)

            # The std that we expect given the input.
            expected_std = ff * field[0] * t

            assert np.isclose(expected_std, std_measurement, rtol=2e-02, atol=1e-05)

    aperture = make_circular_aperture(1)(grid)
    subsamplings = [1, 2, 4, 8]

    for subsampling in subsamplings:
        grid_subsampled = make_subsampled_grid(grid, subsampling)
        aperture_subsampled = subsample_field(aperture, subsampling, grid_subsampled, statistic='sum')

        # the detector with the new subsampling factor
        detector = NoisyDetector(detector_grid=grid_subsampled, include_photon_noise=False, subsampling=subsampling)

        # integrating and reading out
        detector.integrate(aperture, dt=1)
        detector_image = detector.read_out()

        # testing if the image from the detector matches the subsampled aperture
        assert np.allclose(aperture_subsampled, detector_image)

def test_glass_catalogue():
    bk7 = get_refractive_index('N-BK7')
    assert np.allclose(bk7(500e-9), 1.5214144761028994)

    with pytest.raises(ValueError) as exception_info:
        get_refractive_index('N-Bk7')
    assert 'Did you mean' in str(exception_info.value)

    with pytest.raises(ValueError) as exception_info:
        get_refractive_index('N-Ba7')
    assert 'Did you mean' not in str(exception_info.value)

def test_deformable_mirror():
    num_pix = 256
    x_tilt = np.radians(15)
    y_tilt = np.radians(10)
    z_tilt = np.radians(20)
    grid = make_pupil_grid(num_pix, 1.5)

    functions = [make_gaussian_influence_functions, make_xinetics_influence_functions]

    for num_actuators_across_pupil in [12, 16]:
        actuator_spacing = 1 / num_actuators_across_pupil
        num_actuators = num_actuators_across_pupil**2

        # Check if the actuator spacing of an unrotated DM is correct
        actuator_positions = make_actuator_positions(num_actuators_across_pupil, actuator_spacing)
        assert np.allclose(actuator_positions.delta, actuator_spacing)

        actuator_positions = make_actuator_positions(num_actuators_across_pupil, actuator_spacing, x_tilt=x_tilt, y_tilt=y_tilt, z_tilt=z_tilt)

        for func in functions:
            influence_functions = func(grid, num_actuators_across_pupil, actuator_spacing, x_tilt=x_tilt, y_tilt=y_tilt, z_tilt=z_tilt)

            deformable_mirror = DeformableMirror(influence_functions)

            # Check number of generated influence functions
            assert len(influence_functions) == num_actuators
            assert deformable_mirror.num_actuators == num_actuators

            # Check that influence functions are sparse
            assert influence_functions.is_sparse

            # Check if the centroids for each influence function are close to the predicted position.
            for act, p in zip(influence_functions, actuator_positions.points):
                x_pos = (act * grid.x).sum() / act.sum()
                y_pos = (act * grid.y).sum() / act.sum()

                assert np.allclose([x_pos, y_pos], p, atol=0.02)

            # Mirror should start out flattened
            assert np.std(deformable_mirror.surface) < 1e-12

            for i in np.random.randint(0, num_actuators, size=10):
                deformable_mirror.actuators[i] = np.random.randn(1)[0]

                # Mirror should not be flat with poked actuator
                assert np.std(deformable_mirror.surface) > 1e-12

                deformable_mirror.actuators[i] = 0

            # Mirror should be flat again
            assert np.std(deformable_mirror.surface) < 1e-12

            deformable_mirror.random(0.001)

            # Mirror should have random actuator pokes
            assert np.std(deformable_mirror.surface) > 1e-12

            wf = Wavefront(grid.ones())
            wf_out = deformable_mirror.forward(wf)

            # Check that the correct phase is applied
            assert np.allclose(wf_out.phase, deformable_mirror.phase_for(1))

            wf_in = deformable_mirror.backward(wf_out)

            # Check that the deformable mirror is phase only
            assert np.allclose(wf_in.electric_field, wf.electric_field)

            # Check OPD
            assert np.allclose(deformable_mirror.opd, 2 * deformable_mirror.surface)

            deformable_mirror.flatten()

            # Check that the deformable mirror is flat again
            assert np.std(deformable_mirror.surface) < 1e-12

@pytest.mark.parametrize('x_tilt, y_tilt', [(0, 0), (np.radians(20), np.radians(15))])
def test_xinetics_influence_function_tilt_scaling(x_tilt, y_tilt):
    num_pix = 33
    num_actuators_across_pupil = 3
    actuator_spacing = 1 / num_actuators_across_pupil
    grid = make_pupil_grid(num_pix, 1.5)

    actuator_positions = make_actuator_positions(num_actuators_across_pupil, actuator_spacing)
    center_actuator = np.argmin(np.sum(actuator_positions.points**2, axis=-1))

    influence_functions = make_xinetics_influence_functions(grid, num_actuators_across_pupil, actuator_spacing, x_tilt=x_tilt, y_tilt=y_tilt)

    center_pixel = np.argmin(grid.x**2 + grid.y**2)
    expected_amplitude = 1 / (np.cos(x_tilt) * np.cos(y_tilt))

    assert np.isclose(influence_functions[center_actuator][center_pixel], expected_amplitude, rtol=1e-6)

def test_segmented_deformable_mirror():
    num_pix = 256
    grid = make_pupil_grid(num_pix)

    for num_rings in [2, 4, 5]:
        num_segments_expected = 3 * (num_rings + 1) * num_rings + 1

        segment_positions = make_hexagonal_grid(0.5 / num_rings * np.sqrt(3) / 2, num_rings)
        aperture, segments = make_segmented_aperture(make_hexagonal_aperture(0.5 / num_rings - 0.003, np.pi / 2), segment_positions, return_segments=True)

        aperture = evaluate_supersampled(aperture, grid, 2)
        segments = evaluate_supersampled(segments, grid, 2)

        # Check number of generated segments
        assert len(segments) == num_segments_expected

        segmented_mirror = SegmentedDeformableMirror(segments)

        # Mirror should start out flattened.
        assert np.std(segmented_mirror.surface) < 1e-12

        for i in np.random.randint(0, num_segments_expected, size=10):
            piston = np.random.randn(1)[0]

            while np.abs(piston) < 1e-5:
                piston = np.random.randn(1)[0]

            segmented_mirror.set_segment_actuators(i, piston, 0, 0)

            # Mirror should have the correct piston
            assert np.abs(segmented_mirror.get_segment_actuators(i)[0] - piston) / piston < 1e-5
            assert np.abs(np.ptp(segmented_mirror.surface) - piston) / piston < 1e-5

            tip, tilt = np.random.randn(2)

            while np.abs(tip) < 1e-5:
                tip = np.random.randn(1)[0]

            while np.abs(tilt) < 1e-5:
                tilt = np.random.randn(1)[0]

            segmented_mirror.set_segment_actuators(i, 0, tip, tilt)

            # Mirror should be distorted with tip and tilt on a segment
            assert np.std(segmented_mirror.surface > 1e-12)

            # Return segment to zero position
            segmented_mirror.set_segment_actuators(i, 0, 0, 0)

        # Run labeling of segments
        imshow_field(aperture)
        label_actuator_centroid_positions(segments)
        plt.clf()

def test_wavefront_stokes():
    N = 4
    grid = make_pupil_grid(N)

    stokes = np.random.uniform(-1, 1, 4)
    stokes[0] = np.abs(stokes[0]) + np.linalg.norm(stokes[1:])

    amplitude = np.random.uniform(0, 1, (2, 2, N**2))
    phase = np.random.uniform(0, 2 * np.pi, (2, 2, N**2))

    jones_field = Field(amplitude * np.exp(1j * phase), grid)

    determinants = field_determinant(jones_field)
    jones_field[:, :, determinants > 1] *= np.random.uniform(0, 1, np.sum(determinants > 1)) / determinants[determinants > 1]

    jones_element = JonesMatrixOpticalElement(jones_field)

    mueller_field = jones_to_mueller(jones_field)

    field = Field(np.ones(N**2), grid)
    stokes_wavefront = Wavefront(field, input_stokes_vector=stokes)

    jones_element_forward = jones_element.forward(stokes_wavefront)
    mueller_forward = field_dot(mueller_field, stokes)

    assert np.allclose(jones_element_forward.I, mueller_forward[0])
    assert np.allclose(jones_element_forward.Q, mueller_forward[1])
    assert np.allclose(jones_element_forward.U, mueller_forward[2])
    assert np.allclose(jones_element_forward.V, mueller_forward[3])

def test_degree_and_angle_of_polarization():
    grid = make_pupil_grid(16)

    wf = Wavefront(grid.ones(), input_stokes_vector=[1, 0, 0, 0])
    assert np.allclose(wf.degree_of_polarization, 0)
    assert np.allclose(wf.degree_of_linear_polarization, 0)
    assert np.allclose(wf.degree_of_circular_polarization, 0)

    wf = Wavefront(grid.ones(), input_stokes_vector=[1, 1, 0, 0])
    assert np.allclose(wf.degree_of_polarization, 1)
    assert np.allclose(wf.degree_of_linear_polarization, 1)
    assert np.allclose(wf.angle_of_linear_polarization, 0)
    assert np.allclose(wf.degree_of_circular_polarization, 0)

    wf = Wavefront(grid.ones(), input_stokes_vector=[1, 0.5, 0, 0])
    assert np.allclose(wf.degree_of_polarization, 0.5)
    assert np.allclose(wf.degree_of_linear_polarization, 0.5)
    assert np.allclose(wf.angle_of_linear_polarization, 0)
    assert np.allclose(wf.degree_of_circular_polarization, 0)

    wf = Wavefront(grid.ones(), input_stokes_vector=[1, -1, 0, 0])
    assert np.allclose(wf.degree_of_polarization, 1)
    assert np.allclose(wf.degree_of_linear_polarization, 1)
    assert np.allclose(wf.angle_of_linear_polarization, np.pi / 2)
    assert np.allclose(wf.degree_of_circular_polarization, 0)

    wf = Wavefront(grid.ones(), input_stokes_vector=[1, 0, 1, 0])
    assert np.allclose(wf.degree_of_polarization, 1)
    assert np.allclose(wf.degree_of_linear_polarization, 1)
    assert np.allclose(wf.angle_of_linear_polarization, np.pi / 4)
    assert np.allclose(wf.degree_of_circular_polarization, 0)

    wf = Wavefront(grid.ones(), input_stokes_vector=[1, 0, 0, 1])
    assert np.allclose(wf.degree_of_polarization, 1)
    assert np.allclose(wf.degree_of_linear_polarization, 0)
    assert np.allclose(wf.degree_of_circular_polarization, 1)

    wf = Wavefront(grid.ones(), input_stokes_vector=[1, 0, 0, 0.5])
    assert np.allclose(wf.degree_of_polarization, 0.5)
    assert np.allclose(wf.degree_of_linear_polarization, 0)
    assert np.allclose(wf.degree_of_circular_polarization, 0.5)

    wf = Wavefront(grid.ones(), input_stokes_vector=[1, 0, 0, -1])
    assert np.allclose(wf.degree_of_polarization, 1)
    assert np.allclose(wf.degree_of_linear_polarization, 0)
    assert np.allclose(wf.degree_of_circular_polarization, -1)

    wf = Wavefront(grid.ones(), input_stokes_vector=[2, np.sqrt(2), 0, np.sqrt(2)])
    assert np.allclose(wf.degree_of_polarization, 1)
    assert np.allclose(wf.degree_of_linear_polarization, 1 / np.sqrt(2))
    assert np.allclose(wf.degree_of_circular_polarization, 1 / np.sqrt(2))

def mueller_matrix_for_general_linear_retarder(theta, delta):
    '''Analytic expression Mueller matrix linear retarder.

    Parameters
    ----------
    theta : scaler
        rotation angle optic in radians
    delta : scalar
        retardance optic in radians
    '''
    retarder = np.zeros((4, 4))

    retarder[0, 0] = 1

    retarder[1, 1] = np.cos(2 * theta)**2 + np.sin(2 * theta)**2 * np.cos(delta)
    retarder[1, 2] = np.cos(2 * theta) * np.sin(2 * theta) * (1 - np.cos(delta))
    retarder[1, 3] = np.sin(2 * theta) * np.sin(delta)

    retarder[2, 1] = np.cos(2 * theta) * np.sin(2 * theta) * (1 - np.cos(delta))
    retarder[2, 2] = np.cos(2 * theta)**2 * np.cos(delta) + np.sin(2 * theta)**2
    retarder[2, 3] = -np.cos(2 * theta) * np.sin(delta)

    retarder[3, 1] = -np.sin(2 * theta) * np.sin(delta)
    retarder[3, 2] = np.cos(2 * theta) * np.sin(delta)
    retarder[3, 3] = np.cos(delta)

    return retarder

def mueller_matrix_for_general_linear_polarizer(theta):
    '''Analytic expression Mueller matrix linear polarizer.

    Parameters
    ----------
    theta : scaler
        rotation angle optic in radians
    '''
    polarizer = np.zeros((4, 4))

    polarizer[0, 0] = 1
    polarizer[0, 1] = np.cos(2 * theta)
    polarizer[0, 2] = np.sin(2 * theta)

    polarizer[1, 0] = np.cos(2 * theta)
    polarizer[1, 1] = np.cos(2 * theta)**2
    polarizer[1, 2] = 0.5 * np.sin(4 * theta)

    polarizer[2, 0] = np.sin(2 * theta)
    polarizer[2, 1] = 0.5 * np.sin(4 * theta)
    polarizer[2, 2] = np.sin(2 * theta)**2

    polarizer *= 0.5
    return polarizer

def test_polarization_elements():
    N = 1
    grid = make_pupil_grid(N)
    test_field = grid.ones()

    # Stokes vectors used for testing.
    stokes_vectors = [
        None,
        np.array([1, 0, 0, 0]),  # unpolarized
        np.array([1, 1, 0, 0]),  # +Q polarized
        np.array([1, -1, 0, 0]),  # -Q polarized
        np.array([1, 0, 1, 0]),  # +U polarized
        np.array([1, 0, -1, 0]),  # -U polarized
        np.array([1, 0, 0, 1]),  # +V polarized
        np.array([1, 0, 0, -1])  # -V polarized
    ]

    # Angles of the optics that will be tested.
    angles = [-45, -22.5, 0, 22.5, 45, 90]  # degrees

    # Test QWPs, HWPs, polarizers and PBSs
    for stokes_vector in stokes_vectors:
        test_wf = Wavefront(test_field, input_stokes_vector=stokes_vector)

        if stokes_vector is None:
            # Set Stokes vector for futher calculation to unpolarized light.
            stokes_vector = np.array([1, 0, 0, 0])

        for angle in angles:
            # Create quarterwave plate.
            QWP_hcipy = QuarterWavePlate(np.radians(angle))

            # Test if Mueller matrix is the same as reference.
            QWP_ref = mueller_matrix_for_general_linear_retarder(np.radians(angle), -np.pi / 2)
            assert np.allclose(QWP_hcipy.mueller_matrix, QWP_ref)

            # Propagate wavefront through optical element.
            wf_forward_QWP = QWP_hcipy.forward(test_wf)

            # Test if result is the same as reference.
            reference_stokes_post_QWP = field_dot(QWP_ref, stokes_vector)
            assert np.allclose(wf_forward_QWP.stokes_vector[:, 0], reference_stokes_post_QWP)

            # Test backward propagation.
            wf_forward_backward_QWP = QWP_hcipy.backward(wf_forward_QWP)
            assert np.allclose(wf_forward_backward_QWP.stokes_vector[:, 0], stokes_vector)

            # Test power conservation.
            assert np.allclose(wf_forward_QWP.I, test_wf.I)

            # Create halfwave plate
            HWP_hcipy = HalfWavePlate(np.radians(angle))

            # Test if Mueller matrix is the same as reference.
            HWP_ref = mueller_matrix_for_general_linear_retarder(np.radians(angle), -np.pi)
            assert np.allclose(HWP_hcipy.mueller_matrix, HWP_ref)

            # Propagate wavefront through optical element.
            wf_forward_HWP = HWP_hcipy.forward(test_wf)

            # Test if result is the same as reference.
            reference_stokes_post_HWP = field_dot(HWP_ref, stokes_vector)
            assert np.allclose(wf_forward_HWP.stokes_vector[:, 0], reference_stokes_post_HWP)

            # Test backward propagation.
            wf_forward_backward_HWP = HWP_hcipy.backward(wf_forward_HWP)
            assert np.allclose(wf_forward_backward_HWP.stokes_vector[:, 0], stokes_vector)

            # Test power conservation.
            assert np.allclose(wf_forward_HWP.I, test_wf.I)

            # Create polarizer.
            polarizer_hcipy = LinearPolarizer(np.radians(angle))

            # Test if Mueller matrix is the same as reference.
            polarizer_ref = mueller_matrix_for_general_linear_polarizer(np.radians(angle))
            assert np.allclose(polarizer_hcipy.mueller_matrix, polarizer_ref)

            # Propagate wavefront through optical element.
            wf_forward_polarizer = polarizer_hcipy.forward(test_wf)

            # Test if result is the same as reference.
            reference_stokes_post_polarizer = field_dot(polarizer_ref, stokes_vector)
            assert np.allclose(wf_forward_polarizer.stokes_vector[:, 0], reference_stokes_post_polarizer)

            # Test backward propagation.
            wf_backward_polarizer = polarizer_hcipy.backward(test_wf)
            assert np.allclose(wf_backward_polarizer.stokes_vector[:, 0], reference_stokes_post_polarizer)

            # Create polarizing beam splitter
            LPBS_hcipy = LinearPolarizingBeamSplitter(np.radians(angle))

            # Test if Mueller matrices are the same as reference.
            polarizer_1_ref = mueller_matrix_for_general_linear_polarizer(np.radians(angle))
            polarizer_2_ref = mueller_matrix_for_general_linear_polarizer(np.radians(angle + 90))
            assert np.allclose(LPBS_hcipy.mueller_matrices[0], polarizer_1_ref)
            assert np.allclose(LPBS_hcipy.mueller_matrices[1], polarizer_2_ref)

            # Propagate wavefront through optical element.
            wf_forward_polarizer_1, wf_forward_polarizer_2 = LPBS_hcipy.forward(test_wf)

            # Test if result is the same as reference.
            reference_stokes_post_polarizer_1 = field_dot(polarizer_1_ref, stokes_vector)
            reference_stokes_post_polarizer_2 = field_dot(polarizer_2_ref, stokes_vector)
            assert np.allclose(wf_forward_polarizer_1.stokes_vector[:, 0], reference_stokes_post_polarizer_1)
            assert np.allclose(wf_forward_polarizer_2.stokes_vector[:, 0], reference_stokes_post_polarizer_2)

            # Test power conservation.
            assert np.allclose(test_wf.I, wf_forward_polarizer_1.I + wf_forward_polarizer_2.I)

            # Test multiplication of polarization optics
            # 1) JonesMatrixOpticalElement * JonesMatrixOpticalElement
            multiplication_test_1 = polarizer_hcipy * QWP_hcipy
            # 2) JonesMatrixOpticalElement * numpy array
            multiplication_test_2 = polarizer_hcipy * QWP_hcipy.jones_matrix

            multiplication_test_ref = np.dot(polarizer_ref, QWP_ref)

            # testing if the Mueller matrices are the same
            assert np.allclose(multiplication_test_1.mueller_matrix, multiplication_test_ref)
            assert np.allclose(multiplication_test_2.mueller_matrix, multiplication_test_ref)

            # propagating the wavefront through the optics
            wf_forward_multiplication_1 = multiplication_test_1.forward(test_wf)
            wf_forward_multiplication_2 = multiplication_test_2.forward(test_wf)

            reference_stokes_post_multiplication = field_dot(multiplication_test_ref, stokes_vector)

            assert np.allclose(wf_forward_multiplication_1.stokes_vector[:, 0], reference_stokes_post_multiplication)
            assert np.allclose(wf_forward_multiplication_2.stokes_vector[:, 0], reference_stokes_post_multiplication)

        # Create polarizing beam splitter
        CPBS_hcipy = CircularPolarizingBeamSplitter()

        # Test if Mueller matrices are the same as reference.
        circ_polarizer_1_ref = mueller_matrix_for_general_linear_polarizer(0)
        circ_polarizer_2_ref = mueller_matrix_for_general_linear_polarizer(np.radians(90))
        QWP_1_ref = mueller_matrix_for_general_linear_retarder(np.pi / 4, -np.pi / 2)
        CP_1_ref = np.dot(circ_polarizer_1_ref, QWP_1_ref)
        CP_2_ref = np.dot(circ_polarizer_2_ref, QWP_1_ref)

        assert np.allclose(CPBS_hcipy.mueller_matrices[0], CP_1_ref)
        assert np.allclose(CPBS_hcipy.mueller_matrices[1], CP_2_ref)

        # Propagate wavefront through optical element.
        wf_forward_circ_polarizer_1, wf_forward_circ_polarizer_2 = CPBS_hcipy.forward(test_wf)

        # Test if result is the same as reference.
        reference_stokes_post_circ_polarizer_1 = field_dot(CP_1_ref, stokes_vector)
        reference_stokes_post_circ_polarizer_2 = field_dot(CP_2_ref, stokes_vector)
        assert np.allclose(wf_forward_circ_polarizer_1.stokes_vector[:, 0], reference_stokes_post_circ_polarizer_1)
        assert np.allclose(wf_forward_circ_polarizer_2.stokes_vector[:, 0], reference_stokes_post_circ_polarizer_2)

        # Test power conservation.
        assert np.allclose(test_wf.I, wf_forward_circ_polarizer_1.I + wf_forward_circ_polarizer_2.I)

def test_magnifier():
    pupil_grid = make_pupil_grid(128)
    wf = Wavefront(make_circular_aperture(1)(pupil_grid))
    wf.total_power = 1

    magnifier = Magnifier(1.0)

    for magnification in [0.2, 3.0, [0.3, 0.3], [0.5, 2]]:
        magnifier.magnification = magnification

        wf_backward = magnifier.backward(wf)
        assert np.abs(wf_backward.total_power - 1) < 1e-12
        assert hash(wf_backward.electric_field.grid) == hash(magnifier.get_input_grid(wf.electric_field.grid, 1))

        wf_forward = magnifier.forward(wf)
        assert np.abs(wf_forward.total_power - 1) < 1e-12
        assert hash(wf_forward.electric_field.grid) == hash(magnifier.get_output_grid(wf.electric_field.grid, 1))

@pytest.mark.xfail(reason='known difficult bug; fix in progress')
def test_pickle_optical_element():
    import dill as pickle

    fname = 'optical_element.pkl'

    pupil_grid = make_pupil_grid(512)
    focal_grid = make_focal_grid(4, 16)

    elem1 = FraunhoferPropagator(pupil_grid, focal_grid)
    elem2 = SurfaceApodizer(pupil_grid.ones(), 1.5)
    elems = [elem1, elem2]

    for elem in elems:
        wf = Wavefront(pupil_grid.zeros())
        img_saved = elem(wf)

        with open(fname, 'wb') as f:
            pickle.dump(elem, f)

        with open(fname, 'rb') as f:
            elem_loaded = pickle.load(f)
            img_loaded = elem_loaded(wf)

            assert np.allclose(img_saved.electric_field, img_loaded.electric_field)

        os.remove(fname)

def test_step_index_fiber():
    core_radius_multimode = 25e-6  # m
    core_radius_singlemode = 2e-6  # m
    fiber_na = 0.13
    fiber_length = 10  # m
    D_pupil = 1  # m
    wavelength = 1e-6  # m

    multimode_fiber = StepIndexFiber(core_radius_multimode, fiber_na, fiber_length)
    singlemode_fiber = StepIndexFiber(core_radius_singlemode, fiber_na, fiber_length)

    assert np.allclose(multimode_fiber.num_modes(wavelength), 208.4953929730128)
    assert np.allclose(singlemode_fiber.num_modes(wavelength), 1.3343705150272818)

    assert np.allclose(multimode_fiber.V(wavelength), 20.42035224833366)
    assert np.allclose(singlemode_fiber.V(wavelength), 1.6336281798666927)

    assert np.allclose(multimode_fiber.mode_field_radius(wavelength), 1.6688624611223803e-05)
    assert np.allclose(singlemode_fiber.mode_field_radius(wavelength), 3.153705704872073e-06)

    core_radii = [core_radius_singlemode, core_radius_multimode]
    fibers = [singlemode_fiber, multimode_fiber]

    for fiber, core_radius in zip(fibers, core_radii):
        pupil_grid = make_pupil_grid(128)
        focal_grid = make_pupil_grid(128, 4 * core_radius)
        focal_length = D_pupil / (2 * fiber_na)

        prop = FraunhoferPropagator(pupil_grid, focal_grid, focal_length=focal_length)

        wf = Wavefront(make_circular_aperture(D_pupil)(pupil_grid), wavelength)
        wf.total_power = 1
        img = prop(wf)

        forward_wf = fiber.forward(img)
        backward_wf = fiber.backward(img)

        assert forward_wf.total_power <= img.total_power * (1 + 1e-4)
        assert backward_wf.total_power <= forward_wf.total_power * (1 + 1e-4)

def test_step_index_fiber_mode_propagation():
    wavelength = 1e-6
    core_radius = 4e-6
    NA = 0.13
    n_cladding = 1.45
    fiber_length = 1e-3
    k = 2 * np.pi / wavelength

    grid = make_pupil_grid(64, 6 * core_radius)
    modes, betas = make_lp_modes(
        grid, k * core_radius * NA, core_radius,
        return_betas=True, cladding_wavenumber=k * n_cladding
    )

    fiber = StepIndexFiber(core_radius, NA, fiber_length, cladding_refractive_index=n_cladding)

    # This fiber only guides the LP01 and LP11 modes, which are orthogonal by symmetry.
    assert len(modes) == 3
    electric_field = (modes[0] + modes[1]) / np.sqrt(2)
    expected = (modes[0] * np.exp(1j * betas[0] * fiber_length) + modes[1] * np.exp(1j * betas[1] * fiber_length)) / np.sqrt(2)

    wf = fiber.forward(Wavefront(electric_field, wavelength))
    assert np.allclose(wf.electric_field, expected, atol=1e-6 * np.abs(expected).max())

    wf = fiber.backward(wf)
    assert np.allclose(wf.electric_field, electric_field, atol=1e-6 * np.abs(expected).max())

    # Changing the refractive index should update the propagation constants.
    fiber.cladding_refractive_index = 1.5
    assert np.allclose(fiber.beta(grid, grid, wavelength), np.sqrt(betas**2 + k**2 * (1.5**2 - n_cladding**2)))

def test_step_index_fiber_multiple_grids():
    fiber = StepIndexFiber(5e-6, 0.13, 0.1)

    for grid in [make_pupil_grid(64, 30e-6), make_pupil_grid(64, 60e-6), make_pupil_grid(32, 30e-6)]:
        wf = Wavefront(make_gaussian_fiber_mode(6e-6)(grid), 1e-6)
        expected = StepIndexFiber(5e-6, 0.13, 0.1).forward(wf)

        assert np.allclose(fiber.forward(wf).electric_field, expected.electric_field)

def test_step_index_fiber_wavelength_dependence():
    grid = make_pupil_grid(64, 30e-6)

    def fiber_na(wavelength):
        return 0.12 + 1e4 * wavelength

    def cladding_refractive_index(wavelength):
        return 1.46 - 1e4 * wavelength

    fiber = StepIndexFiber(5e-6, fiber_na, 0.1, cladding_refractive_index=cladding_refractive_index)

    for wavelength in [0.8e-6, 1e-6]:
        fixed_fiber = StepIndexFiber(
            5e-6, fiber_na(wavelength), 0.1,
            cladding_refractive_index=cladding_refractive_index(wavelength)
        )
        wf = Wavefront(Field(make_gaussian_fiber_mode(6e-6)(grid.shifted([2e-6, 0])), grid), wavelength)

        assert np.allclose(fiber.V(wavelength), fixed_fiber.V(wavelength))
        assert np.allclose(fiber.mode_field_radius(wavelength), fixed_fiber.mode_field_radius(wavelength))
        assert np.allclose(fiber.num_modes(wavelength), fixed_fiber.num_modes(wavelength))
        assert np.allclose(fiber.forward(wf).electric_field, fixed_fiber.forward(wf).electric_field)

@pytest.mark.parametrize('direction', ['forward', 'backward'])
def test_step_index_fiber_polarization(direction):
    grid = make_pupil_grid(32, 30e-6)
    propagate = getattr(StepIndexFiber(5e-6, 0.13, 0.1), direction)

    mode = make_gaussian_fiber_mode(6e-6)(grid)
    x = mode * grid.x / 5e-6
    y = mode * np.exp(1j * grid.y / 5e-6)

    # Fully polarized light.
    wf = propagate(Wavefront(Field([x, y], grid), 1e-6))
    for component, electric_field in zip([x, y], wf.electric_field):
        assert np.allclose(electric_field, propagate(Wavefront(component, 1e-6)).electric_field)

    # Partially polarized light.
    stokes_vector = [1, 0.3, -0.2, 0.1]
    wf = propagate(Wavefront(y, 1e-6, stokes_vector))
    expected = propagate(Wavefront(y, 1e-6)).intensity

    assert np.allclose(wf.input_stokes_vector, stokes_vector)
    for stokes_parameter, value in zip([wf.I, wf.Q, wf.U, wf.V], stokes_vector):
        assert np.allclose(stokes_parameter, value * expected, atol=1e-8 * expected.max())

def test_gaussian_fiber_mode_power():
    for q in [16, 32, 64]:
        for mfd in [0.25, 0.5, 1]:
            grid = make_focal_grid(q, 4)
            mode = make_gaussian_fiber_mode(mfd)(grid)

            wf = Wavefront(mode)

            assert np.allclose(wf.total_power, 1)

def test_gaussian_fiber_mode_mfd():
    for mfd in [0.25, 0.5, 1]:
        grid = CartesianGrid(UnstructuredCoords(([0, mfd / 2], [0, 0])))
        mode = make_gaussian_fiber_mode(mfd)(grid)

        assert np.allclose(mode[1] / mode[0], np.exp(-1))

def test_single_mode_fiber_injection():
    grid = make_focal_grid(16, 4)
    mode_1 = make_gaussian_fiber_mode(1)

    def mode_2(grid):
        return mode_1(grid) * 1j

    for mode in [mode_1, mode_2]:
        smf = SingleModeFiberInjection(grid, mode)

        wf = Wavefront(mode(grid))
        wf.total_power = 1

        post_fiber_wf = smf.forward(wf)

        # This wavefront should fully couple into the fiber.
        assert np.allclose(post_fiber_wf.electric_field, 1)
        assert np.allclose(post_fiber_wf.total_power, 1)

        pre_fiber_wf = smf.backward(post_fiber_wf)

        # Power should be conserved when injecting a perfect mode.
        assert np.allclose(pre_fiber_wf.electric_field, wf.electric_field)
        assert np.allclose(pre_fiber_wf.total_power, 1)

        wf = Wavefront(mode(grid) * grid.x)
        wf.total_power = 1

        post_fiber_wf = smf.forward(wf)

        # This wavefront should not couple at all into the fiber.
        assert np.allclose(post_fiber_wf.total_power, 0)

def check_thin_lens(wf, lens, num_steps, focal_length):
    dz = focal_length / (num_steps / 2)
    prop = FresnelPropagator(wf.electric_field.grid, dz)

    wavefront = lens(wf)

    z = [0]
    peak = [wavefront.power.max()]

    for i in range(num_steps):
        wavefront = prop(wavefront)

        z.append(z[-1] + dz)
        peak.append(wavefront.power.max())

    print('z', z)
    print('peak', peak)

    return z, peak

def test_thin_lens():
    wavelength = 1e-6
    pupil_diameter = 5e-2
    num_steps = 20

    grid = make_pupil_grid(256, 2 * pupil_diameter)

    focal_length = 300e-1
    lens = ThinLens(focal_length, 1.5, 1e-6)

    aperture = evaluate_supersampled(make_circular_aperture(pupil_diameter), grid, 8)
    assert abs((lens.focal_length - focal_length) / focal_length) < 1e-10

    wf = Wavefront(aperture, wavelength)
    wf.total_power = 1

    z1, peak1 = check_thin_lens(wf, lens, num_steps, focal_length)

    lens.focal_length = 2 * focal_length
    z2, peak2 = check_thin_lens(wf, lens, num_steps, 2 * focal_length)

    lens.focal_length = 0.75 * focal_length
    z3, peak3 = check_thin_lens(wf, lens, num_steps, 0.75 * focal_length)

    assert abs(z1[np.argmax(peak1)] / focal_length - 1.0) < 0.01
    assert abs(z2[np.argmax(peak2)] / (2 * focal_length) - 1.0) < 0.01
    assert abs(z3[np.argmax(peak3)] / (0.75 * focal_length) - 1.0) < 0.01

def test_phase_grating():
    from scipy.special import jv
    grid = make_pupil_grid(128, 1)
    aperture = make_circular_aperture(1)(grid)

    cor = PerfectCoronagraph(aperture)
    wf = Wavefront(aperture)
    wf.total_power = 1.0

    amplitudes = np.linspace(0, np.pi, 31)
    diffraction_efficiency = np.array([cor(PhaseGrating(1 / 20, amp)(wf)).total_power for amp in amplitudes])
    eta = 1 - jv(0, amplitudes)**2
    err = eta - diffraction_efficiency

    assert np.allclose(err, 0, atol=1e-3)

    grating = PhaseGrating(1 / 20, np.pi / 2, lambda grid: np.sign(np.sin(2 * np.pi * grid.y)), orientation=0)
    wf_grating = cor(grating(wf))
    assert abs(wf_grating.total_power - 1) < 1e-15

    grating.orientation = np.pi / 2
    wf_grating = cor(grating(wf))
    assert abs(wf_grating.total_power - 1) < 1e-15

def test_thin_prism():
    nbk7 = get_refractive_index("N-BK7")
    wedge_angle = np.deg2rad(3. + 53.0 / 60.0)
    thin_prism = ThinPrism(wedge_angle, nbk7)

    test_wavelengths = np.linspace(500, 1000, 31) * 1e-9
    err = np.array([thin_prism.trace(wave) - (nbk7(wave) - 1) * wedge_angle for wave in test_wavelengths])

    assert np.allclose(err, 0, atol=1e-3)

def test_prism():
    nbk7 = get_refractive_index("N-BK7")
    wedge_angle = np.deg2rad(3. + 53.0 / 60.0)
    prism = Prism(0, wedge_angle, nbk7)

    test_wavelengths = np.array([650.0, 700.0, 750.0]) * 1e-9
    deviation_angles = np.deg2rad(np.array([2.00390481945681, 1.9982250862238, 1.9934348068561]))
    err = np.array([prism.trace(wave) - dev for wave, dev in zip(test_wavelengths, deviation_angles)])

    assert np.allclose(np.rad2deg(err), 0, atol=1e-3)
    assert np.allclose(prism.minimal_deviation_angle(750e-9), 0.03471595671032256)

    prism.prism_angle = 2 * np.deg2rad(3. + 53.0 / 60.0)
    assert np.allclose(prism.minimal_deviation_angle(750e-9), 0.06958405951915544)

    pupil_diameter = 1
    grid_diameter = 1.1 * pupil_diameter
    sr = np.mean(test_wavelengths) / pupil_diameter
    grid = make_pupil_grid(128, grid_diameter)
    aperture = make_circular_aperture(pupil_diameter)(grid)

    focal_grid = make_focal_grid(q=3, num_airy=15, spatial_resolution=sr)
    prop = FraunhoferPropagator(grid, focal_grid)

    for wi, wave in enumerate(test_wavelengths):
        wf = Wavefront(aperture, wave)
        wf.total_power = 1

        prism.orientation = 2 * np.pi / 3 * wi
        prism_compensation = TiltElement(-prism.trace(wave), orientation=2 * np.pi / 3 * wi)
        wf_deviated = prop(prism_compensation(prism(wf)))
        wf_foc = prop(wf)

        assert np.max(abs(wf_deviated.power - wf_foc.power) / wf_foc.power.max()) < 1e-8

def test_snells_law_tir():
    from hcipy.optics.dispersion_optics import snells_law

    # Dense to rare: refraction below the critical angle.
    incidence = np.deg2rad(30)
    assert np.allclose(snells_law(incidence, 1 / 1.5), np.arcsin(1.5 * np.sin(incidence)))

    # Dense to rare: total internal reflection above the critical angle.
    critical_angle = np.arcsin(1 / 1.5)
    assert np.allclose(snells_law(critical_angle, 1 / 1.5), np.pi / 2)

    assert np.isnan(snells_law(np.deg2rad(60), 1 / 1.5))

    # Rare to dense: no total internal reflection, even at large angles.
    incidence = np.deg2rad(60)
    assert np.allclose(snells_law(incidence, 1.5), np.arcsin(np.sin(incidence) / 1.5))

    # Reciprocity below the critical angle.
    assert np.allclose(snells_law(snells_law(incidence, 1.5), 1 / 1.5), incidence)

    # Array input: only rays undergoing total internal reflection are NaN.
    incidence = np.deg2rad([10, 20, 60])
    transmitted_angle = snells_law(incidence, 1 / 1.5)
    assert np.allclose(transmitted_angle[:2], np.arcsin(1.5 * np.sin(incidence[:2])))
    assert np.isnan(transmitted_angle[2])

    incidence = np.deg2rad([10, 20])
    assert np.allclose(snells_law(incidence, 1.5), np.arcsin(np.sin(incidence) / 1.5))

def test_fresnel_coefficients():
    n2 = 1.5
    n1 = 1.0

    r_s, r_p = fresnel_reflection_coefficients(n1, n2, 0)
    assert np.allclose(abs(r_s)**2, abs(r_p)**2)

    theoretical_reflection = (abs(n2 - n1))**2 / (abs(n2 + n1))**2
    assert np.allclose(abs(r_s)**2, theoretical_reflection)

    t_s, t_p = fresnel_transmission_coefficients(n1, n2, 0)
    assert np.allclose(abs(t_s)**2, abs(t_p)**2)

    theoretical_transmission = (1 - theoretical_reflection)
    assert np.allclose(np.real(n2 / n1) * abs(t_s)**2, theoretical_transmission)

def test_photonic_lantern():
    focal_grid = make_focal_grid(4, 5)
    lp_modes = make_lp_modes(focal_grid, 1.5 * np.pi, 1.4)
    mspl = PhotonicLantern(lp_modes)

    for n, mode in enumerate(lp_modes):
        wf = Wavefront(mode)
        output = mspl(wf).intensity

        ref_output = np.zeros(len(lp_modes))
        ref_output[n] = 1

        assert np.allclose(output, ref_output)

def test_power_law_errors():
    pupil_diameter = 1.0
    pupil_grid = make_pupil_grid(64, 2.0)

    aperture = evaluate_supersampled(make_circular_aperture(pupil_diameter), pupil_grid, 4)
    large_aperture = evaluate_supersampled(make_circular_aperture(2 * pupil_diameter), pupil_grid, 4)
    zernike_modes = make_zernike_basis(3, pupil_diameter, pupil_grid)
    cutoff_freq = 2 * np.pi * 10 / pupil_diameter

    fft = FastFourierTransform(pupil_grid)
    fourier_mask = make_circular_aperture(2 * 2 * np.pi * 10 / pupil_diameter)(fft.output_grid)

    screen = make_power_law_error(pupil_grid, 0.1, 2 * pupil_diameter, exponent=-2.5, aperture=None, remove_modes=None)
    assert abs((np.ptp(screen[large_aperture > 0]) - 0.1) / 0.1) < 1e-10

    screen = make_power_law_error(pupil_grid, 0.1, 2 * pupil_diameter, exponent=-1.0, aperture=None, remove_modes=None)
    assert abs((np.ptp(screen[large_aperture > 0]) - 0.1) / 0.1) < 1e-10

    screen = make_power_law_error(pupil_grid, 0.1, 2 * pupil_diameter, exponent=-4.5, aperture=aperture, remove_modes=zernike_modes)
    assert np.all(np.abs(zernike_modes.coefficients_for(screen)) < 5e-4)

    screen = make_high_pass_power_law_error(pupil_grid, 0.1, 2 * pupil_diameter, cutoff_freq, exponent=-2.5, aperture=None)
    fk = abs(fft.forward(screen))**2
    assert np.ptp(fk[fourier_mask > 0]) < 1e-6

    screen = make_high_pass_power_law_error(pupil_grid, 0.1, 2 * pupil_diameter, cutoff_freq, exponent=-2.5, aperture=aperture)
    fk = abs(fft.forward(screen))**2
    assert np.ptp(fk[fourier_mask > 0]) < 1e-6

radius_of_curvature = 1
conic_constant = -0.5
aspheric_coefficients = [1e-3, 1e-5]

sags = [
    pytest.param(spherical_surface_sag(radius_of_curvature), id='spherical'),
    pytest.param(parabolic_surface_sag(radius_of_curvature), id='parabolic'),
    pytest.param(conical_surface_sag(radius_of_curvature, conic_constant), id='conical'),
    pytest.param(even_aspheric_surface_sag(radius_of_curvature, conic_constant, aspheric_coefficients), id='even_aspheric'),
]

@pytest.mark.parametrize('sag', sags)
def test_surface_profile_rotational_symmetry(sag):
    angle = 1

    grid = make_pupil_grid(128, 1)
    rotated_grid = grid.rotated(angle)

    field_original = sag(grid)
    field_rotated = sag(rotated_grid)

    assert is_field(field_original)
    assert is_field(field_rotated)
    assert np.allclose(field_original, field_rotated, equal_nan=True)

def test_surface_profile_fill_value():
    radius_of_curvature = 1
    grid_large = make_pupil_grid(128, 2)

    with warnings.catch_warnings():
        # Suppress the warning about NaNs being produced.
        warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value encountered in sqrt")

        spherical_sag_nan = spherical_surface_sag(radius_of_curvature)(grid_large)
        assert np.any(np.isnan(spherical_sag_nan))

    fill_value = -123
    spherical_sag_filled = spherical_surface_sag(radius_of_curvature, fill_value=fill_value)(grid_large)
    assert not np.any(np.isnan(spherical_sag_filled))
    assert np.any(spherical_sag_filled == fill_value)

    spherical_sag_max = spherical_surface_sag(radius_of_curvature, fill_value='max')(grid_large)
    assert not np.any(np.isnan(spherical_sag_max))
    assert np.allclose(np.nanmax(spherical_sag_nan), np.max(spherical_sag_max))

    spherical_sag_min = spherical_surface_sag(radius_of_curvature, fill_value='min')(grid_large)
    assert not np.any(np.isnan(spherical_sag_min))
    assert np.allclose(np.nanmin(spherical_sag_nan), np.min(spherical_sag_min))

@pytest.mark.parametrize('w0,z,wavelength', [
    (1e-3, 0.5, 500e-9),
    (2e-3, 1.0, 1e-6),
    (0.5e-3, 0.0, 633e-9),
    (1e-3, -0.5, 500e-9),
])
def test_gaussian_beam_initialization_and_properties(w0, z, wavelength):
    beam = GaussianBeam(w0, z, wavelength)

    assert beam.w0 == w0
    assert beam.z == z
    assert beam.wavelength == wavelength
    assert beam.beam_waist == w0

    zR = np.pi * w0**2 / wavelength
    assert np.isclose(beam.zR, zR)
    assert np.isclose(beam.rayleigh_distance, zR)

    assert np.isclose(beam.q, z + 1j * zR)
    assert np.isclose(beam.complex_beam_parameter, z + 1j * zR)

    theta = wavelength / (np.pi * w0)
    assert np.isclose(beam.theta, theta)
    assert np.isclose(beam.beam_divergence, theta)

    if abs(z) < 1e-16:
        assert np.isinf(beam.R)
        assert np.isinf(beam.radius_of_curvature)
    else:
        R = z * (1 + (zR / z)**2)
        assert np.isclose(beam.R, R)
        assert np.isclose(beam.radius_of_curvature, R)

    psi = np.arctan(z / zR)
    assert np.isclose(beam.psi, psi)
    assert np.isclose(beam.gouy_phase, psi)

    w = w0 * np.sqrt(1 + (z / zR)**2)
    assert np.isclose(beam.w, w)
    assert np.isclose(beam.beam_radius, w)

    fwhm = w * np.sqrt(2 * np.log(2))
    assert np.isclose(beam.FWHM, fwhm)
    assert np.isclose(beam.full_width_half_maximum, fwhm)

    k = 2 * np.pi / wavelength
    assert np.isclose(beam.k, k)
    assert np.isclose(beam.wavenumber, k)

def test_gaussian_beam_setters():
    beam = GaussianBeam(1e-3, 0.5, 500e-9)
    wavelength = beam.wavelength

    zR_old = beam.zR
    beam.beam_waist = 2e-3
    assert beam.w0 == 2e-3
    assert beam.zR != zR_old
    assert np.isclose(beam.zR, np.pi * (2e-3)**2 / wavelength)

    beam.w0 = 1e-3
    new_zR = 2 * beam.zR
    beam.zR = new_zR
    assert np.isclose(beam.w0, np.sqrt(new_zR * wavelength / np.pi))

    beam.w0 = 1e-3
    new_q = 1.0 + 2.0j * beam.zR
    beam.q = new_q
    assert np.isclose(beam.z, 1.0)
    assert np.isclose(beam.zR, np.imag(new_q))

    beam.w0 = 1e-3
    beam.z = 0.5
    new_theta = 2 * beam.theta
    beam.theta = new_theta
    assert np.isclose(beam.w0, wavelength / (new_theta * np.pi))

    beam.w0 = 1e-3
    beam.z = 0.5
    new_k = 2 * beam.k
    beam.k = new_k
    assert np.isclose(beam.wavelength, 2 * np.pi / new_k)

def test_gaussian_beam_evaluate():
    w0 = 1e-3
    z = 0.5
    wavelength = 500e-9
    beam = GaussianBeam(w0, z, wavelength)

    for grid in [
        make_pupil_grid(64, 4e-3),
        CartesianGrid(UnstructuredCoords(([0], [0]))),
    ]:
        wf = beam.evaluate(grid)
        assert isinstance(wf, Wavefront)
        assert np.isclose(wf.wavelength, wavelength)
        assert wf.electric_field.grid is grid

    grid = CartesianGrid(UnstructuredCoords(([0], [0])))
    wf = beam(grid)
    w, R, psi, k = beam.w, beam.R, beam.psi, beam.k
    expected = (w0 / w) * np.exp(-1j * (k * z + k * 0 / (2 * R) - psi))
    assert np.isclose(wf.electric_field[0], expected)

    grid2 = make_pupil_grid(64, 4e-3)
    assert np.allclose(beam.evaluate(grid2).electric_field, beam(grid2).electric_field)

class _TrackingDynamicOpticalSystem(DynamicOpticalSystem):
    def __init__(self):
        super().__init__()
        self.integrate_calls = []

    def integrate(self, dt):
        self.integrate_calls.append(dt)

def test_dynamic_optical_system_init_and_evolve():
    system = DynamicOpticalSystem()
    assert system.callbacks == []
    assert system.t == 0
    assert system.callback_counter == 0

    system.add_callback(1.0, lambda: None)
    assert len(system.callbacks) == 1
    assert system.callback_counter == 1

    t, counter, callback = system.callbacks[0]
    assert t == 1.0
    assert counter == 0

    system.evolve_until(2.0)

    with pytest.raises(ValueError, match='Backwards'):
        system.evolve_until(1.0)

def test_dynamic_optical_system_evolve_until():
    system = _TrackingDynamicOpticalSystem()

    # No integrate calls when evolving to the current time.
    system.evolve_until(0.0)
    assert system.t == 0.0
    assert system.integrate_calls == []

    # One integrate call when evolving with no callbacks.
    system.evolve_until(5.0)
    assert system.integrate_calls == [5.0]

def test_dynamic_optical_system_evolve_until_with_callbacks():
    events = []
    system = _TrackingDynamicOpticalSystem()
    system.add_callback(2.0, lambda: events.append('a'))
    system.add_callback(4.0, lambda: events.append('b'))
    system.add_callback(6.0, lambda: events.append('c'))

    system.evolve_until(5.0)
    assert system.t == 5.0
    assert events == ['a', 'b']
    assert system.integrate_calls == [2.0, 2.0, 1.0]
    assert len(system.callbacks) == 1

    system.evolve_until(6.0)
    assert events == ['a', 'b', 'c']
    assert system.integrate_calls == [2.0, 2.0, 1.0, 1.0]
    assert len(system.callbacks) == 0

def test_dynamic_optical_system_evolve_until_multiple_callbacks_same_time():
    events = []
    system = _TrackingDynamicOpticalSystem()
    system.add_callback(2.0, lambda: events.append('a'))
    system.add_callback(2.0, lambda: events.append('b'))

    system.evolve_until(5.0)
    assert events == ['a', 'b']
    assert system.integrate_calls == [2.0, 3.0]

def test_dynamic_optical_system_callback_adds_callback_during_evolution():
    events = []
    system = _TrackingDynamicOpticalSystem()

    def first():
        events.append('first')
        system.add_callback(4.0, lambda: events.append('second'))

    system.add_callback(2.0, first)
    system.evolve_until(5.0)
    assert events == ['first', 'second']

@pytest.mark.parametrize('dt', [1e-9, 1e-6])
def test_dynamic_optical_system_short_exposures(dt):
    system = _TrackingDynamicOpticalSystem()
    events = []
    system.add_callback(dt, lambda: events.append(system.t))
    system.add_callback(dt, lambda: events.append(system.t))
    system.evolve_until(2 * dt)
    assert events == [dt, dt]
    assert system.integrate_calls == [dt, dt]
    assert system.t == 2 * dt

def test_dynamic_optical_system_rejects_past_callback():
    system = _TrackingDynamicOpticalSystem()
    system.evolve_until(2)
    with pytest.raises(ValueError, match='past'):
        system.add_callback(1, lambda: None)
    assert system.callbacks == []
    assert system.callback_counter == 0
    events = []
    system.add_callback(2, lambda: events.append(system.t))
    system.evolve_until(2)
    assert events == [2]
    assert system.integrate_calls == [2]

@pytest.mark.parametrize('t', [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('operation', ['schedule', 'evolve'])
def test_dynamic_optical_system_rejects_nonfinite_time(t, operation):
    system = _TrackingDynamicOpticalSystem()
    system.add_callback(1, lambda: None)
    pending = list(system.callbacks)
    with pytest.raises(ValueError, match='finite'):
        if operation == 'schedule':
            system.add_callback(t, lambda: None)
        else:
            system.evolve_until(t)
    assert system.t == 0
    assert system.callbacks == pending
    assert system.callback_counter == 1
    assert system.integrate_calls == []

@pytest.mark.parametrize('callback', [None, 1, 'callback'])
def test_dynamic_optical_system_rejects_noncallable(callback):
    system = _TrackingDynamicOpticalSystem()
    events = []
    system.add_callback(1, lambda: events.append(system.t))
    with pytest.raises(TypeError, match='callable'):
        system.add_callback(0.5, callback)
    assert system.callback_counter == 1
    system.evolve_until(1)
    assert events == [1]
    assert system.integrate_calls == [1]

def test_dynamic_optical_system_preserves_event_on_integration_error():
    class FailingSystem(_TrackingDynamicOpticalSystem):
        fail = True

        def integrate(self, dt):
            if self.fail:
                raise RuntimeError('integration failed')
            super().integrate(dt)

    system = FailingSystem()
    events = []
    system.add_callback(1, lambda: events.append(system.t))
    pending = list(system.callbacks)
    with pytest.raises(RuntimeError, match='integration failed'):
        system.evolve_until(2)
    assert system.t == 0
    assert system.callbacks == pending
    assert events == []
    system.fail = False
    system.evolve_until(2)
    assert events == [1]
    assert system.integrate_calls == [1, 1]
    assert system.t == 2

def test_dynamic_optical_system_same_time_insertion():
    system = _TrackingDynamicOpticalSystem()
    events = []

    def first():
        events.append('first')
        system.add_callback(system.t, lambda: events.append('third'))

    system.add_callback(1, first)
    system.add_callback(1, lambda: events.append('second'))
    system.evolve_until(1)
    assert events == ['first', 'second', 'third']
    assert system.integrate_calls == [1]

def test_dynamic_optical_system_callback_error_is_not_replayed():
    system = _TrackingDynamicOpticalSystem()
    events = []

    def fail():
        events.append('failed')
        raise RuntimeError('callback failed')

    system.add_callback(1, fail)
    system.add_callback(1, lambda: events.append('second'))
    with pytest.raises(RuntimeError, match='callback failed'):
        system.evolve_until(2)
    assert system.t == 1
    system.evolve_until(2)
    assert events == ['failed', 'second']
    assert system.integrate_calls == [1, 1]

def test_apodizer_roundtrip():
    grid = make_pupil_grid(64)
    wf = Wavefront(grid.ones(), 1e-6)
    apod = Apodizer(np.exp(1j * Field(grid.ones(), grid)))

    wf2 = apod.backward(apod.forward(wf))

    assert np.allclose(wf.electric_field, wf2.electric_field)

def test_apodizer_callable():
    grid = make_pupil_grid(64)
    wf = Wavefront(grid.ones(), 1e-6)
    apod = Apodizer(lambda wl: np.exp(1j * (wl / 1e-6)))

    wf2 = apod.backward(apod.forward(wf))

    assert np.allclose(wf.electric_field, wf2.electric_field)

def test_phase_apodizer_roundtrip():
    grid = make_pupil_grid(64)
    wf = Wavefront(grid.ones(), 1e-6)
    phase = zernike(2, 0)(grid)
    apod = PhaseApodizer(phase)

    wf2 = apod.backward(apod.forward(wf))

    assert np.allclose(wf.electric_field, wf2.electric_field)

def test_surface_apodizer_scalar_n():
    grid = make_pupil_grid(64)
    wf = Wavefront(grid.ones(), 1e-6)
    sag = Field(0.1 * grid.ones(), grid)
    sa = SurfaceApodizer(sag, 1.5)

    wf2 = sa.backward(sa.forward(wf))

    assert np.allclose(wf.electric_field, wf2.electric_field)

def test_surface_apodizer_callable_n():
    grid = make_pupil_grid(64)
    wf = Wavefront(grid.ones(), 1e-6)
    sag = Field(0.1 * grid.ones(), grid)
    sa = SurfaceApodizer(sag, lambda wl: 1.5 + (wl - 1e-6) * 1e4)

    wf2 = sa.backward(sa.forward(wf))

    assert np.allclose(wf.electric_field, wf2.electric_field)

def test_complex_surface_apodizer_roundtrip():
    grid = make_pupil_grid(64)
    wf = Wavefront(grid.ones(), 1e-6)
    csa = ComplexSurfaceApodizer(np.exp(1j * Field(grid.ones(), grid)), Field(0.1 * grid.ones(), grid), 1.5)

    wf2 = csa.backward(csa.forward(wf))

    assert np.allclose(wf.electric_field, wf2.electric_field)

def test_complex_surface_apodizer_callable():
    grid = make_pupil_grid(64)
    wf = Wavefront(grid.ones(), 1e-6)
    csa = ComplexSurfaceApodizer(lambda wl: np.exp(1j * (wl / 1e-6)), Field(0.1 * grid.ones(), grid), lambda wl: 1.5 + (wl - 1e-6) * 1e4)

    wf2 = csa.backward(csa.forward(wf))

    assert np.allclose(wf.electric_field, wf2.electric_field)

def test_multiplexed_complex_surface_apodizer_roundtrip():
    grid = make_pupil_grid(64)
    wf = Wavefront(grid.ones(), 1e-6)
    amp = np.exp(1j * Field(0.5 * np.ones(grid.size), grid))
    surf = Field(0.1 * grid.ones(), grid)
    mcsa = MultiplexedComplexSurfaceApodizer([amp], [surf], 1.5)

    wf2 = mcsa.backward(mcsa.forward(wf))

    assert np.allclose(wf.electric_field, wf2.electric_field)

def test_multiplexed_complex_surface_apodizer_multi():
    grid = make_pupil_grid(64)
    wf = Wavefront(grid.ones(), 1e-6)
    amps = [np.exp(1j * Field(0.5 * np.ones(grid.size), grid)), np.exp(1j * Field(0.3 * np.ones(grid.size), grid))]
    surfs = [Field(0.1 * grid.ones(), grid), Field(0.2 * grid.ones(), grid)]
    mcsa = MultiplexedComplexSurfaceApodizer(amps, surfs, 1.5)

    wf_out = mcsa.forward(wf)
    wf_back = mcsa.backward(wf_out)

    assert np.all(np.isfinite(wf_back.electric_field))

def test_multiplexed_complex_surface_apodizer_callable():
    grid = make_pupil_grid(64)
    wf = Wavefront(grid.ones(), 1e-6)
    amps = [lambda wl: np.exp(1j * 0.5 * (wl / 1e-6)), lambda wl: np.exp(1j * 0.3 * (wl / 1e-6))]
    surfs = [Field(0.1 * grid.ones(), grid), Field(0.2 * grid.ones(), grid)]
    mcsa = MultiplexedComplexSurfaceApodizer(amps, surfs, lambda wl: 1.5 + (wl - 1e-6) * 1e4)

    wf_out = mcsa.forward(wf)
    wf_back = mcsa.backward(wf_out)

    assert np.all(np.isfinite(wf_back.electric_field))

def test_multiplexed_complex_surface_apodizer_deprecated_params():
    grid = make_pupil_grid(64)
    amps = [Field(0.5 * np.ones(grid.size), grid)]
    surfs = [Field(0.1 * grid.ones(), grid)]

    with pytest.warns(DeprecationWarning):
        mcsa = MultiplexedComplexSurfaceApodizer(None, None, 1.5, amplitude=amps, surface=surfs)

    assert len(mcsa.amplitudes) == 1

def test_tilt_element_roundtrip():
    grid = make_pupil_grid(64)
    wf = Wavefront(grid.ones(), 1e-6)
    tilt = TiltElement(0.05)

    wf2 = tilt.backward(tilt.forward(wf))

    assert np.allclose(wf.electric_field, wf2.electric_field)

def test_tilt_element_callable_n():
    grid = make_pupil_grid(64)
    wf = Wavefront(grid.ones(), 1e-6)
    tilt = TiltElement(0.05, refractive_index=lambda wl: 1.5 + (wl - 1e-6) * 1e4)

    wf2 = tilt.backward(tilt.forward(wf))

    assert np.allclose(wf.electric_field, wf2.electric_field)

def test_thin_prism_forward_backward():
    grid = make_pupil_grid(64)
    wf = Wavefront(grid.ones(), 1e-6)
    tp = ThinPrism(np.deg2rad(3), 1.5)

    wf2 = tp.backward(tp.forward(wf))

    assert np.allclose(wf.electric_field, wf2.electric_field)

def test_prism_roundtrip():
    grid = make_pupil_grid(64)
    wf = Wavefront(grid.ones(), 1e-6)
    p = Prism(0, np.deg2rad(3), 1.5)

    wf2 = p.backward(p.forward(wf))

    assert np.allclose(wf.electric_field, wf2.electric_field)

def test_prism_prism_sag():
    grid = make_pupil_grid(64)
    p = Prism(0, np.deg2rad(3), 1.5)

    sag = p.prism_sag(grid, 1e-6)

    assert isinstance(sag, Field)
    assert sag.grid is grid

def test_phase_grating_roundtrip():
    grid = make_pupil_grid(128, 1)
    wf = Wavefront(grid.ones(), 1e-6)
    g = PhaseGrating(1 / 20, np.pi / 2)

    wf2 = g.backward(g.forward(wf))

    assert np.allclose(wf.electric_field, wf2.electric_field)

def test_thin_lens_backward():
    grid = make_pupil_grid(256, 1)
    wf = Wavefront(grid.ones(), 1e-6)
    lens = ThinLens(300e-1, 1.5, 1e-6)

    wf2 = lens.backward(lens.forward(wf))

    assert np.allclose(wf.electric_field, wf2.electric_field)

def test_surface_aberration_at_distance():
    grid = make_pupil_grid(64, 1)
    wf = Wavefront(grid.ones(), 1e-6)
    aberration = SurfaceAberration(grid, 1e-7, 1, exponent=-3)
    sad = SurfaceAberrationAtDistance(grid, aberration, 100e-3)

    wf_out = sad.forward(wf)
    wf_back = sad.backward(wf_out)

    assert np.allclose(wf.electric_field, wf_back.electric_field)

def test_simple_vibration_phase_matching():
    pupil_grid = make_pupil_grid(32)
    mode = pupil_grid.x

    vib = SimpleVibration(mode, 1e-6, 10, phase_0=0)
    vib.t = 0.5

    # Store the phase before setting a new frequency.
    phase_before = vib.phase
    vib.frequency = 20
    phase_after = vib.phase

    # Check that the phase varies contiguously with time and is not affected by changing the frequency.
    assert np.isclose(phase_before, phase_after)

def test_damped_oscillator_vibration():
    pupil_grid = make_pupil_grid(32)
    mode = pupil_grid.x

    # Test white noise driven oscillator with driving PSD of 1e-12 m^2/Hz
    driving_psd = 1e-12  # m^2/Hz
    vib = DampedHarmonicVibration(mode, natural_frequency=10.0, damping_ratio=0.1, driving_psd=driving_psd, seed=0)

    # Store initial displacement
    disp0 = vib.displacement

    # Test evolve_until
    vib.evolve_until(0.5)
    assert vib.t == 0.5

    # Test that evolution produces different values
    assert vib.displacement != disp0

    # Test forward/backward roundtrip
    wf = Wavefront(pupil_grid.ones(), wavelength=1e-6)
    wf_fwd = vib.forward(wf)
    wf_bwd = vib.backward(wf_fwd)
    assert np.allclose(wf.electric_field, wf_bwd.electric_field)

    # Test that backward evolution raises ValueError
    with pytest.raises(ValueError, match="Backwards evolution not allowed"):
        vib.evolve_until(0.3)

    # Test that invalid driving_psd raises ValueError
    with pytest.raises(ValueError, match="driving_psd must be"):
        DampedHarmonicVibration(mode, natural_frequency=10.0, damping_ratio=0.1, driving_psd=-1e-12)

    # Test that invalid damping ratio raises ValueError
    with pytest.raises(ValueError, match="damping ratio"):
        DampedHarmonicVibration(mode, natural_frequency=10.0, damping_ratio=0, driving_psd=driving_psd)

def test_damped_oscillator_vibration_stationary_distribution():
    pupil_grid = make_pupil_grid(32)
    mode = pupil_grid.x

    # Test that stationary distribution matches theoretical RMS
    driving_psd = 1e-12  # m^2/Hz
    vib = DampedHarmonicVibration(mode, natural_frequency=10.0, damping_ratio=0.1, driving_psd=driving_psd, seed=0)

    # Evolve for 5000 timesteps to reach stationary distribution
    positions = []
    for i in range(5000):
        vib.evolve_until(i * 0.01)
        positions.append(vib.displacement)

    # Check that measured RMS matches theoretical within 15%
    rms_measured = np.std(positions[100:])  # Skip initial transient
    rms_target = vib.rms_displacement
    ratio = rms_measured / rms_target

    assert 0.85 < ratio < 1.15, f"RMS ratio {ratio:.3f} is outside acceptable range [0.85, 1.15]"

def test_dynamic_surface_aberration_mode_count_mismatch():
    from hcipy.util import StateSpaceDynamics, ar_to_state_space

    ar_coeffs = np.array([0.5, -0.3])
    A, B, C = ar_to_state_space(ar_coeffs, noise_variance=0.01, dt=0.01)
    dynamics = StateSpaceDynamics(A, B, C)

    grid = make_pupil_grid(16)
    mode = grid.ones()
    modes = ModeBasis([mode, mode])

    with pytest.raises(ValueError):
        DynamicSurfaceAberration(modes, dynamics, refractive_index=1.5)

def test_dynamic_surface_aberration_forward_backward():
    from hcipy.util import StateSpaceDynamics, ar_to_state_space

    ar_coeffs = np.array([0.5, -0.3])
    A, B, C = ar_to_state_space(ar_coeffs, noise_variance=0.01, dt=0.01)
    dynamics = StateSpaceDynamics(A, B, C, seed=42)

    grid = make_pupil_grid(16)
    mode = grid.ones()
    modes = ModeBasis([mode])

    vib = DynamicSurfaceAberration(modes, dynamics, refractive_index=1.5)
    vib.evolve_until(0.5)

    wf = Wavefront(mode)

    assert np.allclose(wf.electric_field, vib.backward(vib.forward(wf)).electric_field)
    assert np.allclose(wf.electric_field, vib.forward(vib.backward(wf)).electric_field)

def test_dynamic_surface_aberration_refractive_index():
    from hcipy.util import StateSpaceDynamics, ar_to_state_space

    ar_coeffs = np.array([0.5, -0.3])
    A, B, C = ar_to_state_space(ar_coeffs, noise_variance=0.01, dt=0.01)
    dynamics = StateSpaceDynamics(A, B, C, seed=42)

    grid = make_pupil_grid(16)
    mode = grid.ones()
    modes = ModeBasis([mode])

    # Test with refractive_index as float
    vib_float = DynamicSurfaceAberration(modes, dynamics, refractive_index=1.5)
    vib_float.evolve_until(0.1)

    # Test with refractive_index as callable (chromatic)
    vib_callable = DynamicSurfaceAberration(modes, dynamics, refractive_index=lambda wl: 1.5 + 0.1 / wl)
    vib_callable.evolve_until(0.1)
