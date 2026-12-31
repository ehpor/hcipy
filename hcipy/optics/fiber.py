import numpy as np
from .optical_element import OpticalElement, AgnosticOpticalElement, make_agnostic_forward, make_agnostic_backward
from .wavefront import Wavefront
from ..mode_basis import ModeBasis, make_lp_modes
from ..field import Field, CartesianGrid, RegularCoords

def make_gaussian_fiber_mode(mode_field_diameter):
    '''The Gaussian approximation of a fiber mode.

    Parameters
    ----------
    mode_field_diameter : scalar
        The mode field diameter of the fiber.

    Returns
    -------
    Field generator
        The Gaussian fiber mode.
    '''
    def func(grid):
        if grid.is_('cartesian'):
            r2 = grid.x**2 + grid.y**2
        else:
            r2 = grid.as_('polar').r**2

        # Compute and normalize the Gaussian function.
        mode_field_radius = 0.5 * mode_field_diameter
        res = np.exp(-r2 / mode_field_radius**2)
        res *= np.sqrt(2 / np.pi) / mode_field_radius

        return Field(res, grid)

    return func

class StepIndexFiber(AgnosticOpticalElement):
    '''A step-index fiber.

    The modal behaviour of the step-index fiber depends on the input parameters.

    Parameters
    ----------
    core_radius : scalar
        The radius of the high-index core.
    NA : scalar or function of wavelength
        The numerical aperture of the fiber.
    fiber_length : scalar
        The length of the optical fiber.
    position : array_like
        The 2D position of the fiber in the optical plane.
    cladding_refractive_index : scalar or function of wavelength
        The refractive index of the cladding. Together with the numerical aperture, this sets the
        propagation constants of the modes. The default is an approximate value for fused silica
        in the near infrared.
    '''
    def __init__(self, core_radius, NA, fiber_length, position=None, cladding_refractive_index=1.45):
        super().__init__(True, True)

        self._core_radius = core_radius
        self._NA = NA
        self.fiber_length = fiber_length

        self._position = np.zeros((2,)) if position is None else np.array(position)
        self._cladding_refractive_index = cladding_refractive_index

    def make_instance(self, instance_data, input_grid, output_grid, wavelength):
        monochromatic_V = self.V(wavelength)

        instance_data.NA = self.evaluate_parameter(self._NA, input_grid, output_grid, wavelength)

        cladding_refractive_index = self.evaluate_parameter(self._cladding_refractive_index, input_grid, output_grid, wavelength)

        instance_data.fiber_modes, instance_data.beta = make_lp_modes(
            input_grid.shifted(-self._position),
            monochromatic_V,
            self.core_radius,
            return_betas=True,
            cladding_wavenumber=2 * np.pi / wavelength * cladding_refractive_index
        )

    def num_modes(self, wavelength):
        '''The approximate number of modes of the fiber.
        '''
        V = self.V(wavelength)
        return V**2 / 2

    def V(self, wavelength):  # noqa: N802
        '''The normalized frequency parameter for step-index fibers.
        '''
        NA = self.evaluate_parameter(self.NA, None, None, wavelength)

        return 2 * np.pi / wavelength * self.core_radius * NA

    def mode_field_radius(self, wavelength):
        '''The mode field radius of the fiber.

        The mode field radius is the radius of the gaussian beam best matched to the fundamental mode [Marcuse1977]_.

        .. [Marcuse1977] D. Marcuse 1977, "Loss analysis of single-mode fiber splices," The Bell System Technical Journal 56, 703-718 (2014)
        '''
        V = self.V(wavelength)
        w = self.core_radius * (0.65 + 1.619 / V**(3 / 2) + 2.879 / V**6)
        return w

    @property
    def core_radius(self):
        '''The core radius of this fiber.
        '''
        return self._core_radius

    @core_radius.setter
    def core_radius(self, core_radius):
        self._core_radius = core_radius
        self.clear_cache()

    @property
    def position(self):
        '''The 2D position of the fiber.
        '''
        return self._position

    @position.setter
    def position(self, position):
        self._position = np.array(position)
        self.clear_cache()

    @property
    def NA(self):  # noqa: N802
        '''The numerical aperture of this fiber.
        '''
        return self._NA

    @NA.setter
    def NA(self, NA):  # noqa: N802
        self._NA = NA
        self.clear_cache()

    numerical_aperture = NA

    @property
    def cladding_refractive_index(self):
        '''The refractive index of the cladding of this fiber.
        '''
        return self._cladding_refractive_index

    @cladding_refractive_index.setter
    def cladding_refractive_index(self, cladding_refractive_index):
        self._cladding_refractive_index = cladding_refractive_index

        self.clear_cache()

    def get_input_grid(self, output_grid, wavelength):
        return output_grid

    def get_output_grid(self, input_grid, wavelength):
        return input_grid

    @make_agnostic_forward
    def modal_decomposition(self, instance_data, wavefront):
        '''Decompose the input wavefront into the modal distribution of the fiber.

        Parameters
        ----------
        wavefront : Wavefront
            The incoming wavefront.

        Returns
        -------
        array_like
            The modal coefficients.
        '''

        M = instance_data.fiber_modes.transformation_matrix
        mode_coefficients = np.einsum('...i, ij->...j', wavefront.electric_field * wavefront.grid.weights, M.conj())
        return mode_coefficients

    @make_agnostic_forward
    def forward(self, instance_data, wavefront):
        '''Forward propagate the light through the fiber.

        Parameters
        ----------
        wavefront : Wavefront
            The incoming wavefront.

        Returns
        -------
        Wavefront
            The wavefront that exits the fiber.
        '''
        M = instance_data.fiber_modes.transformation_matrix
        mode_coefficients = np.einsum('...i, ij->...j', wavefront.electric_field * wavefront.grid.weights, M.conj())
        output_electric_field = np.einsum('...i, ij->...j', mode_coefficients * np.exp(1j * instance_data.beta * self.fiber_length), M.T)
        output_electric_field = Field(output_electric_field, wavefront.grid)

        return Wavefront(output_electric_field, wavefront.wavelength, wavefront.input_stokes_vector)

    @make_agnostic_backward
    def backward(self, instance_data, wavefront):
        '''Backward propagate the light through the fiber.

        Parameters
        ----------
        wavefront : Wavefront
            The incoming wavefront.

        Returns
        -------
        Wavefront
            The wavefront that exits the fiber.
        '''
        M = instance_data.fiber_modes.transformation_matrix
        mode_coefficients = np.einsum('...i, ij->...j', wavefront.electric_field * wavefront.grid.weights, M.conj())
        output_electric_field = np.einsum('...i, ij->...j', mode_coefficients * np.exp(-1j * instance_data.beta * self.fiber_length), M.T)
        output_electric_field = Field(output_electric_field, wavefront.grid)

        return Wavefront(output_electric_field, wavefront.wavelength, wavefront.input_stokes_vector)

class SingleModeFiberInjection(OpticalElement):
    '''Injection into a single mode fiber.

    Parameters
    ----------
    input_grid : Grid
        The grid of the incoming wavefront.
    mode : Field generator
        The mode of the fiber.
    position : array_like
        The 2D position of the fiber. If this is None, the fiber will be located at (0, 0).
    '''
    def __init__(self, input_grid, mode, position=None):
        self.input_grid = input_grid

        if position is None:
            position = np.zeros(2)
        else:
            position = np.array(position)

        self.output_grid = CartesianGrid(RegularCoords([1, 1], [1, 1], position))
        self.output_grid.weights = 1

        # Compute the fiber mode and normalize.
        self.mode = mode(self.input_grid.shifted(-position))
        self.mode.grid = self.input_grid
        self.mode /= np.sqrt(np.sum(np.abs(self.mode)**2 * self.input_grid.weights))

    def forward(self, wavefront):
        '''Forward propagate the light through the fiber.

        Parameters
        ----------
        wavefront : Wavefront
            The incoming wavefront.

        Returns
        -------
        Wavefront
            The complex amplitude of the single-mode fiber per polarization component.
        '''
        output = np.sum(wavefront.electric_field * self.mode.conj() * self.input_grid.weights,
                        axis=-1, keepdims=True)

        output = Field(output, self.output_grid)

        return Wavefront(output, wavefront.wavelength, wavefront.input_stokes_vector)

    def backward(self, wavefront):
        '''Backwards propagate the light through the fiber.

        Parameters
        ----------
        wavefront : Wavefront
            The complex amplitude for the single-mode fiber per polarization component.

        Returns
        -------
        Wavefront
            The outgoing wavefront.
        '''
        output = wavefront.electric_field * self.mode
        output = Field(output, self.input_grid)

        return Wavefront(output, wavefront.wavelength, wavefront.input_stokes_vector)

class SingleModeFiberArray(OpticalElement):
    def __init__(self, input_grid, fiber_grid, mode, *args, **kwargs):
        '''An array of single-mode fibers.

        This implementation assumes orthogonality of the different fibers. It
        does not attempt to perform any orthogonalization of the fibers. This
        may lead to creation of light power.

        Additionally, all fiber modes are assumed to be independent of wavelength.

        Parameters
        ----------
        input_grid : Grid
            The grid on which the input wavefront is defined.
        fiber_grid : Grid
            The centers of each of the single-mode fibers.
        mode : function
            The mode of the single-mode fibers. The function should take a grid
            and return the amplitude of the fiber mode.
        '''
        self.input_grid = input_grid
        self.fiber_grid = fiber_grid

        self.fiber_modes = [mode(input_grid.shifted(-p), *args, **kwargs) for p in fiber_grid]
        self.fiber_modes = [m / np.sqrt(np.sum(np.abs(m)**2 * input_grid.weights)) for m in self.fiber_modes]
        self.fiber_modes = ModeBasis(self.fiber_modes)

        self.projection_matrix = self.fiber_modes.transformation_matrix

    def forward(self, wavefront):
        '''Forward propagate the light through the fiber array.

        Parameters
        ----------
        wavefront : Wavefront
            The incoming wavefront.

        Returns
        -------
        Wavefront
            The complex amplitudes per polarization component for each fiber.
        '''
        electric_field = wavefront.electric_field
        weighted_field = (electric_field * self.input_grid.weights).reshape((-1, self.input_grid.size))

        # Compute M^H (w * E) as conj(M^T conj(w * E)) to avoid a conjugated copy of M.
        res = self.projection_matrix.T.dot(weighted_field.conj().T).T.conj()
        res = res.reshape(electric_field.tensor_shape + (self.fiber_grid.size,))
        return Wavefront(Field(res, self.fiber_grid), wavefront.wavelength, wavefront.input_stokes_vector)

    def backward(self, wavefront):
        '''Backwards propagate the light through the fiber array.

        Parameters
        ----------
        wavefront : Wavefront
            The complex amplitudes per polarization component for each of the single-mode fibers.

        Returns
        -------
        Wavefront
            The outgoing wavefront.
        '''
        electric_field = wavefront.electric_field
        coefficients = electric_field.reshape((-1, self.fiber_grid.size))
        res = self.projection_matrix.dot(coefficients.T).T
        res = res.reshape(electric_field.tensor_shape + (self.input_grid.size,))
        return Wavefront(Field(res, self.input_grid), wavefront.wavelength, wavefront.input_stokes_vector)
