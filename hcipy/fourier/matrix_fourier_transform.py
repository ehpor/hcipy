import numpy as np
from scipy.linalg import get_blas_funcs
from .fourier_transform import FourierTransform, ComputationalComplexity, _get_float_and_complex_dtype
from ..field import Field
from ..config import Configuration
from .._math.fourier import dft_matrix_regular, dft_matrix_separated

class MatrixFourierTransform(FourierTransform):
    '''A Matrix Fourier Transform (MFT) object.

    This Fourier transform is based on the MFT described in [Soummer2007]_. It requires both
    the input and output grid to be separated in Cartesian coordinates. Additionally, due to
    current implementation limitations, this Fourier transform only supports one- and two-dimensional
    grids.

    .. [Soummer2007] Soummer et al. 2007, "Fast computation of Lyot-style
        coronagraph propagation".

    Parameters
    ----------
    input_grid : Grid
        The grid that is expected for the input field.
    output_grid : Grid
        The grid that is produced by the Fourier transform.
    precompute_matrices : boolean or None
        Whether to precompute the matrices used in the MFT. Turning this on will provide a 20-30%
        speedup, in exchange for higher memory usage.If this is False, the matrices will be
        calculated each time a Fourier transform is performed. If this is True, the matrices will be
        calculated once, and reused for future evaluations. If this is None, the choice will be
        determined by the configuration file.
    allocate_intermediate : boolean or None
        Whether to reserve memory for the intermediate result for the MFT. This provides a 5-10%
        speedup in exchange for higher memory usage. If this is None, the choice will be determined
        by the configuration file.

    Raises
    ------
    ValueError
        If the input grid is not separated in Cartesian coordinates, if it's not one- or two-
        dimensional, or if the output grid has a different dimension than the input grid.
    '''
    def __init__(self, input_grid, output_grid, precompute_matrices=None, allocate_intermediate=None):
        self.check_if_supported(input_grid, output_grid)

        self.input_grid = input_grid
        self.output_grid = output_grid

        self.shape_input = input_grid.shape
        self.shape_output = output_grid.shape

        self.ndim = input_grid.ndim

        # Get the value from the configuration file if left at default.
        if precompute_matrices is None:
            precompute_matrices = Configuration().mft_precompute_matrices
        self.precompute_matrices = precompute_matrices

        # Get the value from the configuration file if left at default.
        if allocate_intermediate is None:
            allocate_intermediate = Configuration().mft_allocate_intermediate
        self.allocate_intermediate = allocate_intermediate

        self.matrices_dtype = None
        self.intermediate_dtype = None
        self._remove_matrices()

    def _compute_matrices(self, dtype):
        '''Compute the matrices for the MFT using the specified data type.

        Parameters
        ---
        dtype : numpy data type
            The data type for which to calculate the matrices.
        '''
        # Set the correct complex and real data type, based on the input data type.
        float_dtype, complex_dtype = _get_float_and_complex_dtype(dtype)

        # Check if the matrices need to be (re)calculated.
        if self.matrices_dtype != complex_dtype:
            self.weights_input = (self.input_grid.weights).astype(float_dtype, copy=False)
            self.weights_output = (self.output_grid.weights / (2 * np.pi)**self.ndim).astype(float_dtype, copy=False)

            # If all input weights are all the same, use a scalar instead.
            if np.ndim(self.weights_input) == 0:
                self.weights_input = self.weights_input[()]
            elif np.all(self.weights_input == self.weights_input[0]):
                self.weights_input = self.weights_input[0]

            # If all output weights are all the same, use a scalar instead.
            if np.ndim(self.weights_output) == 0:
                self.weights_output = self.weights_output[()]
            elif np.all(self.weights_output == self.weights_output[0]):
                self.weights_output = self.weights_output[0]

            if self.ndim == 1:
                if self.input_grid.is_regular and self.output_grid.is_regular:
                    self.M = dft_matrix_regular(
                        self.output_grid.zero[0], self.input_grid.zero[0],
                        self.output_grid.delta[0], self.input_grid.delta[0],
                        self.output_grid.size, self.input_grid.size,
                        np, np.dtype(complex_dtype), conjugate=True)
                else:
                    self.M = dft_matrix_separated(self.output_grid.x, self.input_grid.x, conjugate=True).astype(complex_dtype, copy=False)
            elif self.ndim == 2:
                if self.input_grid.is_regular and self.output_grid.is_regular:
                    delta_in, dims_in, zero_in = self.input_grid.regular_coords
                    delta_out, dims_out, zero_out = self.output_grid.regular_coords

                    self.M1 = dft_matrix_regular(
                        zero_out[1], zero_in[1], delta_out[1], delta_in[1],
                        dims_out[1], dims_in[1], np, np.dtype(complex_dtype), conjugate=True)
                    self.M2 = dft_matrix_regular(
                        zero_in[0], zero_out[0], delta_in[0], delta_out[0],
                        dims_in[0], dims_out[0], np, np.dtype(complex_dtype), conjugate=True)
                else:
                    x, y = self.input_grid.coords.separated_coords
                    u, v = self.output_grid.coords.separated_coords

                    self.M1 = dft_matrix_separated(v, y, conjugate=True).astype(complex_dtype, copy=False)
                    self.M2 = dft_matrix_separated(x, u, conjugate=True).astype(complex_dtype, copy=False)

            self.matrices_dtype = complex_dtype

        # Checki if the intermediate array needs to be (re)allocated.
        if self.intermediate_dtype != complex_dtype:
            if self.ndim == 2:
                self.intermediate_array = np.empty((self.input_grid.shape[0], self.M2.shape[1]), dtype=complex_dtype)

                self.intermediate_dtype = complex_dtype

    def _remove_matrices(self):
        '''Remove the matrices after a Fourier transform.

        This is is used to clean up the used matrices after a Fourier transform operation.
        '''
        if not self.precompute_matrices:
            if self.ndim == 1:
                self.M = None
            elif self.ndim == 2:
                self.M1 = None
                self.M2 = None

            self.matrices_dtype = None

        if not self.allocate_intermediate:
            if self.ndim == 2:
                self.intermediate_array = None
                self.intermediate_dtype = None

    def forward(self, field):
        '''Returns the forward Fourier transform of the :class:`Field` field.

        Parameters
        ----------
        field : Field
            The field to Fourier transform.

        Returns
        --------
        Field
            The Fourier transform of the field.
        '''
        self._compute_matrices(field.dtype)
        field = field.astype(self.matrices_dtype, copy=False)

        gemm = get_blas_funcs('gemm', dtype=self.matrices_dtype)

        if self.ndim == 1:
            if np.isscalar(self.weights_input):
                # Weights can be included in the gemm call as that multiplication
                # happens anyway (and it saves an array copy).
                alpha = self.weights_input
                f = field
            else:
                # Fallback in case the weights is not a scalar.
                alpha = 1
                f = field * self.weights_input

            # The leading tensor dimensions act as the batch.
            res = np.empty(tuple(field.tensor_shape) + (self.M.shape[0],), dtype=self.matrices_dtype)

            for i in np.ndindex(field.tensor_shape):
                gemm(alpha, f[i][np.newaxis, :], self.M.T, c=res[i][np.newaxis, :], overwrite_c=True)
        elif self.ndim == 2:
            if np.isscalar(self.weights_input):
                # Weights can be included in the gemm call as that multiplication
                # happens anyway (and it saves an array copy).
                alpha = self.weights_input
                f = field
            else:
                # Fallback in case the weights is not a scalar.
                alpha = 1
                f = field * self.weights_input

            # The leading tensor dimensions act as the batch. Reshape as a 2D array.
            f = f.reshape(tuple(field.tensor_shape) + self.shape_input)
            res = np.empty(tuple(field.tensor_shape) + self.shape_output, dtype=self.matrices_dtype)

            for i in np.ndindex(field.tensor_shape):
                gemm(1, self.M2.T, f[i].T, c=self.intermediate_array.T, overwrite_c=True)
                gemm(alpha, self.intermediate_array.T, self.M1.T, c=res[i].T, overwrite_c=True)

        self._remove_matrices()

        return Field(res.reshape(tuple(field.tensor_shape) + (-1,)), self.output_grid)

    def backward(self, field):
        '''Returns the inverse Fourier transform of the :class:`Field` field.

        Parameters
        ----------
        field : Field
            The field to inverse Fourier transform.

        Returns
        --------
        Field
            The inverse Fourier transform of the field.
        '''
        self._compute_matrices(field.dtype)
        field = field.astype(self.matrices_dtype, copy=False)

        gemm = get_blas_funcs('gemm', dtype=self.matrices_dtype)

        if self.ndim == 1:
            if np.isscalar(self.weights_output):
                # Weights can be included in the gemm call as that multiplication
                # happens anyway (and it saves an array copy).
                alpha = self.weights_output
                f = field
            else:
                # Fallback in case the weights is not a scalar.
                alpha = 1
                f = field * self.weights_output

            # The leading tensor dimensions act as the batch.
            res = np.empty(tuple(field.tensor_shape) + (self.M.shape[1],), dtype=self.matrices_dtype)

            for i in np.ndindex(field.tensor_shape):
                gemm(alpha, f[i][np.newaxis, :], self.M.T, trans_b=2, c=res[i][np.newaxis, :], overwrite_c=True)
        elif self.ndim == 2:
            if np.isscalar(self.weights_output):
                # Weights can be included in the gemm call as that multiplication
                # happens anyway (and it saves an array copy).
                alpha = self.weights_output
                f = field
            else:
                # Fallback in case the weights is not a scalar.
                alpha = 1
                f = field * self.weights_output

            # The leading tensor dimensions act as the batch. Reshape as a 2D array.
            f = f.reshape(tuple(field.tensor_shape) + self.shape_output)
            res = np.empty(tuple(field.tensor_shape) + self.shape_input, dtype=self.matrices_dtype)

            # Use trans_a=2 and trans_b=2 to apply the conjugate transpose on the a and b arrays.
            for i in np.ndindex(field.tensor_shape):
                gemm(1, f[i].T, self.M1.T, trans_b=2, c=self.intermediate_array.T, overwrite_c=True)
                gemm(alpha, self.M2.T, self.intermediate_array.T, trans_a=2, c=res[i].T, overwrite_c=True)

        self._remove_matrices()

        return Field(res.reshape(tuple(field.tensor_shape) + (-1,)), self.input_grid)

    @classmethod
    def check_if_supported(cls, input_grid, output_grid):
        '''Check if the specified grids are supported by the Matrix Fourier transform.

        Parameters
        ----------
        input_grid : Grid
            The grid that is expected for the input field.
        output_grid : Grid
            The grid that is produced by the Matrix Fourier transform.

        Raises
        ------
        ValueError
            If the grids are not supported. The message will indicate why
            the grids are not supported.
        '''
        if not input_grid.is_separated or not input_grid.is_('cartesian'):
            raise ValueError('The input_grid must be separable in cartesian coordinates.')

        if not output_grid.is_separated or not output_grid.is_('cartesian'):
            raise ValueError('The output_grid must be separable in cartesian coordinates.')

        if input_grid.ndim not in [1, 2]:
            raise ValueError('The input_grid must be one- or two-dimensional.')

        if input_grid.ndim != output_grid.ndim:
            raise ValueError('The input_grid must have the same dimensions as the output_grid.')

    @classmethod
    def compute_complexity(cls, input_grid, output_grid):
        '''Compute the algorithmic complexity for the Matrix Fourier transform.

        Parameters
        ----------
        input_grid : Grid
            The grid that is expected for the input field.
        output_grid : Grid
            The grid that is produced by the Matrix Fourier transform.

        Returns
        -------
        AlgorithmicComplexity
            The algorithmic complexity for the Fourier transform.

        Raises
        ------
        ValueError
            If the grids are not supported. The message will indicate why
            the grids are not supported.
        '''
        cls.check_if_supported(input_grid, output_grid)

        if input_grid.ndim == 1:
            num_complex_multiplications = input_grid.size * output_grid.size
            num_complex_additions = (input_grid.size - 1) * output_grid.size
        elif input_grid.ndim == 2:
            N_out_x, N_out_y = output_grid.shape
            N_in_x, N_in_y = input_grid.shape

            # Complexity for gemm(1, self.M2.T, f.T)
            num_complex_multiplications = N_in_y * N_in_x * N_out_y
            num_complex_additions = N_out_y * N_in_x * (N_in_y - 1)

            # Complexity for gemm(alpha, self.intermediate_array.T, self.M1.T)
            num_complex_multiplications += N_in_x * N_out_x * N_out_y
            num_complex_additions += N_out_x * N_out_y * (N_in_x - 1)

            # Add complexity for initial multiplication by weights_input if not scalar
            num_complex_multiplications += input_grid.size

        # Convert to real operations.
        num_multiplications = 4 * num_complex_multiplications
        num_additions = 2 * num_complex_multiplications + 2 * num_complex_additions
        num_operations = num_multiplications + num_additions

        # Predict execution time.
        prediction_coefficients = Configuration().mft_runtime_coeffs
        expected_execution_time = FourierTransform._predict_execution_time(num_operations, prediction_coefficients)

        return ComputationalComplexity(
            num_multiplications=num_multiplications,
            num_additions=num_additions,
            expected_execution_time=expected_execution_time
        )
