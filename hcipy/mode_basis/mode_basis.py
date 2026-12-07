import numpy as np
import scipy.linalg
import scipy.sparse

from ..field import Field, Grid

class ModeBasis(object):
    '''A linear basis of modes.

    Modes can be stored both in a dense or sparse format. A sparse mode basis reduces memory usage when modes
    are localized and contain a lot of zeros. Projection onto and linear combinations of modes are done seamlessly,
    regardless of the sparsity of the mode basis. If a grid is available, linear combinations automatically become
    Fields.

    You can create your own mode bases by supplying a list of modes, or a transformation matrix that transforms from
    mode coefficients to the mode. You can also use a number of built-in mode bases in HCIPy.

    Parameters
    ----------
    transformation_matrix : array_like or list of array_like
        The transformation matrix of the mode basis or a list of modes.
    grid : Grid or None
        The grid on which the modes are defined.
    '''
    def __init__(self, transformation_matrix, grid=None):
        if scipy.sparse.issparse(transformation_matrix):
            sparse = True
            is_list = False
        elif scipy.sparse.issparse(transformation_matrix[0]):
            sparse = np.all([transformation_matrix[i].shape[0] == 1 for i in range(len(transformation_matrix))])
            is_list = True
        else:
            sparse = False
            is_list = isinstance(transformation_matrix, (list, tuple))

        if sparse:
            if is_list:
                self._modes = scipy.sparse.vstack(transformation_matrix, format='csr')
                self._transformation_matrix = self._modes.T.tocsc()
            else:
                self._modes = transformation_matrix.T.tocsr()
                self._transformation_matrix = transformation_matrix.tocsc()
        else:
            if is_list:
                self._transformation_matrix = np.asarray(np.stack(transformation_matrix, axis=-1))
            else:
                self._transformation_matrix = np.asarray(transformation_matrix)

        if grid is not None:
            self.grid = grid
        elif hasattr(transformation_matrix[0], 'grid'):
            self.grid = transformation_matrix[0].grid
        else:
            self.grid = None

        self._gram_matrix = None
        self._cholesky_factor = None
        self._factor_damping_squared = None

    @classmethod
    def from_dict(cls, tree):
        '''Make a ModeBasis from a dictionary, previously created by `to_dict()`.

        Parameters
        ----------
        tree : dictionary
            The dictionary from which to make a new ModeBasis object.

        Returns
        -------
        ModeBasis
            The created object.

        Raises
        ------
        ValueError
            If the dictionary is not formatted correctly.
        '''
        if isinstance(tree['transformation_matrix'], dict):
            data = np.array(tree['transformation_matrix']['data'])
            indices = np.array(tree['transformation_matrix']['indices'])
            indptr = np.array(tree['transformation_matrix']['indptr'])
            shape = tree['transformation_matrix']['shape']

            transformation_matrix = scipy.sparse.csc_matrix((data, indices, indptr), shape=shape)
        else:
            transformation_matrix = np.array(tree['transformation_matrix'])

        if 'grid' in tree:
            mode_basis = cls(transformation_matrix, Grid.from_dict(tree['grid']))
        else:
            mode_basis = cls(transformation_matrix)

        if tree['is_sparse']:
            return mode_basis.to_sparse()
        else:
            return mode_basis.to_dense()

    def to_dict(self):
        '''Convert the object to a dictionary for serialization.

        Returns
        -------
        dictionary
            The created dictionary.
        '''
        if self.is_sparse:
            transformation_matrix = {
                'data': self._transformation_matrix.data,
                'indices': self._transformation_matrix.indices,
                'indptr': self._transformation_matrix.indptr,
                'shape': list(self._transformation_matrix.shape)
            }
        else:
            transformation_matrix = self.transformation_matrix

        tree = {
            'grid': self.grid.to_dict(),
            'transformation_matrix': transformation_matrix,
            'is_sparse': self.is_sparse
        }

        return tree

    @property
    def is_sparse(self):
        '''If the mode basis is sparse.
        '''
        return scipy.sparse.issparse(self._transformation_matrix)

    @property
    def is_dense(self):
        '''If the mode basis is dense.
        '''
        return not self.is_sparse

    def to_sparse(self, copy=False):
        '''Convert the mode basis to a sparse mode basis.

        Parameters
        ----------
        copy : boolean
            Whether to force a copy or not. A copy is always made if
            the current ModeBasis is not sparse.

        Returns
        -------
        ModeBasis
            The sparsified ModeBasis.

        Raises
        ------
            TypeError
                If this ModeBasis cannot be sparsified.
        '''
        if self.is_sparse:
            if copy:
                return ModeBasis(self._transformation_matrix.copy(), self.grid)
            else:
                return self
        else:
            if self._transformation_matrix.ndim != 2:
                raise TypeError('Cannot sparsify a mode basis of tensor fields')

            # Ensure the transformation matrix is little endian.
            # Scipy.sparse cannot deal with big endian sparse matrices.
            if self._transformation_matrix.dtype.byteorder == '>':
                T = self._transformation_matrix.byteswap()
                T = T.view(T.dtype.newbyteorder('<'))
            else:
                T = self._transformation_matrix

            T = scipy.sparse.csc_matrix(T)
            T.eliminate_zeros()
            return ModeBasis(T, self.grid)

    def to_dense(self, copy=False):
        '''Convert the mode basis to a dense mode basis.

        Parameters
        ----------
        copy : boolean
            Whether to force a copy or not. A copy is always made if
            the current ModeBasis is not dense.

        Returns
        -------
        ModeBasis
            The densified ModeBasis.
        '''
        if self.is_dense:
            if copy:
                return ModeBasis(self._transformation_matrix.copy(), self.grid)
            else:
                return self
        else:
            T = np.asarray(self._transformation_matrix.todense())
            return ModeBasis(T, self.grid)

    @property
    def transformation_matrix(self):
        '''The transformation matrix of this mode basis.
        '''
        return self._transformation_matrix

    @transformation_matrix.setter
    def transformation_matrix(self, transformation_matrix):
        self._transformation_matrix = transformation_matrix
        self._invalidate_coefficient_cache()

    def coefficients_for(self, b, dampening_factor=0, method='cholesky'):
        r'''Calculate the coefficients on this mode basis in a least squares fashion.

        The vector `b` is projected onto the mode basis in a least squares fashion. This
        means that the cost function

        .. math:: J(c) = |b - A x|^2_2 + |\lambda x|^2_2

        is minimized, where :math:`x` are the coefficients, and :math:`\lambda` is the
        dampening factor.

        Two methods are available. The default `'cholesky'` method solves the normal
        equations :math:`(A^H A + \lambda^2 I)x = A^H b` directly using a Cholesky
        decomposition. The Gram matrix :math:`A^H A` and the Cholesky factor for the
        current damping factor are cached after the first use and reused for subsequent
        calls. This method is fast for well-conditioned mode bases, but can be less
        accurate for ill-conditioned bases.

        The `'least_squares'` method uses `numpy.linalg.lstsq` for dense mode bases and
        `scipy.sparse.linalg.lsmr` for sparse mode bases.

        Parameters
        ----------
        b : array_like or Field
            The vector for which to calculate the coefficients.
        dampening_factor : scalar
            The Tikhonov dampening factor used for the least squares procedure.
        method : {'cholesky', 'least_squares'}
            The method used to calculate the coefficients.

        Returns
        -------
        array_like
            The coefficients that correspond to the vector `b`.

        Raises
        ------
        ValueError
            If `method` is not one of the supported methods.
        '''
        if method not in ('cholesky', 'least_squares'):
            raise ValueError(f"Unknown method '{method}'. Supported methods are 'cholesky' and 'least_squares'.")

        b = np.asarray(b)

        if self.num_modes == 0:
            return np.zeros((0,) + b.shape[1:], dtype=np.result_type(self._transformation_matrix.dtype, b.dtype))

        if dampening_factor is None:
            dampening_factor = 0

        if method == 'cholesky':
            return self._coefficients_for_cholesky(b, dampening_factor)
        else:
            return self._coefficients_for_least_squares(b, dampening_factor)

    def _coefficients_for_cholesky(self, b, dampening_factor):
        damping_squared = float(dampening_factor)**2

        if self._cholesky_factor is None or self._factor_damping_squared != damping_squared:
            if self._gram_matrix is None:
                gram_matrix = self._transformation_matrix.conj().T @ self._transformation_matrix

                if scipy.sparse.issparse(gram_matrix):
                    gram_matrix = gram_matrix.toarray()

                self._gram_matrix = np.asarray(gram_matrix)

            gram_matrix = self._gram_matrix

            if damping_squared != 0:
                gram_matrix = gram_matrix + damping_squared * np.eye(gram_matrix.shape[0], dtype=gram_matrix.dtype)

            self._cholesky_factor = scipy.linalg.cho_factor(gram_matrix, overwrite_a=False)
            self._factor_damping_squared = damping_squared

        return scipy.linalg.cho_solve(self._cholesky_factor, self._transformation_matrix.conj().T @ b)

    def _coefficients_for_least_squares(self, b, dampening_factor):
        if self.is_sparse:
            x, istop, itn, normr, normar, norma, conda, normx = scipy.sparse.linalg.lsmr(self._transformation_matrix, b, damp=dampening_factor)
            return x

        if dampening_factor == 0:
            x, residuals, rank, s = np.linalg.lstsq(self._transformation_matrix, b, rcond=None)
            return x

        num_modes = self.num_modes
        augmented_matrix = np.vstack((
            self._transformation_matrix,
            dampening_factor * np.eye(num_modes, dtype=self._transformation_matrix.dtype)
        ))
        augmented_b = np.concatenate((
            b,
            np.zeros((num_modes,) + b.shape[1:], dtype=self._transformation_matrix.dtype)
        ), axis=0)
        x, residuals, rank, s = np.linalg.lstsq(augmented_matrix, augmented_b, rcond=None)
        return x

    def _invalidate_coefficient_cache(self):
        self._gram_matrix = None
        self._cholesky_factor = None
        self._factor_damping_squared = None

    def linear_combination(self, coefficients):
        '''Calculate a linear combination using this mode basis.

        Parameters
        ----------
        coefficients : array_like or list
            The coefficients of the linear combinations.

        Returns
        -------
        array_like or Field
            The calculated linear combination.
        '''
        y = self._transformation_matrix.dot(coefficients)

        if self.grid is None:
            return y
        else:
            return Field(y, self.grid)

    @property
    def orthogonalized(self):
        '''Get an orthogonalized version of this ModeBasis.

        The resulting ModeBasis spans the same vector space, but each mode is orthogonal to
        all others. In general the resulting `ModeBasis` is dense, so no distinction is made
        between sparse and dense mode bases in this function. This function will always return
        a dense mode basis.

        Returns
        -------
        ModeBasis
            A mode basis with orthogonalized modes.

        Raises
        ------
        NotImplementedError
            If the mode basis is a mode basis containing non-scalar fields.
        '''
        if self._transformation_matrix.ndim != 2:
            raise NotImplementedError('The mode basis contains non-scalar fields; orthogonalization is not implemented for these.')

        q, r = np.linalg.qr(self._transformation_matrix)
        return ModeBasis(q / np.sign(np.diag(r)), self.grid)

    def __getitem__(self, item):
        '''Get the `item`-th mode in the `ModeBasis`.

        Parameters
        ----------
        item : int or slice or array_like
            The index/indices of the mode(s).

        Returns
        -------
        Field or array_like or ModeBasis
            The `item`-th mode in the `ModeBasis`.
        '''
        T = self._transformation_matrix[..., item]

        return_mode_basis = False
        if self.is_sparse:
            if T.shape[-1] != 1:
                return_mode_basis = True
        if self.is_dense:
            if T.ndim == self._transformation_matrix.ndim:
                return_mode_basis = True

        if return_mode_basis:
            # We are returning multiple modes; put these in a ModeBasis.
            return ModeBasis(T, self.grid)
        else:
            # We are returning a single mode; return just this.
            if self.is_sparse:
                T = T.toarray()[..., 0]

            if self.grid is None:
                return T
            else:
                return Field(T, self.grid)

    def __len__(self):
        '''The number of modes in the `ModeBasis`.

        Returns
        -------
        int
            The number of modes in the `ModeBasis`.
        '''
        return self.transformation_matrix.shape[-1]

    @property
    def num_modes(self):
        '''The number of modes in the `ModeBasis`.
        '''
        return len(self)

    def append(self, mode):
        '''Append `mode` to this mode basis.

        Parameters
        ----------
        mode : array_like or Field
            The mode to add to the ModeBasis
        '''
        if self.is_sparse:
            self._transformation_matrix = scipy.sparse.hstack((self._transformation_matrix, mode), 'csc')
        else:
            self._transformation_matrix = np.concatenate((self._transformation_matrix, [mode]), axis=-1)

        self._invalidate_coefficient_cache()

    def extend(self, modes):
        '''Extend the mode basis with `modes`.

        Parameters
        ----------
        modes : list or array_like or ModeBasis
            The modes to add to the ModeBasis.
        '''
        if isinstance(modes, ModeBasis):
            modes = modes.transformation_matrix

        if self.is_sparse:
            self._transformation_matrix = scipy.sparse.hstack((self._transformation_matrix, modes), 'csc')
        else:
            # TODO: worry about modes being in a list instead of transformation matrix or mode basis
            self._transformation_matrix = np.concatenate((self._transformation_matrix, modes), axis=-1)

        self._invalidate_coefficient_cache()

    def __add__(self, mode_basis):
        '''Merge two mode bases into one.

        Parameters
        ----------
        mode_basis : ModeBasis
            The ModeBasis to add.

        Returns
        -------
        ModeBasis
            The newly created `ModeBasis`.
        '''
        if self.is_sparse or mode_basis.is_sparse:
            transformation_matrix = scipy.sparse.hstack((self._transformation_matrix, mode_basis.transformation_matrix), 'csc')
        else:
            transformation_matrix = np.concatenate((self._transformation_matrix, mode_basis.transformation_matrix), axis=-1)
        return ModeBasis(transformation_matrix, self.grid)
