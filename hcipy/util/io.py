import datetime
import io
import os
import pickle
import warnings
import packaging

import numpy as np
import asdf
from array_api_compat import is_numpy_namespace
from astropy import wcs
from astropy.io import fits

from .._math.backends import infer_xp
from ..field import Grid, Field, NewStyleField, is_field
from ..mode_basis import ModeBasis
from hcipy_asdf import ensure_registered, read_context

try:
    from .._version import version as _version
except ImportError:
    _version = ''


use_asdf_memmap = packaging.version.parse(asdf.__version__) >= packaging.version.parse('3.1.0')


def _warn_pickle_read():
    warnings.warn(
        'Reading pickle files is deprecated and unsafe: pickle can execute arbitrary code. '
        'Use the asdf or fits format instead.',
        DeprecationWarning,
        stacklevel=3,
    )


def _warn_pickle_write():
    warnings.warn(
        'Writing pickle files is deprecated and unsafe: reading the resulting file can execute arbitrary code. '
        'Use the asdf or fits format instead.',
        DeprecationWarning,
        stacklevel=3,
    )


def _convert_tree_to_xp(tree, xp):
    if isinstance(tree, dict):
        converted = {key: _convert_tree_to_xp(value, xp) for key, value in tree.items()}

        if 'xp_name' in converted:
            converted['xp_name'] = xp.__name__

        return converted

    if isinstance(tree, list):
        return [_convert_tree_to_xp(value, xp) for value in tree]

    if isinstance(tree, tuple):
        return tuple(_convert_tree_to_xp(value, xp) for value in tree)

    if isinstance(tree, np.ndarray):
        array = tree

        if array.dtype.byteorder not in ('=', '|'):
            array = array.astype(array.dtype.newbyteorder('='))

        return xp.asarray(array)

    if hasattr(tree, '__array_namespace__'):
        return xp.asarray(tree)

    if hasattr(tree, '__array__'):
        array = np.asarray(tree)

        if array.dtype.byteorder not in ('=', '|'):
            array = array.astype(array.dtype.newbyteorder('='))

        return xp.asarray(array)

    return tree


def _grid_from_tree(tree, xp):
    # Tagged ASDF objects are already converted; only legacy trees are dicts.
    if isinstance(tree, Grid):
        return tree

    return Grid.from_dict(_convert_tree_to_xp(tree, xp))


def _field_from_tree(tree, xp):
    # Tagged ASDF objects are already converted; only legacy trees are dicts.
    if is_field(tree):
        if is_numpy_namespace(xp) and type(tree) is not Field:
            values = tree.data if isinstance(tree, NewStyleField) else np.asarray(tree)
            return Field(np.asarray(values), tree.grid)

        return tree

    tree = _convert_tree_to_xp(tree, xp)

    if is_numpy_namespace(xp):
        return Field.from_dict(tree)

    grid = Grid.from_dict(tree['grid']) if tree.get('grid') is not None else None

    return NewStyleField(tree['values'], grid)


def _mode_basis_from_tree(tree, xp):
    # Tagged ASDF objects are already converted; only legacy trees are dicts.
    if isinstance(tree, ModeBasis):
        return tree

    return ModeBasis.from_dict(_convert_tree_to_xp(tree, xp))


def _asdf_to_bintable(af, *args, **kwargs):
    buffer = io.BytesIO()
    af.write_to(buffer, *args, **kwargs)
    buffer.seek(0)

    data = np.array(buffer.getbuffer(), dtype=np.uint8)[None, :]
    fmt = f"{len(data[0])}B"
    column = fits.Column(array=data, format=fmt, name="ASDF_METADATA")
    return fits.BinTableHDU.from_columns([column], name="ASDF")


def _bintable_to_asdf(bintable, *args, **kwargs):
    return asdf.open(io.BytesIO(bintable.data), *args, **kwargs)


def read_fits(filename, extension=0):
    '''Read an array from a fits file.

    Parameters
    ----------
    filename : string
        The filename of the file to read. This can include a path.
    extension : integer
        The extension of the fits file that is being read.

    Returns
    -------
    ndarray
        The ndarray read from the fits file.
    '''
    return fits.getdata(filename, extension).copy()

def write_fits(data, filename, shape=None, overwrite=True):
    '''Write the data to a fits-file.

    If the data is a Field with SeparatedCoords, the shaped field will be written to the
    fits-file, to allow for easier viewing with external tools.

    Parameters
    ----------
    data : ndarray or Field
        The ndarray or Field to write to the fits file.
    filename : string
        The filename of the newly created file. This can include a path.
    shape : ndarray or None
        The shape to which to reshape the data. If this is given, it will override a potential
        shape from the grid accompaning the field.
    overwrite : boolean
        Whether to overwrite the fits-file if it already exists.
    '''
    hdu = None

    if shape is not None:
        hdu = fits.PrimaryHDU(data.reshape(shape))
    elif hasattr(data, 'grid'):
        if data.grid.is_separated:
            hdu = fits.PrimaryHDU(data.shaped)

    if hdu is None:
        hdu = fits.PrimaryHDU(data)

    hdu.writeto(filename, overwrite=overwrite)

def _guess_file_format(filename):
    '''Guess the file format from the filename.

    Parameters
    ----------
    filename : string
        The filename of the file.

    Returns
    -------
    string
        The file type. This is one of ["asdf", "fits"].

    Raises
    ------
    ValueError
        If the filename has a pickle extension. Pickle is not auto-detected for
        security reasons; the format has to be given explicitly instead.
    '''
    filename = os.fspath(filename)

    if filename.endswith('asdf'):
        return 'asdf'
    elif filename.endswith('fits') or filename.endswith('fits.gz'):
        return 'fits'
    elif filename.endswith('pkl') or filename.endswith('pickle'):
        raise ValueError(
            'The pickle file format is not auto-detected for security reasons. '
            'Pass fmt="pickle" explicitly to read or write pickle files. '
            'Note that reading pickle files can execute arbitrary code.'
        )
    else:
        return None

def _make_metadata(file_type):
    '''Make a metadata section for file output.

    This contains the version of HCIPy used to write the file, the current time and
    date and the file type.

    Parameters
    ----------
    file_type : string
        The identifier string for what is going to be stored in the file.

    Returns
    -------
    dictionary
        The metadata.
    '''
    tree = {
        'meta': {
            'author': 'HCIPy %s' % _version,
            'date_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'file_type': file_type
        }
    }

    return tree

def read_grid(filename, fmt=None, xp=None):
    '''Read a grid from a file.

    Parameters
    ----------
    filename : string
        The path of the file you want to read the grid from.
    fmt : string
        The file format. If it is not given, the file format will be guessed from the file extension.
    xp : module or None
        The array namespace to use for the returned grid. If None, NumPy is
        used, unless ``use_array_api`` is enabled; in that case an array
        namespace must be specified.

    Returns
    -------
    Grid
        The read grid.

    Raises
    ------
    ValueError
        If the file format could not be guessed from the file extension.
    NotImplementedError
        If the file format was not yet implemented.
    '''
    if fmt is None:
        fmt = _guess_file_format(filename)

        if fmt is None:
            raise ValueError('Format not given and could not be guessed based on the file extension.')

    if fmt == 'pickle':
        _warn_pickle_read()
        with open(filename, 'rb') as f:
            return pickle.load(f)

    if fmt not in ('asdf', 'fits'):
        raise NotImplementedError('The "%s" file format has not been implemented.' % fmt)

    if xp is None:
        xp = infer_xp()

    if fmt == 'fits':
        with fits.open(filename, memmap=False) as f:
            af = _bintable_to_asdf(f['ASDF'])
            return _grid_from_tree(af.tree['grid'], xp)
    else:
        ensure_registered()

        params = {'memmap': False} if use_asdf_memmap else {'copy_arrays': True}
        with read_context(xp):
            with asdf.open(filename, **params) as f:
                return _grid_from_tree(f.tree['grid'], xp)

def write_grid(grid, filename, fmt=None, overwrite=True):
    '''Write a grid to a file.

    Parameters
    ----------
    grid : Grid
        The grid to write to the file.
    filename : string
        The path of the file you want to write to.
    fmt : string
        The file format. If it is not given, the file format will be guessed based on the file extension.
    overwrite : boolean
        Whether to overwrite the file, if it already exists.

    Raises
    ------
    NotImplementedError
        If the file format was not yet implemented.
    '''
    if fmt is None:
        fmt = _guess_file_format(filename)

        if fmt is None:
            raise ValueError('Format not given and could not be guessed based on the file extension.')

    tree = _make_metadata('grid')
    tree['grid'] = grid if fmt == 'asdf' else grid.to_dict()

    if fmt == 'asdf':
        ensure_registered()

        target = asdf.AsdfFile(tree)
        target.write_to(filename, all_array_compression='zlib')
    elif fmt == 'fits':
        hdulist = fits.HDUList()
        hdulist.append(_asdf_to_bintable(asdf.AsdfFile(tree), all_array_compression='zlib'))
        hdulist.writeto(filename, overwrite=overwrite)
    elif fmt == 'pickle':
        _warn_pickle_write()
        with open(filename, 'wb') as f:
            pickle.dump(grid, f)
    else:
        raise NotImplementedError('The "%s" file format has not been implemented.' % fmt)

def read_field(filename, fmt=None, xp=None):
    '''Read a field from a file.

    Parameters
    ----------
    filename : string
        The path of the file you want to read the field from.
    fmt : string
        The file format. If it is not given, the file format will be guessed from the file extension.
    xp : module or None
        The array namespace to use for the returned field. If None, NumPy is
        used, unless ``use_array_api`` is enabled; in that case an array
        namespace must be specified. Reading legacy dict-based files with a
        non-NumPy backend requires new-style fields to be enabled.

    Returns
    -------
    Field
        The read field.

    Raises
    ------
    ValueError
        If the file format could not be guessed from the file extension.
    NotImplementedError
        If the file format was not yet implemented.
    '''
    if fmt is None:
        fmt = _guess_file_format(filename)

        if fmt is None:
            raise ValueError('Format not given and could not be guessed based on the file extension.')

    if fmt == 'pickle':
        _warn_pickle_read()
        with open(filename, 'rb') as f:
            return pickle.load(f)

    if fmt not in ('asdf', 'fits'):
        raise NotImplementedError('The "%s" file format has not been implemented.' % fmt)

    if xp is None:
        xp = infer_xp()

    if fmt == 'asdf':
        ensure_registered()

        params = {'memmap': False} if use_asdf_memmap else {'copy_arrays': True}
        with read_context(xp):
            with asdf.open(filename, **params) as f:
                return _field_from_tree(f.tree['field'], xp)
    else:
        with fits.open(filename, memmap=False) as f:
            af = _bintable_to_asdf(f['ASDF'])
            tree = af.tree['field']
            values = f[0].data
            if values is not None:
                grid = Grid.from_dict(tree['grid'])
                tree['values'] = values.reshape(values.shape[:-grid.ndim] + (grid.size,))

            return _field_from_tree(tree, xp)

def write_field(field, filename, fmt=None, overwrite=True):
    '''Write a field to a file.

    Parameters
    ----------
    field : Field
        The field to write to the file.
    filename : string
        The path of the file you want to write to.
    fmt : string
        The file format. If it is not given, the file format will be guessed based on the file extension.
    overwrite : boolean
        Whether to overwrite the file, if it already exists.

    Raises
    ------
    NotImplementedError
        If the file format was not yet implemented.
    '''
    if fmt is None:
        fmt = _guess_file_format(filename)

        if fmt is None:
            raise ValueError('Format not given and could not be guessed based on the file extension.')

    tree = _make_metadata('field')
    tree['field'] = field if fmt == 'asdf' else field.to_dict()

    if fmt == 'asdf':
        ensure_registered()

        target = asdf.AsdfFile(tree)
        target.write_to(filename, all_array_compression='zlib')
    elif fmt == 'fits':
        hdulist = fits.HDUList()

        if field.grid.is_separated:
            values = tree['field'].pop('values')
            shaped = values.reshape(values.shape[:-1] + field.grid.shape)
            hdulist.append(fits.ImageHDU(np.ascontiguousarray(shaped)))

        if field.grid.is_regular:
            w = wcs.WCS(naxis=field.grid.ndim)
            w.wcs.crpix = (1,) * field.grid.ndim
            w.wcs.cdelt = field.grid.delta
            w.wcs.crval = field.grid.zero
            w.wcs.ctype = ['X', 'Y', 'Z', 'W'][:field.grid.ndim]

            hdulist[0].header.update(w.to_header())

        hdulist.append(_asdf_to_bintable(asdf.AsdfFile(tree), all_array_compression='zlib'))
        hdulist.writeto(filename, overwrite=overwrite)
    elif fmt == 'pickle':
        _warn_pickle_write()
        with open(filename, 'wb') as f:
            pickle.dump(field, f)
    else:
        raise NotImplementedError('The "%s" file format has not been implemented.' % fmt)

def read_mode_basis(filename, fmt=None, xp=None):
    '''Read a mode basis from a file.

    Parameters
    ----------
    filename : string
        The path of the file you want to read the mode basis from.
    fmt : string
        The file format. If it is not given, the file format will be guessed from the file extension.
    xp : module or None
        The array namespace to use for the grid of the mode basis. If None,
        NumPy is used, unless ``use_array_api`` is enabled; in that case an
        array namespace must be specified. The transformation matrix itself
        remains NumPy/SciPy-based.

    Returns
    -------
    ModeBasis
        The read mode basis.

    Raises
    ------
    ValueError
        If the file format could not be guessed from the file extension.
    NotImplementedError
        If the file format was not yet implemented.
    '''
    if fmt is None:
        fmt = _guess_file_format(filename)

        if fmt is None:
            raise ValueError('Format not given and could not be guessed based on the file extension.')

    if fmt == 'pickle':
        _warn_pickle_read()
        with open(filename, 'rb') as f:
            return pickle.load(f)

    if fmt not in ('asdf', 'fits'):
        raise NotImplementedError('The "%s" file format has not been implemented.' % fmt)

    if xp is None:
        xp = infer_xp()

    if fmt == 'asdf':
        ensure_registered()

        params = {'memmap': False} if use_asdf_memmap else {'copy_arrays': True}
        with read_context(xp):
            with asdf.open(filename, **params) as f:
                return _mode_basis_from_tree(f.tree['mode_basis'], xp)
    else:
        with fits.open(filename, memmap=False) as f:
            af = _bintable_to_asdf(f['ASDF'])
            tree = af.tree['mode_basis']

            if f[0].data is not None:
                grid = Grid.from_dict(tree['grid'])
                modes = f[0].data

                old_shape = np.concatenate((modes.shape[:-grid.ndim], [grid.size]))
                tree['transformation_matrix'] = modes.reshape(old_shape).T

            return _mode_basis_from_tree(tree, xp)

def write_mode_basis(mode_basis, filename, fmt=None, overwrite=True):
    '''Write a mode basis to a file.

    Parameters
    ----------
    mode_basis : ModeBasis
        The mode basis to write to the file.
    filename : string
        The path of the file you want to write to.
    fmt : string
        The file format. If it is not given, the file format will be guessed based on the file extension.
    overwrite : boolean
        Whether to overwrite the file, if it already exists.

    Raises
    ------
    NotImplementedError
        If the file format was not yet implemented.
    '''
    if fmt is None:
        fmt = _guess_file_format(filename)

        if fmt is None:
            raise ValueError('Format not given and could not be guessed based on the file extension.')

    tree = _make_metadata('mode_basis')
    tree['mode_basis'] = mode_basis if fmt == 'asdf' else mode_basis.to_dict()

    if fmt == 'asdf':
        ensure_registered()

        target = asdf.AsdfFile(tree)
        target.write_to(filename, all_array_compression='zlib')
    elif fmt == 'fits':
        hdulist = fits.HDUList()

        if mode_basis.grid and mode_basis.grid.is_separated:
            new_shape = np.concatenate(([-1], mode_basis.grid.shape))
            modes = np.ascontiguousarray(mode_basis.to_dense().transformation_matrix.T.reshape(new_shape))

            hdulist.append(fits.ImageHDU(np.asarray(modes)))

            w = wcs.WCS(naxis=mode_basis.grid.ndim)
            w.wcs.crpix = (1,) * mode_basis.grid.ndim
            w.wcs.cdelt = mode_basis.grid.delta
            w.wcs.crval = mode_basis.grid.zero
            w.wcs.ctype = ['X', 'Y', 'Z', 'W'][:mode_basis.grid.ndim]

            hdulist[0].header.update(w.to_header())

            del tree['mode_basis']['transformation_matrix']

        hdulist.append(_asdf_to_bintable(asdf.AsdfFile(tree), all_array_compression='zlib'))
        hdulist.writeto(filename, overwrite=overwrite)
    elif fmt == 'pickle':
        _warn_pickle_write()
        with open(filename, 'wb') as f:
            pickle.dump(mode_basis, f)
    else:
        raise NotImplementedError('The "%s" file format has not been implemented.' % fmt)
