import subprocess
import sys

import array_api_strict as xp
import asdf
import numpy as np
import pytest
from asdf.schema import check_schema, load_schema

import hcipy
from hcipy_asdf import ensure_registered


@pytest.fixture(autouse=True)
def register_hcipy_asdf_extension():
    ensure_registered()
    yield


def _field_values(field):
    if isinstance(field, hcipy.NewStyleField):
        return field.data

    return np.asarray(field)


def _roundtrip(obj, tmp_path, name='test'):
    filename = tmp_path / f'{name}.asdf'

    with asdf.AsdfFile({'obj': obj}) as af:
        af.write_to(filename, all_array_compression='zlib')

    with asdf.open(filename) as af:
        return af['obj']


def test_extension_resolution_does_not_import_hcipy():
    script = '''
import sys
from asdf.config import config_context
import hcipy_asdf.integration as integration

with config_context() as config:
    integration.register(config)

assert "hcipy" not in sys.modules
'''

    subprocess.run([sys.executable, '-c', script], check=True)


@pytest.mark.parametrize('grid_cls', [hcipy.CartesianGrid, hcipy.PolarGrid])
@pytest.mark.parametrize('coords', [
    hcipy.RegularCoords([0.1, 0.2], (3, 4), [-0.1, -0.2]),
    hcipy.SeparatedCoords([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]),
    hcipy.UnstructuredCoords([[0.0, 1.0], [2.0, 3.0]]),
])
@pytest.mark.parametrize('weights_kind', ['none', 'scalar', 'array'])
def test_grid_roundtrip(grid_cls, coords, weights_kind, tmp_path):
    if weights_kind == 'none':
        weights = None
    elif weights_kind == 'scalar':
        weights = 0.5
    else:
        weights = np.arange(coords.size, dtype=float)

    grid = grid_cls(coords, weights)
    new_grid = _roundtrip(grid, tmp_path, 'grid')

    assert type(new_grid) is grid_cls
    assert hash(grid) == hash(new_grid)

    if weights is None:
        assert new_grid._weights is None
    else:
        np.testing.assert_allclose(new_grid.weights, grid.weights)


def test_grid_write_does_not_force_weights(tmp_path):
    grid = hcipy.CartesianGrid(hcipy.UnstructuredCoords([[0.0, 1.0], [2.0, 3.0]]))
    assert grid._weights is None

    _roundtrip(grid, tmp_path, 'grid')

    assert grid._weights is None


@pytest.mark.parametrize('field_cls', [hcipy.OldStyleField, hcipy.NewStyleField])
@pytest.mark.parametrize('values', [
    np.arange(6.0),
    np.arange(12.0).reshape(2, 6),
    np.arange(36.0).reshape(3, 2, 6) + 1j,
])
def test_field_roundtrip(field_cls, values, tmp_path):
    grid = hcipy.CartesianGrid(hcipy.UnstructuredCoords([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]]))
    field = field_cls(values, grid)
    new_field = _roundtrip(field, tmp_path, 'field')

    assert isinstance(new_field, hcipy.OldStyleField if isinstance(field, hcipy.OldStyleField) else hcipy.Field)
    np.testing.assert_allclose(_field_values(new_field), _field_values(field))
    assert hash(new_field.grid) == hash(field.grid)


def test_field_roundtrip_without_grid(tmp_path):
    field = hcipy.NewStyleField(np.arange(5.0))
    new_field = _roundtrip(field, tmp_path, 'field')

    assert new_field.grid is None
    np.testing.assert_allclose(new_field.data, field.data)


def test_mode_basis_dense_roundtrip(tmp_path):
    grid = hcipy.make_pupil_grid(8)
    mode_basis = hcipy.make_zernike_basis(3, 1, grid, 1)
    new_mode_basis = _roundtrip(mode_basis, tmp_path, 'mode_basis')

    assert not new_mode_basis.is_sparse
    np.testing.assert_allclose(new_mode_basis.transformation_matrix, mode_basis.transformation_matrix)
    assert hash(new_mode_basis.grid) == hash(mode_basis.grid)


def test_mode_basis_sparse_roundtrip(tmp_path):
    grid = hcipy.make_pupil_grid(8)
    mode_basis = hcipy.make_xinetics_influence_functions(grid, 4, 0.25).to_sparse()
    new_mode_basis = _roundtrip(mode_basis, tmp_path, 'mode_basis')

    assert new_mode_basis.is_sparse
    np.testing.assert_allclose(
        new_mode_basis.to_dense().transformation_matrix,
        mode_basis.to_dense().transformation_matrix,
    )
    assert hash(new_mode_basis.grid) == hash(mode_basis.grid)


def test_mode_basis_roundtrip_without_grid(tmp_path):
    mode_basis = hcipy.ModeBasis(np.eye(3))
    new_mode_basis = _roundtrip(mode_basis, tmp_path, 'mode_basis')

    assert new_mode_basis.grid is None
    np.testing.assert_allclose(new_mode_basis.transformation_matrix, mode_basis.transformation_matrix)


def test_mode_basis_tensor_modes_roundtrip(tmp_path):
    mode_basis = hcipy.ModeBasis(np.arange(30.0).reshape(2, 3, 5))
    new_mode_basis = _roundtrip(mode_basis, tmp_path, 'mode_basis')

    np.testing.assert_allclose(new_mode_basis.transformation_matrix, mode_basis.transformation_matrix)


def test_nested_tree_roundtrip(tmp_path):
    grid = hcipy.make_pupil_grid(8)
    field = hcipy.make_circular_aperture(1)(grid)
    mode_basis = hcipy.make_zernike_basis(3, 1, grid, 1)

    obj = {'grid': grid, 'fields': [field], 'mode_basis': mode_basis}
    new_obj = _roundtrip(obj, tmp_path, 'nested')

    assert hash(new_obj['grid']) == hash(grid)
    np.testing.assert_allclose(_field_values(new_obj['fields'][0]), _field_values(field))
    np.testing.assert_allclose(new_obj['mode_basis'].transformation_matrix, mode_basis.transformation_matrix)


def test_legacy_dict_asdf_read(tmp_path):
    grid = hcipy.make_pupil_grid(8)
    field = hcipy.make_circular_aperture(1)(grid)
    mode_basis = hcipy.make_zernike_basis(3, 1, grid, 1)

    grid_file = tmp_path / 'grid.asdf'
    with asdf.AsdfFile({'grid': grid.to_dict()}) as af:
        af.write_to(grid_file)

    field_file = tmp_path / 'field.asdf'
    with asdf.AsdfFile({'field': field.to_dict()}) as af:
        af.write_to(field_file)

    mode_basis_file = tmp_path / 'mode_basis.asdf'
    with asdf.AsdfFile({'mode_basis': mode_basis.to_dict()}) as af:
        af.write_to(mode_basis_file)

    new_grid = hcipy.read_grid(grid_file)
    new_field = hcipy.read_field(field_file)
    new_mode_basis = hcipy.read_mode_basis(mode_basis_file)

    assert hash(new_grid) == hash(grid)
    np.testing.assert_allclose(_field_values(new_field), _field_values(field))
    np.testing.assert_allclose(new_mode_basis.transformation_matrix, mode_basis.transformation_matrix)


def test_reader_backend_selection(tmp_path):
    grid = hcipy.make_uniform_grid(8, [1.0, 1.0], xp=xp)
    field = hcipy.NewStyleField(xp.asarray(np.arange(grid.size, dtype=float)), grid)

    grid_file = tmp_path / 'grid.asdf'
    field_file = tmp_path / 'field.asdf'

    hcipy.write_grid(grid, grid_file)
    hcipy.write_field(field, field_file)

    new_grid = hcipy.read_grid(grid_file, xp=xp)
    new_field = hcipy.read_field(field_file, xp=xp)

    assert new_grid.xp is xp
    assert isinstance(new_field, hcipy.NewStyleField)
    assert new_field.grid.xp is xp
    assert new_field.data.__array_namespace__() is xp


def test_direct_asdf_open_defaults_to_numpy(tmp_path):
    grid = hcipy.make_uniform_grid(8, [1.0, 1.0], xp=xp)
    filename = tmp_path / 'grid.asdf'
    hcipy.write_grid(grid, filename)

    with asdf.open(filename) as af:
        new_grid = af['grid']

    assert new_grid.xp is np


def test_schemas_load():
    schema_uris = [
        'asdf://hcipy.org/schemas/grid-1.0.0',
        'asdf://hcipy.org/schemas/field-1.0.0',
        'asdf://hcipy.org/schemas/mode-basis-1.0.0',
        'asdf://hcipy.org/schemas/unstructured-coords-1.0.0',
        'asdf://hcipy.org/schemas/separated-coords-1.0.0',
        'asdf://hcipy.org/schemas/regular-coords-1.0.0',
    ]

    for schema_uri in schema_uris:
        check_schema(load_schema(schema_uri))


def test_legacy_dict_asdf_xp_conversion(tmp_path):
    grid = hcipy.make_pupil_grid(8)
    field = hcipy.make_circular_aperture(1)(grid)
    mode_basis = hcipy.make_zernike_basis(3, 1, grid, 1)

    grid_file = tmp_path / 'grid.asdf'
    with asdf.AsdfFile({'grid': grid.to_dict()}) as af:
        af.write_to(grid_file)

    field_file = tmp_path / 'field.asdf'
    with asdf.AsdfFile({'field': field.to_dict()}) as af:
        af.write_to(field_file)

    mode_basis_file = tmp_path / 'mode_basis.asdf'
    with asdf.AsdfFile({'mode_basis': mode_basis.to_dict()}) as af:
        af.write_to(mode_basis_file)

    new_grid = hcipy.read_grid(grid_file, xp=xp)
    new_field = hcipy.read_field(field_file, xp=xp)
    new_mode_basis = hcipy.read_mode_basis(mode_basis_file, xp=xp)

    assert new_grid.xp is xp
    assert isinstance(new_field, hcipy.NewStyleField)
    assert new_field.grid.xp is xp
    assert new_field.data.__array_namespace__() is xp
    assert new_mode_basis.grid.xp is xp
    assert isinstance(new_mode_basis.transformation_matrix, np.ndarray)


def test_from_dict_backend_behavior():
    grid = hcipy.make_uniform_grid(8, [1.0, 1.0], xp=xp)
    new_grid = hcipy.Grid.from_dict(grid.to_dict())

    assert new_grid.xp is xp

    field_tree = {
        'values': xp.asarray(np.arange(grid.size, dtype=float)),
        'grid': grid.to_dict(),
    }
    new_field = hcipy.NewStyleField.from_dict(field_tree)

    assert isinstance(new_field.data, np.ndarray)
    assert new_field.data.__array_namespace__() is np
    assert new_field.grid.xp is xp


def test_read_requires_xp_when_use_array_api(tmp_path):
    grid = hcipy.make_pupil_grid(8)
    grid_file = tmp_path / 'grid.asdf'
    hcipy.write_grid(grid, grid_file)

    old_value = hcipy.Configuration().use_array_api
    hcipy.Configuration().use_array_api = True

    try:
        with pytest.raises(ValueError, match='must be specified'):
            hcipy.read_grid(grid_file)
    finally:
        hcipy.Configuration().use_array_api = old_value


def test_fits_xp_conversion(tmp_path):
    grid = hcipy.make_pupil_grid(8)
    field = hcipy.make_circular_aperture(1)(grid)
    mode_basis = hcipy.make_zernike_basis(3, 1, grid, 1)

    grid_file = tmp_path / 'grid.fits'
    field_file = tmp_path / 'field.fits'
    mode_basis_file = tmp_path / 'mode_basis.fits'

    hcipy.write_grid(grid, grid_file)
    hcipy.write_field(field, field_file)
    hcipy.write_mode_basis(mode_basis, mode_basis_file)

    new_grid = hcipy.read_grid(grid_file, xp=xp)
    new_field = hcipy.read_field(field_file, xp=xp)
    new_mode_basis = hcipy.read_mode_basis(mode_basis_file, xp=xp)

    assert new_grid.xp is xp
    assert isinstance(new_field, hcipy.NewStyleField)
    assert new_field.grid.xp is xp
    assert new_mode_basis.grid.xp is xp
