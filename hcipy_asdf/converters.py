import numpy as np
from array_api_compat import is_numpy_namespace
from asdf.extension import Converter

from .context import get_read_xp
from .integration import (
    TAG_FIELD,
    TAG_GRID,
    TAG_MODE_BASIS,
    TAG_REGULAR_COORDS,
    TAG_SEPARATED_COORDS,
    TAG_UNSTRUCTURED_COORDS,
)

__all__ = [
    'GridConverter',
    'UnstructuredCoordsConverter',
    'SeparatedCoordsConverter',
    'RegularCoordsConverter',
    'FieldConverter',
    'ModeBasisConverter',
]


def _to_numpy(value):
    from hcipy._math.backends import to_numpy
    return to_numpy(value)


def _to_numpy_or_scalar(value):
    if value is None:
        return None
    if isinstance(value, (bool, int, float, complex)):
        return value
    return _to_numpy(value)


class GridConverter(Converter):
    tags = [TAG_GRID]
    types = ['hcipy.Grid', 'hcipy.CartesianGrid', 'hcipy.PolarGrid']

    def to_yaml_tree(self, obj, tag, ctx):
        return {
            'coordinate_system': obj._coordinate_system,
            'coords': obj.coords,
            'weights': _to_numpy_or_scalar(obj._weights),
        }

    def from_yaml_tree(self, node, tag, ctx):
        from hcipy.field import Grid

        xp = get_read_xp()
        weights = node.get('weights')

        if weights is not None and not np.isscalar(weights):
            weights = xp.asarray(weights)

        coordinate_system = node['coordinate_system']
        grid_class = Grid if coordinate_system == 'none' else Grid._coordinate_systems[coordinate_system]

        return grid_class(node['coords'], weights)

    def to_info(self, obj):
        return {
            'coordinate_system': obj._coordinate_system,
            'size': obj.size,
            'ndim': obj.ndim,
        }


class UnstructuredCoordsConverter(Converter):
    tags = [TAG_UNSTRUCTURED_COORDS]
    types = ['hcipy.UnstructuredCoords']

    def to_yaml_tree(self, obj, tag, ctx):
        return {'coords': [_to_numpy(c) for c in obj.coords]}

    def from_yaml_tree(self, node, tag, ctx):
        from hcipy.field import UnstructuredCoords

        return UnstructuredCoords(node['coords'], xp=get_read_xp())

    def to_info(self, obj):
        return {'size': obj.size, 'ndim': obj.ndim}


class SeparatedCoordsConverter(Converter):
    tags = [TAG_SEPARATED_COORDS]
    types = ['hcipy.SeparatedCoords']

    def to_yaml_tree(self, obj, tag, ctx):
        return {'separated_coords': [_to_numpy(c) for c in obj.separated_coords]}

    def from_yaml_tree(self, node, tag, ctx):
        from hcipy.field import SeparatedCoords

        return SeparatedCoords(node['separated_coords'], xp=get_read_xp())

    def to_info(self, obj):
        return {'size': obj.size, 'dims': obj.dims}


class RegularCoordsConverter(Converter):
    tags = [TAG_REGULAR_COORDS]
    types = ['hcipy.RegularCoords']

    def to_yaml_tree(self, obj, tag, ctx):
        return {
            'delta': _to_numpy(obj.delta),
            'dims': list(obj.dims),
            'zero': _to_numpy(obj.zero),
        }

    def from_yaml_tree(self, node, tag, ctx):
        from hcipy.field import RegularCoords

        return RegularCoords(node['delta'], tuple(node['dims']), node['zero'], xp=get_read_xp())

    def to_info(self, obj):
        return {'size': obj.size, 'dims': obj.dims}


class FieldConverter(Converter):
    tags = [TAG_FIELD]
    types = ['hcipy.OldStyleField', 'hcipy.NewStyleField']

    def to_yaml_tree(self, obj, tag, ctx):
        from hcipy.field.field import OldStyleField

        if isinstance(obj, OldStyleField):
            values = np.asarray(obj)
        else:
            values = _to_numpy(obj.data)

        return {
            'values': values,
            'grid': obj.grid,
        }

    def from_yaml_tree(self, node, tag, ctx):
        from hcipy.field.field import Field, NewStyleField

        xp = get_read_xp()
        values = node['values']
        grid = node.get('grid')

        if is_numpy_namespace(xp):
            return Field(values, grid)
        else:
            return NewStyleField(xp.asarray(values), grid)

    def to_info(self, obj):
        return {
            'shape': obj.shape,
            'tensor_order': obj.tensor_order,
        }


class ModeBasisConverter(Converter):
    tags = [TAG_MODE_BASIS]
    types = ['hcipy.ModeBasis']

    def to_yaml_tree(self, obj, tag, ctx):
        transformation_matrix = obj.transformation_matrix

        if obj.is_sparse:
            transformation_matrix = {
                'data': _to_numpy(transformation_matrix.data),
                'indices': _to_numpy(transformation_matrix.indices),
                'indptr': _to_numpy(transformation_matrix.indptr),
                'shape': list(transformation_matrix.shape),
            }
        else:
            transformation_matrix = _to_numpy(transformation_matrix)

        return {
            'transformation_matrix': transformation_matrix,
            'grid': obj.grid,
            'is_sparse': obj.is_sparse,
        }

    def from_yaml_tree(self, node, tag, ctx):
        from hcipy.mode_basis import ModeBasis

        transformation_matrix = node['transformation_matrix']
        grid = node.get('grid')

        if node['is_sparse']:
            import scipy.sparse

            transformation_matrix = scipy.sparse.csc_matrix(
                (
                    transformation_matrix['data'],
                    transformation_matrix['indices'],
                    transformation_matrix['indptr'],
                ),
                shape=tuple(transformation_matrix['shape']),
            )

        return ModeBasis(transformation_matrix, grid)

    def to_info(self, obj):
        return {
            'num_modes': obj.num_modes,
            'is_sparse': obj.is_sparse,
        }
