from pathlib import Path

import asdf
from asdf.resource import DirectoryResourceMapping

__all__ = [
    'EXTENSION_URI',
    'MANIFEST_URI',
    'TAG_GRID',
    'TAG_FIELD',
    'TAG_MODE_BASIS',
    'TAG_UNSTRUCTURED_COORDS',
    'TAG_SEPARATED_COORDS',
    'TAG_REGULAR_COORDS',
    'get_extensions',
    'get_resource_mappings',
    'register',
    'ensure_registered',
]

EXTENSION_URI = 'asdf://hcipy.org/extensions/hcipy-1.0.0'
MANIFEST_URI = 'asdf://hcipy.org/manifests/hcipy-1.0.0'

TAG_GRID = 'asdf://hcipy.org/tags/grid-1.0.0'
TAG_FIELD = 'asdf://hcipy.org/tags/field-1.0.0'
TAG_MODE_BASIS = 'asdf://hcipy.org/tags/mode-basis-1.0.0'
TAG_UNSTRUCTURED_COORDS = 'asdf://hcipy.org/tags/unstructured-coords-1.0.0'
TAG_SEPARATED_COORDS = 'asdf://hcipy.org/tags/separated-coords-1.0.0'
TAG_REGULAR_COORDS = 'asdf://hcipy.org/tags/regular-coords-1.0.0'

_RESOURCE_ROOT = Path(__file__).parent / 'resources'


def get_resource_mappings():
    '''Return the ASDF resource mappings for the HCIPy extension.
    '''
    return [
        DirectoryResourceMapping(
            _RESOURCE_ROOT / 'manifests',
            'asdf://hcipy.org/manifests/',
            filename_pattern='*.yaml',
            stem_filename=True,
        ),
        DirectoryResourceMapping(
            _RESOURCE_ROOT / 'schemas',
            'asdf://hcipy.org/schemas/',
            filename_pattern='*.yaml',
            stem_filename=True,
        ),
    ]


def get_extensions():
    '''Return the HCIPy ASDF extensions.
    '''
    from asdf.extension import ManifestExtension

    from .converters import (
        FieldConverter,
        GridConverter,
        ModeBasisConverter,
        RegularCoordsConverter,
        SeparatedCoordsConverter,
        UnstructuredCoordsConverter,
    )

    return [
        ManifestExtension.from_uri(
            MANIFEST_URI,
            converters=[
                GridConverter(),
                UnstructuredCoordsConverter(),
                SeparatedCoordsConverter(),
                RegularCoordsConverter(),
                FieldConverter(),
                ModeBasisConverter(),
            ],
        )
    ]


def register(config=None):
    '''Register the HCIPy ASDF extension with an ASDF configuration.

    Parameters
    ----------
    config : asdf.config.AsdfConfig or None
        The configuration to register with. If None, the global ASDF
        configuration is used.
    '''
    if config is None:
        config = asdf.get_config()

    for mapping in get_resource_mappings():
        config.add_resource_mapping(mapping)

    for extension in get_extensions():
        config.add_extension(extension)


def ensure_registered(config=None):
    '''Ensure that the HCIPy ASDF extension is registered.

    Importing :mod:`hcipy_asdf` only defines the extension; it does not
    register it. ASDF registers the extension automatically through its entry
    points. This function is a fallback for source checkouts or editable
    installs whose entry-point metadata has not been refreshed, and is a no-op
    when the extension is already present.

    Parameters
    ----------
    config : asdf.config.AsdfConfig or None
        The configuration to check. If None, the global ASDF configuration is
        used.

    Returns
    -------
    asdf.config.AsdfConfig
        The configuration that was checked.
    '''
    if config is None:
        config = asdf.get_config()

    if EXTENSION_URI not in {getattr(extension, 'extension_uri', None) for extension in config.extensions}:
        register(config)

    return config
