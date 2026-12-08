from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

__all__ = ['get_read_xp', 'read_context']

_read_xp = ContextVar('hcipy_asdf_read_xp', default=None)


def get_read_xp():
    '''Return the array namespace requested by the current reader.

    If no reader backend was requested, NumPy is returned.
    '''
    xp = _read_xp.get()
    return np if xp is None else xp


@contextmanager
def read_context(xp=None):
    '''Temporarily set the array namespace used when reading ASDF objects.

    Parameters
    ----------
    xp : module or None
        The array namespace to construct arrays in. If None, NumPy is used.
    '''
    token = _read_xp.set(np if xp is None else xp)
    try:
        yield
    finally:
        _read_xp.reset(token)
