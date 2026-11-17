import pytest
import hcipy
import numpy as np
from hcipy._math.backends import to_numpy, array_namespace, is_scalar, all_close, complex_dtype
from hcipy._math import optics
from hcipy._math.einsum import einsum
from hcipy._math.fourier import dft_matrix_regular, dft_matrix_separated
from hcipy._math.separable_filter import make_phase_ramp, make_separable_filter, _kernel
from hcipy._math.random import make_random_generator
from hcipy._math.stats import median, nanmedian
from hcipy._math.subpixel_shift import separable_convolve, subpixel_shift, _row_pass, _col_pass
from hcipy._math import cpu
import io
import math
from scipy.ndimage import affine_transform


def _parameters():
    for func in ['fft', 'ifft', 'fftn', 'ifftn', 'rfft', 'irfft', 'rfftn', 'irfftn', 'hfft', 'ihfft']:
        for dtype_in in ['float32', 'float64', 'complex64', 'complex128']:
            real_out = func.startswith('ir') or func.startswith('h')

            if dtype_in == 'float32' or dtype_in == 'complex64':
                dtype_out = 'float32' if real_out else 'complex64'
            else:
                dtype_out = 'float64' if real_out else 'complex128'

            if func.startswith('r') and dtype_in.startswith('complex'):
                continue

            if func.startswith('ih') and dtype_in.startswith('complex'):
                continue

            for method in ['numpy', 'scipy', 'fftw', 'mkl']:
                if ('r' in func or 'h' in func) and method == 'mkl':
                    # MKL doesn't implement rffts or hffts.
                    continue

                yield (func, method, dtype_in, dtype_out)

@pytest.mark.parametrize('func,method,dtype_in,dtype_out', list(_parameters()))
def test_fft_acceleration(func, method, dtype_in, dtype_out):
    rng = np.random.default_rng(seed=0)

    if method == 'fftw':
        pytest.importorskip('pyfftw')

    if method == 'mkl':
        pytest.importorskip('mkl_fft')

    for N in [32, 128, 1024]:
        x = rng.standard_normal((N, N)).astype(dtype_in)

        if dtype_in.startswith('complex'):
            x = x + 1j * rng.standard_normal((N, N)).astype(dtype_in)

        numpy_func = getattr(np.fft, func)
        hcipy_func = getattr(hcipy._math.fft, func)

        y_numpy = numpy_func(x).astype(dtype_out)
        y_method = hcipy_func(x, method=method)

        if dtype_out == 'complex64' or dtype_out == 'float32':
            rtol = 5e-4
        else:
            rtol = 1e-8

        assert np.allclose(y_numpy, y_method, rtol=rtol, atol=rtol)
        assert y_method.dtype == dtype_out

@pytest.mark.parametrize('mean, std', ((0.0, 1.0), (3.0, 2.0)))
def test_random_generator_distribution(xp, mean, std):
    # Get samples from the Standard Normal distribution.
    rng = make_random_generator(xp, seed=42)
    samples = rng.normal(mean, std, size=(10000,))

    # Basic statistical tests for normal distribution
    assert np.isclose(float(xp.mean(samples)), mean, atol=0.05)
    assert np.isclose(float(xp.std(samples)), std, atol=0.05)


@pytest.mark.parametrize('lam', (1.0, 3.0))
def test_random_generator_poisson(xp, lam):
    # Get samples from the Poisson distribution.
    rng = make_random_generator(xp, seed=42)
    samples = rng.poisson(lam=lam, size=(10000,))
    samples = xp.astype(samples, xp.float32)

    # Basic statistical tests for poisson distribution
    assert np.isclose(float(xp.mean(samples)), lam, atol=0.1)
    assert np.isclose(float(xp.std(samples)), math.sqrt(lam), atol=0.1)


@pytest.mark.parametrize('scale, shape', ((2.0, 2.0), (1.0, 3.0), (1.0, 0.5)))
def test_random_generator_gamma(xp, scale, shape):
    # Get samples from the Gamma distribution.
    rng = make_random_generator(xp, seed=42)
    samples = rng.gamma(scale=scale, shape_param=shape, size=(10000,))

    # Basic statistical tests (mean should be shape * scale)
    assert np.isclose(float(xp.mean(samples)), shape * scale, atol=0.1)
    assert np.isclose(float(xp.std(samples)), math.sqrt(shape) * scale, atol=0.1)


@pytest.mark.parametrize('low, high', ((0.0, 1.0), (-2.0, 5.0)))
def test_random_generator_uniform(xp, low, high):
    # Get samples from the Uniform distribution.
    rng = make_random_generator(xp, seed=42)
    samples = rng.uniform(low, high, size=(10000,))

    # Basic statistical tests for uniform distribution
    mean = (low + high) / 2
    std = (high - low) / math.sqrt(12)
    assert np.isclose(float(xp.mean(samples)), mean, atol=0.05)
    assert np.isclose(float(xp.std(samples)), std, atol=0.05)


@pytest.mark.parametrize('scale', (1.0, 3.0))
def test_random_generator_exponential(xp, scale):
    # Get samples from the Exponential distribution.
    rng = make_random_generator(xp, seed=42)
    samples = rng.exponential(scale=scale, size=(10000,))

    # Basic statistical tests for exponential distribution
    assert np.isclose(float(xp.mean(samples)), scale, atol=0.1)
    assert np.isclose(float(xp.std(samples)), scale, atol=0.1)


@pytest.mark.parametrize('replace', (True, False))
def test_random_generator_choice(xp, replace):
    rng = make_random_generator(xp, seed=42)

    n = 100 if replace else 3

    # Sample from integer range
    samples = rng.choice(10, size=(n,), replace=replace)
    assert samples.shape == (n,)
    assert all(0 <= s < 10 for s in samples)

    # Sample from array
    a = xp.asarray([5, 10, 15, 20])
    samples = rng.choice(a, size=(n,), replace=replace)
    assert samples.shape == (n,)
    assert all(s in [5, 10, 15, 20] for s in to_numpy(samples))

    # Sample with weights (always with replacement)
    p = xp.asarray([0.1, 0.2, 0.3, 0.4])
    samples = rng.choice(a, size=(100,), replace=True, p=p)
    assert samples.shape == (100,)
    assert all(s in [5, 10, 15, 20] for s in to_numpy(samples))


@pytest.mark.parametrize('distribution, args', [
    ('normal', (dict(),)),
    ('gamma', (dict(),)),
    ('poisson', (dict(),)),
    ('uniform', (dict(),)),
    ('exponential', (dict(),)),
    ('choice', ({'a': 10, 'replace': True},)),
])
def test_random_generator_reproducible(xp, distribution, args):
    # Create two make_random_generator objects with same seed
    rng1 = make_random_generator(xp, seed=123)
    rng2 = make_random_generator(xp, seed=123)

    # Generate samples
    samples1 = getattr(rng1, distribution)(size=(100,), **args[0])
    samples2 = getattr(rng2, distribution)(size=(100,), **args[0])

    # Check that samples are identical
    assert np.allclose(to_numpy(samples1), to_numpy(samples2))


@pytest.mark.parametrize('distribution, args', [
    ('normal', (dict(),)),
    ('gamma', (dict(),)),
    ('poisson', (dict(),)),
    ('uniform', (dict(),)),
    ('exponential', (dict(),)),
    ('choice', ({'a': 10, 'replace': True},)),
])
def test_random_generator_copy(xp, distribution, args):
    # Create initial rngs
    rng1 = make_random_generator(xp, seed=42)
    rng2 = rng1.copy()

    # Generate some samples
    samples1 = getattr(rng1, distribution)(size=(10,), **args[0])
    samples2 = getattr(rng2, distribution)(size=(10,), **args[0])

    # Should be identical
    assert np.allclose(to_numpy(samples1), to_numpy(samples2))


@pytest.mark.parametrize('distribution, args', [
    ('normal', (dict(),)),
    ('gamma', (dict(),)),
    ('poisson', (dict(),)),
    ('uniform', (dict(),)),
    ('exponential', (dict(),)),
    ('choice', ({'a': 10, 'replace': True},)),
])
def test_random_generator_different_sizes(xp, distribution, args):
    rng = make_random_generator(xp, seed=42)

    generation_func = getattr(rng, distribution)

    # Test 0D array
    arr_0d = generation_func(size=tuple(), **args[0])
    assert arr_0d.shape == tuple()

    arr_0d = generation_func(size=None, **args[0])
    assert arr_0d.shape == tuple()

    # Test 1D array
    arr_1d = generation_func(size=5, **args[0])
    assert arr_1d.shape == (5,)

    # Test 2D array
    arr_2d = generation_func(size=(3, 4), **args[0])
    assert arr_2d.shape == (3, 4)

    # Test 3D array
    arr_3d = generation_func(size=(2, 3, 4), **args[0])
    assert arr_3d.shape == (2, 3, 4)

def test_random_generator_copy_after_mixed_draws(xp):
    rng = make_random_generator(xp, seed=873)
    rng.normal(size=7)
    rng.poisson(3, size=4)
    clone = rng.copy()
    for distribution, kwargs in [
        ('uniform', {}),
        ('gamma', {'shape_param': 2}),
        ('choice', {'a': 20}),
        ('normal', {}),
    ]:
        first = getattr(rng, distribution)(size=(3, 4), **kwargs)
        second = getattr(clone, distribution)(size=(3, 4), **kwargs)
        assert array_namespace(first) == array_namespace(xp.asarray(0))
        np.testing.assert_array_equal(to_numpy(first), to_numpy(second))
    # Advancing one copy must not advance another copy's stream.
    control = clone.copy()
    rng.normal(size=13)
    np.testing.assert_array_equal(to_numpy(clone.normal(size=11)), to_numpy(control.normal(size=11)))

def test_random_generator_cupy_preserves_global_state():
    cupy = pytest.importorskip('cupy')
    original = cupy.random.get_random_state()
    try:
        cupy.random.set_random_state(cupy.random.RandomState(43))
        expected = cupy.random.normal(size=8)
        cupy.random.set_random_state(cupy.random.RandomState(43))
        rng = make_random_generator(cupy, seed=43)
        samples = rng.normal(size=8)
        assert isinstance(samples, cupy.ndarray)
        assert samples.device.id == cupy.cuda.Device().id
        np.testing.assert_array_equal(to_numpy(cupy.random.normal(size=8)), to_numpy(expected))
    finally:
        cupy.random.set_random_state(original)

_MEDIAN_PARAMS = [
    ((7,), None, False),
    ((6,), None, False),
    ((7,), None, True),
    ((3, 5), 0, False),
    ((3, 5), 1, False),
    ((3, 5), -1, False),
    ((2, 3, 4), (0, 2), False),
    ((2, 3, 4), None, False),
    ((2, 3, 4), 1, True),
    ((4, 6), (0, 1), True),
]

def _check_median(xp, shape, axis, keepdims, *, inject_nans=False):
    rng = np.random.default_rng(seed=0)
    x_np = rng.standard_normal(shape)

    if inject_nans and x_np.size > 0:
        nan_indices = rng.choice(x_np.size, size=max(1, x_np.size // 5), replace=False)
        x_np.flat[nan_indices] = np.nan

    x = xp.asarray(x_np)

    if inject_nans:
        result = nanmedian(x, axis=axis, keepdims=keepdims)
        expected = np.nanmedian(x_np, axis=axis, keepdims=keepdims)
    else:
        result = median(x, axis=axis, keepdims=keepdims)
        expected = np.median(x_np, axis=axis, keepdims=keepdims)

    result_np = to_numpy(result)
    assert result_np.shape == expected.shape
    assert np.allclose(result_np, expected, equal_nan=inject_nans)

@pytest.mark.parametrize('shape, axis, keepdims', _MEDIAN_PARAMS)
def test_median(xp, shape, axis, keepdims):
    _check_median(xp, shape, axis, keepdims)

@pytest.mark.parametrize('shape, axis, keepdims', _MEDIAN_PARAMS)
def test_nanmedian(xp, shape, axis, keepdims):
    _check_median(xp, shape, axis, keepdims, inject_nans=True)

def test_median_0d(xp):
    x_np = np.array(5.0)
    x = xp.asarray(x_np)
    result = median(x)
    assert np.allclose(to_numpy(result), x_np)

def test_median_int_dtype(xp):
    rng = np.random.default_rng(seed=1)
    x_np = rng.integers(0, 100, size=10, dtype=np.int32)
    x = xp.asarray(x_np)

    result = median(x)
    expected = np.median(x_np)

    assert np.allclose(to_numpy(result), expected)

def test_median_even_uses_mean(xp):
    """Regression test: even N must return the mean of the two middles."""
    x_np = np.array([1.0, 2.0, 3.0, 4.0])
    x = xp.asarray(x_np)
    result = median(x)
    assert np.allclose(to_numpy(result), 2.5)

def test_median_axis_empty_tuple(xp):
    """axis=() is a no-op; result should equal input."""
    rng = np.random.default_rng(seed=2)
    x_np = rng.standard_normal((3, 4))
    x = xp.asarray(x_np)
    result = median(x, axis=())
    assert np.allclose(to_numpy(result), x_np)

def test_nanmedian_all_nan_slice(xp):
    """A row/column that is all-NaN should return NaN, not error."""
    x_np = np.array([[1.0, np.nan, 3.0],
                     [np.nan, np.nan, np.nan],
                     [4.0, 5.0, 6.0]], dtype=np.float64)
    x = xp.asarray(x_np)

    result = nanmedian(x, axis=0)
    expected = np.nanmedian(x_np, axis=0)

    result_np = to_numpy(result)
    assert result_np.shape == expected.shape
    assert np.allclose(result_np, expected, equal_nan=True)

def test_to_numpy(xp):
    arr = xp.zeros(10)
    assert isinstance(to_numpy(arr), np.ndarray)

def test_array_namespace(xp):
    arr = xp.zeros(10)
    _ = array_namespace(arr)

def _naive_separable_convolve(img, kernel_row, kernel_col):
    """Per-pixel nearest-boundary reference implementation."""
    rx = kernel_row.shape[0] // 2
    ry = kernel_col.shape[0] // 2
    H, W = img.shape

    tmp = np.empty_like(img)
    for y in range(H):
        for x in range(W):
            acc = 0.0

            for k in range(-rx, rx + 1):
                xx = x + k
                if xx < 0:
                    xx = 0
                elif xx >= W:
                    xx = W - 1

                acc += img[y, xx] * kernel_row[k + rx]

            tmp[y, x] = acc

    out = np.empty_like(tmp)
    for y in range(H):
        for x in range(W):
            acc = 0.0

            for k in range(-ry, ry + 1):
                yy = y + k
                if yy < 0:
                    yy = 0
                elif yy >= H:
                    yy = H - 1

                acc += tmp[yy, x] * kernel_col[k + ry]

            out[y, x] = acc

    return out


def _random_kernel(rng, radius):
    n = 2 * radius + 1
    k = rng.normal(size=n)

    xp = array_namespace(k)
    return k / xp.sum(k)


@pytest.mark.parametrize('H,W,radius', [
    (32, 32, 3),
    (64, 64, 3),
    (128, 32, 5),
    (31, 31, 2),
    (33, 33, 2),
])
def test_separable_convolve(xp, H, W, radius):
    rng = make_random_generator(xp, seed=42)

    img = rng.normal(size=(H, W))
    kx = _random_kernel(rng, radius)
    ky = _random_kernel(rng, radius)

    ref = _naive_separable_convolve(to_numpy(img), to_numpy(kx), to_numpy(ky))

    result = separable_convolve(img, kx, ky)
    result_np = to_numpy(result)

    tol = 1e-4 if result_np.dtype == np.float32 else 1e-12
    assert np.allclose(result_np, ref, atol=tol, rtol=tol), f"max diff: {np.abs(result_np - ref).max()}"


@pytest.mark.parametrize('order', [1, 2, 3, 4, 5])
@pytest.mark.parametrize('row_shift,col_shift', [
    (0.3, 0.3),
    (-0.4, 0.1),
    (0.0, -0.3),
    (-0.5, -0.5),
    (0.5, 0.5),
])
def test_subpixel_shift(xp, order, row_shift, col_shift):
    rng = make_random_generator(xp, seed=42)

    img = rng.normal(size=(64, 64))

    result = to_numpy(subpixel_shift(img, row_shift, col_shift, order=order))

    expected = affine_transform(
        to_numpy(img),
        np.eye(2),
        offset=np.array([row_shift, col_shift]),
        order=order,
        prefilter=False,
        mode='nearest',
    )

    tol = 1e-5 if result.dtype == np.float32 else 1e-12
    assert np.allclose(result, expected, atol=tol, rtol=tol)

def test_zero_kernel(xp):
    rng = make_random_generator(xp, seed=0)
    img = rng.normal(size=(32, 32))
    k = xp.asarray([0.0, 0.0, 1.0, 0.0, 0.0])

    result = separable_convolve(img, k, k)

    assert np.allclose(to_numpy(result), to_numpy(img))


def test_row_col_pass_compiled():
    rng = np.random.default_rng(0)
    img = rng.standard_normal((64, 64))
    kernel = rng.standard_normal(5)
    kernel /= kernel.sum()
    r = len(kernel) // 2

    out_py = np.zeros_like(img)
    out_jit = np.ones_like(img)

    _row_pass.py_func(img, kernel, r, out_py)
    _row_pass(img, kernel, r, out_jit)

    assert np.allclose(out_py, out_jit)

    out_py = np.zeros_like(img)
    out_jit = np.ones_like(img)

    _col_pass.py_func(img, kernel, r, out_py)
    _col_pass(img, kernel, r, out_jit)

    assert np.allclose(out_py, out_jit)


_CGROUP_V2_PATH = "/sys/fs/cgroup/cpu.max"
_CGROUP_V1_QUOTA_PATH = "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"
_CGROUP_V1_PERIOD_PATH = "/sys/fs/cgroup/cpu/cpu.cfs_period_us"


@pytest.fixture
def cgroup_files(monkeypatch):
    files = {}

    def fake_open(path, *args, **kwargs):
        try:
            return io.StringIO(files[str(path)])
        except KeyError:
            raise FileNotFoundError(str(path))

    monkeypatch.setattr(cpu, "open", fake_open, raising=False)
    return files


@pytest.mark.parametrize(
    "content, expected",
    [
        ("50000 100000\n", 0.5),
        ("400000 100000\n", 4.0),
        ("max 100000\n", None),
        ("not_a_number 100000\n", None),
        ("100000\n", None),
    ],
)
def test_cgroup_v2_quota(cgroup_files, content, expected):
    cgroup_files[_CGROUP_V2_PATH] = content
    assert cpu._cgroup_v2_quota() == expected


def test_cgroup_v2_quota_missing_file(cgroup_files):
    assert cpu._cgroup_v2_quota() is None


@pytest.mark.parametrize(
    "quota, period, expected",
    [
        ("50000", "100000", 0.5),
        ("800000", "100000", 8.0),
        ("-1", "100000", None),
        ("0", "100000", None),
        ("not_a_number", "100000", None),
        ("100000", "not_a_number", None),
    ],
)
def test_cgroup_v1_quota(cgroup_files, quota, period, expected):
    cgroup_files[_CGROUP_V1_QUOTA_PATH] = quota + "\n"
    cgroup_files[_CGROUP_V1_PERIOD_PATH] = period + "\n"
    assert cpu._cgroup_v1_quota() == expected


def test_cgroup_v1_quota_missing_file(cgroup_files):
    assert cpu._cgroup_v1_quota() is None


@pytest.mark.parametrize(
    "func",
    [
        "_blas_threadpool_count",
        "_blas_env_override_count",
        "_scheduler_env_override_count",
        "_linux_affinity_count",
        "_windows_affinity_count",
    ],
)
def test_cpu_count_functions(func):
    value = getattr(cpu, func)()
    assert value is None or value >= 1

def test_get_num_available_cores():
    assert cpu.get_num_available_cores() >= 1

def _dft_matrix_naive(x0, u0, dx, du, Nx, Nu):
    """Naive NumPy reference for the DFT matrix exp(1j * u[k] * x[i])."""
    x = np.arange(Nx, dtype=np.float64) * dx + x0
    u = np.arange(Nu, dtype=np.float64) * du + u0
    return np.exp(1j * x[:, None] * u[None, :])


@pytest.mark.parametrize('Nx, Nu', [(3, 4), (16, 8), (64, 64)])
@pytest.mark.parametrize('dtype', ['complex64', 'complex128'])
@pytest.mark.parametrize('conjugate', [False, True])
@pytest.mark.parametrize('transpose', [False, True])
def test_dft_matrix_regular(xp, Nx, Nu, dtype, conjugate, transpose):
    x0, u0, dx, du = -0.3, 1.7, 0.2, -0.05
    dtype = getattr(xp, dtype)

    ref = _dft_matrix_naive(x0, u0, dx, du, Nx, Nu)
    if conjugate:
        ref = np.conj(ref)
    if transpose:
        ref = ref.T

    result = dft_matrix_regular(x0, u0, dx, du, Nx, Nu, xp, dtype, conjugate=conjugate, transpose=transpose)
    result_np = to_numpy(result)

    atol = 1e-12 if dtype == xp.complex128 else 1e-6

    assert result.dtype == dtype
    assert result_np.shape == ref.shape
    assert np.allclose(result_np, ref, atol=atol)

@pytest.mark.parametrize('Nx, Nu', [(3, 4), (16, 8), (64, 64)])
@pytest.mark.parametrize('dtype', ['complex64', 'complex128'])
@pytest.mark.parametrize('conjugate', [False, True])
@pytest.mark.parametrize('transpose', [False, True])
def test_dft_matrix_separated(xp, Nx, Nu, dtype, conjugate, transpose):
    x0, u0, dx, du = -0.3, 1.7, 0.2, -0.05

    dtype = getattr(xp, dtype)
    float_dtype = xp.float32 if dtype == xp.complex64 else xp.float64

    x = xp.arange(Nx, dtype=float_dtype) * dx + x0
    u = xp.arange(Nu, dtype=float_dtype) * du + u0

    ref = _dft_matrix_naive(x0, u0, dx, du, Nx, Nu)
    if conjugate:
        ref = np.conj(ref)
    if transpose:
        ref = ref.T

    result = dft_matrix_separated(x, u, conjugate=conjugate, transpose=transpose)
    result_np = to_numpy(result)

    atol = 1e-12 if dtype == xp.complex128 else 1e-6

    assert result.dtype == dtype
    assert result_np.shape == ref.shape
    assert np.allclose(result_np, ref, atol=atol)

def test_dft_matrix_regular_out():
    x0, u0, dx, du = -0.3, 1.7, 0.2, -0.05
    Nx, Nu = 16, 8
    out = np.empty((Nx, Nu), dtype=np.complex128)

    result = dft_matrix_regular(x0, u0, dx, du, Nx, Nu, np, np.complex128, out=out)

    assert result is out

def test_dft_matrix_separated_out():
    x0, u0, dx, du = -0.3, 1.7, 0.2, -0.05
    Nx, Nu = 16, 8

    x = np.asarray(np.arange(Nx, dtype=np.float64) * dx + x0)
    u = np.asarray(np.arange(Nu, dtype=np.float64) * du + u0)
    out = np.empty((Nx, Nu), dtype=np.complex128)

    result = dft_matrix_separated(x, u, out=out)

    assert result is out

@pytest.mark.parametrize('subscripts, shapes', [
    # basic contractions
    pytest.param("ij,jk->ik", [(4, 5), (5, 6)], id="matmul"),
    pytest.param("bij,bjk->bik", [(3, 4, 5), (3, 5, 6)], id="batched-matmul"),
    pytest.param("ii->", [(5, 5)], id="trace"),
    pytest.param("ii->i", [(5, 5)], id="diagonal"),
    pytest.param("ij->ji", [(4, 5)], id="transpose"),
    pytest.param("i,j->ij", [(4,), (5,)], id="outer-product"),
    pytest.param("i,i->", [(6,), (6,)], id="dot-product"),
    pytest.param("ij,ij->ij", [(4, 5), (4, 5)], id="hadamard"),
    pytest.param("abcd,cdef->abef", [(3, 4, 5, 6), (5, 6, 7, 8)], id="multi-index-contraction"),
    pytest.param("iij,jkk->ik", [(4, 4, 5), (5, 6, 6)], id="diagonals-plus-contraction"),
    # implicit output
    pytest.param("ij,jk", [(4, 5), (5, 6)], id="implicit-matmul"),
    pytest.param("i,j", [(4,), (5,)], id="implicit-outer"),
    pytest.param("ii", [(5, 5)], id="implicit-trace"),
    # scalar (0-d) operands
    pytest.param(",i->i", [(), (5,)], id="scalar-times-vector"),
    pytest.param(",ij->ij", [(), (4, 5)], id="scalar-times-matrix"),
    pytest.param("i,->i", [(5,), ()], id="vector-times-scalar"),
    pytest.param(",->", [(), ()], id="scalar-scalar"),
    # empty dimensions
    pytest.param("ij,jk->ik", [(0, 5), (5, 6)], id="empty-dimension"),
    pytest.param("ij,kj->ik", [(0, 5), (4, 5)], id="empty-result"),
    # multi-operand chains
    pytest.param("ij,jk,kl->il", [(2, 3), (3, 4), (4, 5)], id="three-operand-chain"),
    pytest.param("ij,jk,kl,lm->im", [(2, 3), (3, 4), (4, 5), (5, 6)], id="four-operand"),
    pytest.param("pi,qj,ijkl,rk,sl->pqrs", [(4, 4), (4, 4), (4, 4, 4, 4), (4, 4), (4, 4)], id="five-operand"),
    # single-operand einsum
    pytest.param("ij->", [(3, 4)], id="sum-all"),
    pytest.param("ij->i", [(3, 4)], id="sum-axis-0"),
    pytest.param("ij->j", [(3, 4)], id="sum-axis-1"),
    # diagonals within one operand
    pytest.param("iij->j", [(4, 4, 5)], id="trace-with-extra-axes"),
    pytest.param("iijj->", [(3, 3, 4, 4)], id="double-trace"),
    pytest.param("iii->i", [(3, 3, 3)], id="triple-diagonal"),
    pytest.param("ij,jkk->ik", [(4, 5), (5, 6, 6)], id="diagonal-on-right"),
    pytest.param("iij,jkk->ik", [(4, 4, 5), (5, 6, 6)], id="diagonals-on-both"),
    # broadcast / batch over several dims
    pytest.param("abij,abjk->abik", [(2, 3, 4, 5), (2, 3, 5, 6)], id="multi-batch-dims"),
    pytest.param("bi,cj->bcij", [(2, 3), (4, 5)], id="batch-outer"),
    # stress / high-dimensional
    pytest.param("abcdef,bcdefg->ag", [(2, 3, 4, 5, 2, 3), (3, 4, 5, 2, 3, 6)], id="6d-contraction"),
    pytest.param("abcij,abcjk->abcik", [(2, 3, 4, 5, 6), (2, 3, 4, 6, 7)], id="high-dim-batched"),
    pytest.param("ij,ij->", [(6, 7), (6, 7)], id="all-batch"),
    pytest.param("dc,ba->abcd", [(7, 6), (5, 4)], id="shuffled-index-order"),
    # edge cases
    pytest.param("ij,jk->ik", [(1, 1), (1, 1)], id="size-one-dims"),
    pytest.param("i->", [(1,)], id="single-element-tensor"),
    pytest.param("i,j,k->ijk", [(3,), (4,), (5,)], id="outer-product-3way"),
    pytest.param("bij,bjk->bik", [(20, 10, 12), (20, 12, 8)], id="large-batched"),
    pytest.param("ijk->kji", [(4, 5, 6)], id="chain-transpose"),
    # ellipsis
    pytest.param("...i,...i->...", [(3, 4), (4,)], id="ellipsis-matvec-broadcast"),
    pytest.param("...ij,...jk->...ik", [(2, 3, 4), (4, 5)], id="ellipsis-matmul-broadcast"),
    pytest.param("...ij,...ij->...", [(2, 3, 4), (3, 4)], id="ellipsis-common-batch"),
    pytest.param("i...i->...", [(3, 5, 3)], id="ellipsis-middle"),
    pytest.param("ij->...ij", [(4, 5)], id="out-only-ellipsis"),
    pytest.param("...i->...", [(3, 4)], id="ellipsis-reduce-index"),
    # implicit output with ellipsis
    pytest.param("...i", [(3, 4)], id="implicit-ellipsis"),
    pytest.param("...i,...i", [(3, 4), (4,)], id="implicit-ellipsis-broadcast"),
    pytest.param("i...i", [(3, 5, 3)], id="implicit-ellipsis-middle"),
])
@pytest.mark.parametrize('optimize', [False, True])
def test_einsum(xp, subscripts, shapes, optimize):
    rng = make_random_generator(xp, seed=42)
    arrays = [xp.astype(rng.normal(size=s), xp.float64) for s in shapes]

    arrays_numpy = [to_numpy(arr) for arr in arrays]
    expected = np.einsum(subscripts, *arrays_numpy)

    got = einsum(subscripts, *arrays, optimize=optimize)

    np.testing.assert_allclose(to_numpy(got), expected, atol=1e-14)

@pytest.mark.parametrize('dtype', ['float32', 'float64', 'complex64', 'complex128'])
def test_einsum_dtype(xp, dtype):
    dtype_xp = getattr(xp, dtype)
    rng = make_random_generator(xp, seed=42)

    a = xp.astype(rng.normal(size=(4, 5)), dtype_xp)
    b = xp.astype(rng.normal(size=(5, 6)), dtype_xp)

    if xp.isdtype(dtype_xp, 'complex floating'):
        a = a + xp.asarray(1j, dtype=dtype_xp) * xp.astype(rng.normal(size=(4, 5)), dtype_xp)
        b = b + xp.asarray(1j, dtype=dtype_xp) * xp.astype(rng.normal(size=(5, 6)), dtype_xp)

    tol = 1e-6 if xp.finfo(dtype_xp).bits <= 32 else 1e-14

    expected = np.einsum("ij,jk->ik", to_numpy(a), to_numpy(b))
    got = einsum("ij,jk->ik", a, b)

    assert got.dtype == dtype_xp
    np.testing.assert_allclose(to_numpy(got), expected, atol=tol, rtol=tol)

def test_einsum_int_input(xp):
    a = xp.asarray([[1, 2], [3, 4]])
    b = xp.asarray([[5, 6], [7, 8]])

    expected = np.einsum("ij,jk->ik", to_numpy(a), to_numpy(b))
    got = einsum("ij,jk->ik", a, b)
    np.testing.assert_array_equal(to_numpy(got), expected)

def test_einsum_result_is_scalar(xp):
    result = einsum("i,i->", xp.asarray([1.0, 2.0]), xp.asarray([3.0, 4.0]))
    assert result.ndim == 0

def test_is_scalar():
    assert is_scalar(1.0)
    assert is_scalar(np.array(1.0))
    assert not is_scalar([1.0])
    assert not is_scalar((1.0,))
    assert not is_scalar(np.array([1.0]))
    assert not is_scalar(np.array([[1.0]]))

def _phase_ramp_data(xp, ndim, N):
    """Build phase ramp inputs plus a float64 numpy reference result."""
    rng = make_random_generator(xp, seed=42)
    A = rng.normal(0, 1, size=(N,) * ndim) + 1j * rng.normal(0, 1, size=(N,) * ndim)

    x_coords = [xp.arange(N, dtype=xp.float64) * 1e-3 for _ in range(ndim)]
    grid = hcipy.CartesianGrid(hcipy.SeparatedCoords(x_coords))

    slopes = [(a + 1) * 1e-3 for a in range(ndim)]

    ref = to_numpy(A)
    for a in range(ndim):
        x_np = np.arange(N) * 1e-3
        shape = [1] * ndim
        shape[ndim - 1 - a] = N
        ref = ref * np.exp(1j * slopes[a] * x_np).reshape(shape)

    return slopes, grid, A, ref


_PHASE_RAMP_CASES = [
    (1, 64), (1, 512), (1, 2048),
    (2, 64), (2, 512), (2, 2048),
    (3, 32), (3, 64),
    (4, 16), (4, 32),
]


@pytest.mark.parametrize('ndim, N', _PHASE_RAMP_CASES)
def test_phase_ramp_roundtrip(xp, ndim, N):
    slopes, grid, A, ref = _phase_ramp_data(xp, ndim, N)
    filt = make_phase_ramp(slopes, grid)
    result = filt.apply(A)
    assert result.shape == grid.shape
    assert np.allclose(to_numpy(result), ref, rtol=1e-4, atol=1e-5)

    result_full = filt.apply(xp.ones_like(A))
    assert np.allclose(to_numpy(result_full), to_numpy(filt.full), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize('ndim, N', _PHASE_RAMP_CASES)
def test_phase_ramp_numpy_roundtrip(ndim, N):
    slopes, grid, A, ref = _phase_ramp_data(np, ndim, N)
    filt = make_phase_ramp(slopes, grid)

    result = filt.apply(A)
    assert np.allclose(result, ref, rtol=1e-4, atol=1e-5)

    out = np.empty_like(A)
    result_out = filt.apply_numpy(A, out=out)
    assert result_out is out
    assert np.allclose(out, ref, rtol=1e-4, atol=1e-5)

    A_in = A.copy()
    result_in = filt.apply_numpy(A_in, out=A_in)
    assert result_in is A_in
    assert np.allclose(A_in, ref, rtol=1e-4, atol=1e-5)

    phase = ref / A

    result_inv = filt.apply(A, inverse=True)
    assert np.allclose(result_inv, A / phase, rtol=1e-4, atol=1e-5)

    out_inv = np.empty_like(A)
    result_out_inv = filt.apply_numpy(A, out=out_inv, inverse=True)
    assert result_out_inv is out_inv
    assert np.allclose(out_inv, A / phase, rtol=1e-4, atol=1e-5)

    A_in_inv = A.copy()
    result_in_inv = filt.apply_numpy(A_in_inv, out=A_in_inv, inverse=True)
    assert result_in_inv is A_in_inv
    assert np.allclose(A_in_inv, A / phase, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize('ndim, N', _PHASE_RAMP_CASES)
def test_separable_filter_roundtrip(ndim, N):
    slopes, grid, A, ref = _phase_ramp_data(np, ndim, N)
    rng = np.random.default_rng(seed=0)
    apod = tuple(np.exp(rng.standard_normal(N)) for _ in range(ndim))
    filt = make_separable_filter(apod, threshold=0)

    result = filt.apply(A)
    assert np.allclose(result, A * filt.full, rtol=1e-4, atol=1e-5)

    ref_filt = np.ones((N,) * ndim)
    for a, f in enumerate(apod):
        shape = [1] * ndim
        shape[a] = N
        ref_filt = ref_filt * f.reshape(shape)
    assert np.allclose(filt.full, ref_filt, rtol=1e-4, atol=1e-5)

    result_inv = filt.apply(A, inverse=True)
    assert np.allclose(result_inv, A / ref_filt, rtol=1e-4, atol=1e-5)


def test_make_phase_ramp_requires_separated_grid():
    x = np.arange(8) * 1e-3
    grid = hcipy.CartesianGrid(hcipy.UnstructuredCoords((x, x + 1)))
    with pytest.raises(ValueError):
        make_phase_ramp([1e-3, 2e-3], grid)


def _check_kernel(kernel, arr, factors, nbatch=1):
    A = arr.reshape((nbatch,) + arr.shape[-len(factors):])
    out_compiled = np.empty_like(A)
    kernel(A, *factors, out_compiled)

    out_python = np.empty_like(A)
    kernel.py_func(A, *factors, out_python)

    assert np.allclose(out_compiled, out_python)

    ref = A.copy()
    for a, f in enumerate(factors):
        shape = [1] * A.ndim
        shape[a + 1] = f.shape[0]
        ref = ref * f.reshape(shape)
    assert np.allclose(out_compiled, ref)


@pytest.mark.parametrize('ndim', [1, 2, 3, 4])
@pytest.mark.parametrize('nbatch', [1, 2, 6])
def test_filter_nd_kernels(ndim, nbatch):
    shape = tuple(range(4, 4 + ndim))[::-1][:ndim]
    rng = np.random.default_rng(seed=0)
    A = rng.standard_normal((nbatch,) + shape) + 1j * rng.standard_normal((nbatch,) + shape)
    factors = tuple(np.exp(1j * rng.standard_normal(s)) for s in shape)
    _check_kernel(_kernel(ndim), A, factors, nbatch)


@pytest.mark.parametrize('ndim, N', [(2, 64), (2, 512)])
def test_separable_filter_batched(ndim, N):
    slopes, grid, A, ref = _phase_ramp_data(np, ndim, N)
    filt = make_phase_ramp(slopes, grid)

    B = A[np.newaxis, np.newaxis] * np.ones((2, 3) + (1,) * ndim, dtype=A.dtype)
    result = filt.apply(B)
    assert np.allclose(result, B * (ref / A), rtol=1e-4, atol=1e-5)

    out = np.empty_like(B)
    result_out = filt.apply_numpy(B, out=out)
    assert result_out is out
    assert np.allclose(out, B * (ref / A), rtol=1e-4, atol=1e-5)

    result_inv = filt.apply(B, inverse=True)
    assert np.allclose(result_inv, B / (ref / A), rtol=1e-4, atol=1e-5)


def test_complex_dtype(xp):
    # Check the mapping from real/complex precision to complex dtype.
    assert complex_dtype(xp, xp.float32) == xp.complex64
    assert complex_dtype(xp, xp.complex64) == xp.complex64
    assert complex_dtype(xp, xp.float64) == xp.complex128
    assert complex_dtype(xp, xp.complex128) == xp.complex128


def _assert_matches_fallback(reference_result, fallback_result):
    assert all_close(to_numpy(reference_result), to_numpy(fallback_result))

def test_optics_scalar_field(xp):
    # Set up a scalar complex electric field and per-pixel weights.
    values = np.array([1 + 2j, -0.5 + 0.25j, 2 - 3j, 0.1 + 0j])
    data = xp.asarray(values)
    weights = xp.asarray(np.linspace(0.5, 2.0, values.size))

    # Calculate the expected Stokes components.
    expected_intensity = xp.abs(data)**2
    zeros = xp.zeros_like(expected_intensity)

    # Check the Stokes components.
    assert all_close(optics.stokes_i(data), expected_intensity)
    assert all_close(optics.stokes_q(data), zeros)
    assert all_close(optics.stokes_u(data), zeros)
    assert all_close(optics.stokes_v(data), zeros)

    # Check the power calculation.
    expected_power = expected_intensity * weights
    assert all_close(optics.power(data, weights), expected_power)

    # Check the phase calculation.
    expected_phase = xp.atan2(xp.imag(data), xp.real(data))
    assert all_close(optics.phase(data), expected_phase)

    # Check that the NumExpr implementations match the fallback implementations.
    reference_data = to_numpy(data)
    reference_weights = to_numpy(weights)

    for numpy_func, fallback_func in [
        (optics.stokes_i_numpy, optics.stokes_i_fallback),
        (optics.stokes_q_numpy, optics.stokes_q_fallback),
        (optics.stokes_u_numpy, optics.stokes_u_fallback),
        (optics.stokes_v_numpy, optics.stokes_v_fallback),
    ]:
        reference_result = numpy_func(reference_data, None)
        fallback_result = fallback_func(data, None)
        _assert_matches_fallback(reference_result, fallback_result)

    # Check power and phase against the fallback implementations.
    reference_result = optics.power_numpy(reference_data, reference_weights, None)
    fallback_result = optics.power_fallback(data, weights, None)
    _assert_matches_fallback(reference_result, fallback_result)

    reference_result = optics.phase_numpy(reference_data)
    fallback_result = optics.phase_fallback(data)
    _assert_matches_fallback(reference_result, fallback_result)


def test_optics_vector_field(xp):
    # Set up a vector electric field and per-pixel weights.
    values = np.array([
        [1 + 1j, 0.5 - 0.2j, -1 + 0.5j],
        [0.2 + 0.3j, -0.7 + 0.1j, 0.4 - 0.6j],
    ])
    data = xp.asarray(values)
    weights = xp.asarray(np.array([0.5, 1.0, 2.0]))

    # Calculate the expected Stokes components.
    expected_intensity = xp.sum(xp.abs(data)**2, axis=0)
    expected_q = xp.abs(data[0, :])**2 - xp.abs(data[1, :])**2
    expected_u = 2 * xp.real(data[0, :] * xp.conj(data[1, :]))
    expected_v = -2 * xp.imag(data[0, :] * xp.conj(data[1, :]))

    # Check the Stokes components.
    assert all_close(optics.stokes_i(data), expected_intensity)
    assert all_close(optics.stokes_q(data), expected_q)
    assert all_close(optics.stokes_u(data), expected_u)
    assert all_close(optics.stokes_v(data), expected_v)

    # Check the power calculation.
    expected_power = expected_intensity * weights
    assert all_close(optics.power(data, weights), expected_power)

    # Check that the NumExpr implementations match the fallback implementations.
    reference_data = to_numpy(data)
    reference_weights = to_numpy(weights)

    for numpy_func, fallback_func in [
        (optics.stokes_i_numpy, optics.stokes_i_fallback),
        (optics.stokes_q_numpy, optics.stokes_q_fallback),
        (optics.stokes_u_numpy, optics.stokes_u_fallback),
        (optics.stokes_v_numpy, optics.stokes_v_fallback),
    ]:
        reference_result = numpy_func(reference_data, None)
        fallback_result = fallback_func(data, None)
        _assert_matches_fallback(reference_result, fallback_result)

    # Check the power calculation against the fallback implementation.
    reference_result = optics.power_numpy(reference_data, reference_weights, None)
    fallback_result = optics.power_fallback(data, weights, None)
    _assert_matches_fallback(reference_result, fallback_result)


def test_optics_tensor_field(xp):
    # Set up a linear polarizer Jones matrix and an input Stokes vector.
    n = 4
    jones_matrix = np.zeros((2, 2, n), dtype='complex128')
    jones_matrix[0, 0, :] = 1

    data = xp.asarray(jones_matrix)
    input_stokes_vector = xp.asarray([2.0, np.sqrt(2), 0.0, np.sqrt(2)])
    weights = xp.asarray(np.linspace(0.5, 2.0, n))

    # Calculate the expected Mueller matrix for a linear polarizer.
    expected_mueller = np.zeros((4, 4, n))
    expected_mueller[0, 0, :] = 0.5
    expected_mueller[0, 1, :] = 0.5
    expected_mueller[1, 0, :] = 0.5
    expected_mueller[1, 1, :] = 0.5

    # Calculate the expected Stokes vector from the Mueller matrix.
    expected_stokes = np.einsum('ij...,j->i...', expected_mueller, to_numpy(input_stokes_vector))

    intensity = xp.asarray(expected_stokes[0])
    q = xp.asarray(expected_stokes[1])
    u = xp.asarray(expected_stokes[2])
    v = xp.asarray(expected_stokes[3])

    # Check the Stokes components.
    assert all_close(optics.stokes_i(data, input_stokes_vector), intensity)
    assert all_close(optics.stokes_q(data, input_stokes_vector), q)
    assert all_close(optics.stokes_u(data, input_stokes_vector), u)
    assert all_close(optics.stokes_v(data, input_stokes_vector), v)

    # Check the derived polarization quantities.
    expected_degree = xp.sqrt(q**2 + u**2 + v**2) / intensity
    assert all_close(optics.polarization_degree(intensity, q, u, v), expected_degree)

    expected_linear_degree = xp.sqrt(q**2 + u**2) / intensity
    assert all_close(optics.linear_polarization_degree(intensity, q, u), expected_linear_degree)

    expected_angle = 0.5 * xp.atan2(u, q)
    assert all_close(optics.linear_polarization_angle(q, u), expected_angle)

    expected_ellipticity = v / (intensity + xp.sqrt(q**2 + u**2))
    assert all_close(optics.ellipticity(intensity, q, u, v), expected_ellipticity)

    # Check that the NumExpr implementations match the fallback implementations.
    reference_data = to_numpy(data)
    reference_input_stokes_vector = to_numpy(input_stokes_vector)
    reference_weights = to_numpy(weights)

    for numpy_func, fallback_func in [
        (optics.stokes_i_numpy, optics.stokes_i_fallback),
        (optics.stokes_q_numpy, optics.stokes_q_fallback),
        (optics.stokes_u_numpy, optics.stokes_u_fallback),
        (optics.stokes_v_numpy, optics.stokes_v_fallback),
    ]:
        reference_result = numpy_func(reference_data, reference_input_stokes_vector)
        fallback_result = fallback_func(data, input_stokes_vector)
        _assert_matches_fallback(reference_result, fallback_result)

    # Check the power calculation.
    reference_result = optics.power_numpy(reference_data, reference_weights, reference_input_stokes_vector)
    fallback_result = optics.power_fallback(data, weights, input_stokes_vector)
    _assert_matches_fallback(reference_result, fallback_result)

    # Check the derived polarization quantities against the fallback implementations.
    reference_intensity = to_numpy(intensity)
    reference_q = to_numpy(q)
    reference_u = to_numpy(u)
    reference_v = to_numpy(v)

    reference_result = optics.polarization_degree_numpy(reference_intensity, reference_q, reference_u, reference_v)
    fallback_result = optics.polarization_degree_fallback(intensity, q, u, v)
    _assert_matches_fallback(reference_result, fallback_result)

    reference_result = optics.linear_polarization_degree_numpy(reference_intensity, reference_q, reference_u)
    fallback_result = optics.linear_polarization_degree_fallback(intensity, q, u)
    _assert_matches_fallback(reference_result, fallback_result)

    reference_result = optics.linear_polarization_angle_numpy(reference_q, reference_u)
    fallback_result = optics.linear_polarization_angle_fallback(q, u)
    _assert_matches_fallback(reference_result, fallback_result)

    reference_result = optics.ellipticity_numpy(reference_intensity, reference_q, reference_u, reference_v)
    fallback_result = optics.ellipticity_fallback(intensity, q, u, v)
    _assert_matches_fallback(reference_result, fallback_result)


def test_jones_to_mueller_array_api():
    import array_api_strict as xp

    from hcipy.optics import jones_to_mueller

    # Set up an identity Jones matrix as a tensor Field.
    grid = hcipy.make_pupil_grid(1, xp=xp)
    jones_matrix = hcipy.NewStyleField(xp.asarray(np.eye(2, dtype='complex128')[:, :, None]), grid)

    # Check that the identity Jones matrix produces an identity Mueller matrix.
    mueller_matrix = jones_to_mueller(jones_matrix)
    expected = hcipy.NewStyleField(xp.asarray(np.eye(4)[:, :, None]), grid)

    assert isinstance(mueller_matrix, hcipy.NewStyleField)
    assert mueller_matrix.grid is grid
    assert all_close(mueller_matrix, expected)
