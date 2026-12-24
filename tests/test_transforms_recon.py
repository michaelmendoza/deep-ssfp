import numpy as np
import pytest

pytest.importorskip('tensorflow')
import deepssfp
from deepssfp import recon, metrics, dataloader


def ellipse_images(shape=(12, 12), seed=0):
    ''' Phase-cycled bSSFP signals from the elliptical signal model with known M '''
    rng = np.random.default_rng(seed)
    M = rng.uniform(0.5, 1.5, shape) * np.exp(1j * rng.uniform(-np.pi, np.pi, shape))
    a = rng.uniform(0.3, 0.9, shape)
    b = rng.uniform(0.1, 0.8, shape)
    theta = rng.uniform(-np.pi, np.pi, shape)
    images = []
    for dphi in [0, np.pi / 2, np.pi, 3 * np.pi / 2]:
        t = theta + dphi
        images.append(M * (1 - a * np.exp(1j * t)) / (1 - b * np.cos(t)))
    return np.stack(images, axis=-1), M


def test_pairs_and_complex_round_trip():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(3, 8, 8, 4)) + 1j * rng.normal(size=(3, 8, 8, 4))
    pairs = deepssfp.from_complex_to_pairs(data)
    assert pairs.shape == (3, 8, 8, 8)
    assert np.allclose(deepssfp.from_pairs_to_complex(pairs), data)


@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
def test_combine_synthetic_banding_for_all_float_types(dtype):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 8, 8, 4)).astype(dtype)
    y = rng.normal(size=(2, 8, 8, 4)).astype(dtype)
    combined = deepssfp.combine_synthetic_banding_datasets(x, y)
    assert combined.shape == (2, 8, 8, 8) and np.isrealobj(combined)
    assert np.array_equal(combined[..., [0, 1, 4, 5]], x)
    assert np.array_equal(combined[..., [2, 3, 6, 7]], y)


def test_geometric_solution_recovers_ellipse_cross_point():
    images, M = ellipse_images()
    Id = recon.gs_recon(images, pc_axis=2, second_pass=False)
    assert np.allclose(Id, M, atol=1e-6)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_gs_recon_3d_accepts_real_imag_pairs(dtype):
    images, _ = ellipse_images()
    data = np.stack([images, images], axis=0)
    expected = recon.gs_recon_3d(data)
    pairs = deepssfp.from_complex_to_pairs(data).astype(dtype)
    assert np.allclose(recon.gs_recon_3d(pairs), expected, atol=1e-3)


def test_image_metrics_detect_scale_errors():
    rng = np.random.default_rng(0)
    target = rng.uniform(0, 100, size=(2, 32, 32))
    same = metrics.calculate_image_metrics(target, target)['global']
    scaled = metrics.calculate_image_metrics(target, 2 * target)['global']
    assert same['ssim'] > 0.999
    assert scaled['ssim'] < 0.95
    assert scaled['psnr'] < 20


def test_evaluate_band_reduction_with_3d_segmentation():
    rng = np.random.default_rng(0)
    target = rng.uniform(1, 2, size=(3, 16, 16)) + 0j
    prediction = target * 1.01
    seg = np.zeros((3, 16, 16), dtype=int)
    seg[0, 4:12, 4:12] = 1  # Segments are in a different place in every sample
    seg[1, 2:6, 2:6] = 1
    seg[2, 8:14, 8:14] = 2
    result = metrics.evaluate_band_reduction(target, prediction, seg)
    assert set(result) == {1, 2}
    assert result[1]['pixels'] == 64  # Segment 1 of the first sample
    assert result[1]['samples'] == 2
    assert result[1]['target_snr'] is not None


def test_phase_full_scale():
    phase = np.array([[0, 1000], [2000, 4000]])
    assert dataloader.phase_full_scale(phase, bits_stored=12) == 4096
    assert dataloader.phase_full_scale(phase, bits_stored=None) == 4000
    assert dataloader.phase_full_scale(phase, bits_stored=16) == 4000


def test_load_raw_datasets_cache(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    calls = []

    def fake_read_rawdata(path, *args, **kwargs):
        calls.append(path)
        return {'data': rng.normal(size=(2, 8, 8)) + 1j * rng.normal(size=(2, 8, 8))}

    monkeypatch.setattr(dataloader, 'read_rawdata', fake_read_rawdata)
    datapath = tmp_path / 'raw'
    datapath.mkdir()
    for name in ['a.dat', 'b.dat']:
        (datapath / name).write_bytes(b'')
    cachepath = tmp_path / 'cache'

    first = dataloader.load_raw_datasets(str(datapath), cachepath=str(cachepath), cache_filename='test_cache')
    assert (cachepath / 'test_cache.npy').is_file()
    second = dataloader.load_raw_datasets(str(datapath), cachepath=str(cachepath), cache_filename='test_cache')
    assert len(calls) == 2  # The second call uses the cache
    assert set(first) == set(second) == {'M', 'seg'}
    assert first['M'].shape == (2, 8, 8, 2)
    assert np.array_equal(first['M'], second['M']) and np.array_equal(first['seg'], second['seg'])

    # No cache file is written with save_dataset=False
    dataloader.load_raw_datasets(str(datapath), cachepath=str(tmp_path / 'none'), cache_filename='x', save_dataset=False)
    assert not (tmp_path / 'none' / 'x.npy').exists()


def test_combine_synthetic_banding_interleaves_any_number_of_phase_cycles():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(2, 4, 4, 8)) + 1j * rng.normal(size=(2, 4, 4, 8))
    x, y = data[..., ::2], data[..., 1::2]
    assert np.array_equal(deepssfp.combine_synthetic_banding_datasets(x, y), data)

    pairs = deepssfp.combine_synthetic_banding_datasets(deepssfp.from_complex_to_pairs(x), deepssfp.from_complex_to_pairs(y))
    assert pairs.shape == (2, 4, 4, 16)
    assert np.allclose(deepssfp.from_pairs_to_complex(pairs), data)


def bssfp_signal(T1, T2, alpha, TR, pcs, df=0.0, M0=1.0):
    '''bSSFP signal at TE = TR/2 for each phase cycle (elliptical signal model).'''
    E1, E2 = np.exp(-TR / T1), np.exp(-TR / T2)
    denominator = 1 - E1 * np.cos(alpha) - E2 ** 2 * (E1 - np.cos(alpha))
    M = M0 * (1 - E1) * np.sin(alpha) / denominator
    a = E2
    b = E2 * (1 - E1) * (1 + np.cos(alpha)) / denominator
    theta = 2 * np.pi * df * TR - pcs
    return M * (1 - a * np.exp(1j * theta)) / (1 - b * np.cos(theta)) * np.exp(1j * np.pi * df * TR) * np.exp(-TR / 2 / T2)


def test_fit_ellipses_recovers_a_known_ellipse():
    t = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    points = (3 + 2 * np.cos(t)) + 1j * (-1 + 0.5 * np.sin(t))
    points = np.stack([points, points * np.exp(0.7j)])
    A, B, C, D, E, F = recon.fit_ellipses(points).T
    x, y = points.real, points.imag
    residual = A[:, None] * x ** 2 + B[:, None] * x * y + C[:, None] * y ** 2 + D[:, None] * x + E[:, None] * y + F[:, None]
    assert np.all(4 * A * C - B ** 2 > 0)
    assert np.allclose(residual / np.abs(F[:, None]), 0, atol=1e-8)
    # Degenerate input (all points the same) gives zeros, not an error
    assert np.all(recon.fit_ellipses(np.ones((1, 8), dtype=complex)) == 0)


def test_planet_recovers_t1_and_t2():
    pytest.importorskip('mssfp')
    alpha, TR = np.deg2rad(22), 3e-3
    pcs = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    tissues = [(0.35, 0.13), (0.8, 0.04), (1.3, 0.11)]
    I = np.stack([bssfp_signal(T1, T2, alpha, TR, pcs, df=40.0) for T1, T2 in tissues])[None]  # [1, tissues, pcs]
    _, T1, T2, _ = recon.planet(I, alpha, TR)
    assert np.allclose(T1[0], [t[0] for t in tissues], rtol=1e-3)
    assert np.allclose(T2[0], [t[1] for t in tissues], rtol=1e-3)
