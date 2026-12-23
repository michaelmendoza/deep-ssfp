import numpy as np
import pytest

pytest.importorskip('tensorflow')
from deepssfp.dataset import Dataset, StandardScaler, split_indices


def complex_data(slices=20, size=16, pcs=4, seed=0):
    rng = np.random.default_rng(seed)
    shape = (slices, size, size, pcs)
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def test_split_is_ordered_and_disjoint():
    train, val, test = split_indices(1280, ratio=0.8, val_ratio=0.1)
    assert (len(train), len(val), len(test)) == (896, 128, 256)
    assert np.array_equal(np.concatenate([train, val, test]), np.arange(1280))
    # The test data is the last 20% of the data
    assert test[0] == int(0.8 * 1280)


def test_split_without_validation():
    train, val, test = split_indices(100, ratio=0.8, val_ratio=0)
    assert (len(train), len(val), len(test)) == (80, 0, 20)


def test_group_split_keeps_groups_together():
    groups = np.arange(1280) // 80  # 16 volumes with 80 slices
    train, val, test = split_indices(1280, ratio=0.8, val_ratio=0.1, groups=groups)
    in_train, in_val, in_test = set(groups[train]), set(groups[val]), set(groups[test])
    assert not (in_train & in_val) and not (in_train & in_test) and not (in_val & in_test)
    assert (len(in_train), len(in_val), len(in_test)) == (11, 2, 3)
    assert len(train) + len(val) + len(test) == 1280


def test_group_split_with_subject_labels():
    # Two volumes (left and right knee) per subject
    groups = np.repeat(['HV1', 'HV2', 'HV3', 'HV4', 'HV5', 'HV6', 'HV7', 'HV8'], 160)
    train, val, test = split_indices(len(groups), groups=groups)
    assert set(groups[test]) == {'HV7', 'HV8'}
    assert set(groups[val]) == {'HV6'}
    assert not set(groups[train]) & {'HV6', 'HV7', 'HV8'}


def test_group_split_needs_enough_groups():
    with pytest.raises(ValueError):
        split_indices(20, groups=np.arange(20) // 10)


def test_dataset_has_train_validation_and_test_data():
    ds = Dataset('BandRemoval:4', input_data=complex_data(), verbose=False)
    assert ds.x_train.shape == (14, 16, 16, 8)
    assert ds.x_val.shape == (2, 16, 16, 8)
    assert ds.x_test.shape == (4, 16, 16, 8)
    assert ds.y_train.shape == (14, 16, 16, 2)
    assert ds.y_val.shape[0] == 2 and ds.y_test.shape[0] == 4


def test_dataset_group_size():
    ds = Dataset('BandRemoval:2', input_data=complex_data(slices=40), group_size=4, verbose=False)
    assert (len(ds.x_train), len(ds.x_val), len(ds.x_test)) == (28, 4, 8)


def test_scaler_statistics_use_training_data_only():
    data = complex_data()
    data[16:] *= 100  # Large values in the test data must not change the scaler
    ds = Dataset('BandRemoval:4', input_data=data, verbose=False)
    assert abs(ds.inputScaler.std - 1) < 0.2
    assert abs(np.mean(ds.x_train)) < 1e-6
    assert abs(np.std(ds.x_train) - 1) < 1e-6


def test_next_batch_and_output_transform():
    data = complex_data()
    ds = Dataset('BandRemoval:4', input_data=data, verbose=False)
    x, y = ds.next_batch(5)
    assert x.shape == (5, 16, 16, 8) and y.shape == (5, 16, 16, 2)

    # transform(type='output') must undo the output scaling
    restored = ds.transform(ds.y_test, type='output')
    expected = ds.outputScaler.inverse_transform(ds.y_test)
    assert np.allclose(restored[..., 0], expected[..., 0] + 1j * expected[..., 1])
    assert ds.inputScaler.std != ds.outputScaler.std


def test_scaler_with_fraction_of_data():
    data = np.random.default_rng(0).normal(size=(10, 4, 4, 2))
    scaler = StandardScaler(data, stats_faction=0.5)
    assert np.isfinite(scaler.mean) and scaler.std > 0
    assert np.allclose(scaler.inverse_transform(scaler.transform(data)), data)
