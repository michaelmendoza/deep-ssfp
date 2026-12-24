import os
import numpy as np
import pytest

tf = pytest.importorskip('tensorflow')
import deepssfp
from deepssfp.deepssfp import create_training_dataset

MODE = 'BandRemoval:4'


def make_dataset(seed=0):
    rng = np.random.default_rng(seed)
    shape = (20, 32, 32, 4)
    data = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    return deepssfp.Dataset(MODE, input_data=data, verbose=False)


def run(tmp_path, **kwargs):
    options = dict(mode=MODE, model_name='test', model_dir=str(tmp_path), custom_dataset=make_dataset(),
                   batch_size=4, validation_batch_size=2, steps_per_epoch=2)
    options.update(kwargs)
    return deepssfp.train(**options)


def test_training_dataset_shuffles_samples_before_batching():
    x = np.arange(64, dtype=np.float32).reshape(64, 1)
    dataset = create_training_dataset(x, x, batch_size=8)
    batches = [batch[0].numpy().ravel() for batch in dataset.take(16)]
    # Each pass over the data uses every sample once
    assert sorted(np.concatenate(batches[:8]).tolist()) == list(range(64))
    assert sorted(np.concatenate(batches[8:]).tolist()) == list(range(64))
    # Batches are not blocks of adjacent samples, and the order changes every pass
    assert any(np.ptp(batch) > 7 for batch in batches)
    assert not np.array_equal(np.concatenate(batches[:8]), np.concatenate(batches[8:]))


def test_train_saves_best_model_and_resumes(tmp_path):
    model, history, ds, predictions = run(tmp_path, epochs=2)
    model_path = tmp_path / 'test_bandremoval_4.keras'
    assert model_path.is_file()
    assert len(history['loss']) == 2 and len(history['val_loss']) == 2
    assert predictions.shape == ds.y_test.shape

    # The returned model is the saved best model
    saved = tf.keras.models.load_model(str(model_path))
    assert np.allclose(saved.predict(ds.x_val, verbose=0), model.predict(ds.x_val, verbose=0), atol=1e-5)
    val_loss = model.evaluate(ds.x_val, ds.y_val, verbose=0)[0]
    assert val_loss == pytest.approx(min(history['val_loss']), rel=1e-3)

    # Continue training
    _, history, _, _ = run(tmp_path, epochs=3, continue_training=True)
    assert len(history['loss']) == 3


def test_training_continues_from_the_last_epoch(tmp_path, monkeypatch):
    run(tmp_path, epochs=2)
    best_path = tmp_path / 'test_bandremoval_4.keras'
    last_path = tmp_path / 'test_bandremoval_4_last.keras'
    assert best_path.is_file() and last_path.is_file()

    # Continued training starts from the model of the last epoch
    loaded = []
    load_model = tf.keras.models.load_model
    monkeypatch.setattr(tf.keras.models, 'load_model', lambda path, *args, **kwargs: loaded.append(str(path)) or load_model(path, *args, **kwargs))
    run(tmp_path, epochs=3, continue_training=True)
    assert loaded[0] == str(last_path)


def test_interrupted_training_keeps_the_best_model(tmp_path, monkeypatch):
    run(tmp_path, epochs=1)
    best_path = tmp_path / 'test_bandremoval_4.keras'
    last_path = tmp_path / 'test_bandremoval_4_last.keras'
    best = best_path.read_bytes()
    last_path.unlink()

    def interrupted_fit(self, *args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(tf.keras.Model, 'fit', interrupted_fit)
    run(tmp_path, epochs=2, continue_training=True)
    assert last_path.is_file()
    assert best_path.read_bytes() == best


def test_fine_tuning_trains_for_all_epochs(tmp_path):
    run(tmp_path, epochs=2)
    source = os.path.join(str(tmp_path), 'test_bandremoval_4')
    _, history, _, _ = run(tmp_path, epochs=2, fine_tune=True, fine_tune_model_path=source)
    assert len(history['loss']) == 2
    assert history['lr'][0] == pytest.approx(1e-5)
    assert (tmp_path / 'test_finetuned_bandremoval_4.keras').is_file()


def test_fine_tuning_without_source_model_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        run(tmp_path, epochs=1, fine_tune=True, fine_tune_model_path=os.path.join(str(tmp_path), 'missing'))


def test_custom_model_builder(tmp_path):
    from deepssfp.models_att import attention_unet_model
    model, history, _, _ = run(tmp_path, epochs=1, model_builder=attention_unet_model)
    assert model.name == 'attention_unet'
    assert len(history['loss']) == 1
