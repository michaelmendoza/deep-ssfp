import os
import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('tensorflow')
import deepssfp
from deepssfp import diffusion


def make_dataset(mode='BandRemoval:4', seed=0):
    rng = np.random.default_rng(seed)
    shape = (20, 16, 16, 4)
    data = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    return deepssfp.Dataset(mode, input_data=data, verbose=False)


def small_model(**kwargs):
    options = dict(cond_channels=8, out_channels=2, base_channels=8, timesteps=20)
    options.update(kwargs)
    return diffusion.create_model(**options)


def test_last_diffusion_step_is_noise():
    for timesteps in [20, 400, 1000]:
        model = small_model(timesteps=timesteps)
        assert float(model.alphas_bar[0]) > 0.9
        assert float(model.alphas_bar[-1]) < 1e-3


def test_network_output_shape_and_size_check():
    model = small_model()
    x = torch.randn(3, 2, 16, 16)
    cond = torch.randn(3, 8, 16, 16)
    t = torch.tensor([0, 5, 19])
    assert model.model(x, cond, t).shape == (3, 2, 16, 16)
    with pytest.raises(ValueError):
        model.model(torch.randn(1, 2, 18, 18), torch.randn(1, 8, 18, 18), t[:1])


def test_sampling_is_reproducible_with_a_seed():
    model = small_model().eval()
    x = np.random.default_rng(0).normal(size=(3, 16, 16, 8))
    first = diffusion.predict(model, x, batch_size=2, seed=1)
    second = diffusion.predict(model, x, batch_size=2, seed=1)
    other = diffusion.predict(model, x, batch_size=2, seed=2)
    assert first.shape == (3, 16, 16, 2)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)
    assert diffusion.predict(model, x, sampling_steps=5).shape == (3, 16, 16, 2)
    assert diffusion.predict(model, x, num_averages=2).shape == (3, 16, 16, 2)


@pytest.mark.parametrize('prediction', ['x0', 'eps'])
def test_sampling_recovers_the_target_from_a_perfect_network(prediction):
    # A network that knows the target must give the target back, for every sampler
    target = torch.randn(2, 2, 16, 16)
    model = small_model(prediction=prediction, timesteps=50)

    def perfect(x_t, cond, t):
        if prediction == 'x0':
            return target
        alpha_bar = model.alphas_bar[t].view(-1, 1, 1, 1)
        return (x_t - torch.sqrt(alpha_bar) * target) / torch.sqrt(1 - alpha_bar)

    model.model.forward = perfect
    cond = torch.randn(2, 8, 16, 16)
    generator = torch.Generator().manual_seed(0)
    assert torch.allclose(model.sample(cond, generator=generator), target, atol=1e-3)
    assert torch.allclose(model.sample(cond, sampling_steps=10, generator=generator), target, atol=1e-3)


def test_train_saves_best_model_and_resumes(tmp_path):
    ds = make_dataset()
    options = dict(model_name='test', model_dir=str(tmp_path), batch_size=4, timesteps=20,
                   base_channels=8, device='cpu', seed=0, verbose=False)
    model, history = diffusion.train(ds, epochs=2, **options)
    assert len(history['loss']) == 2 and len(history['val_loss']) == 2
    assert (tmp_path / 'test_bandremoval_4_diffusion.pt').is_file()

    # The saved model is the best model, and gives the same predictions
    loaded, saved_history = diffusion.load_model(ds.mode, 'test', str(tmp_path), device='cpu')
    assert len(saved_history['val_loss']) == int(np.argmin(history['val_loss'])) + 1
    assert np.allclose(diffusion.predict(model, ds.x_test), diffusion.predict(loaded, ds.x_test), atol=1e-5)

    # Continue training
    _, history = diffusion.train(ds, epochs=3, continue_training=True, **options)
    assert len(history['loss']) == 3


def test_early_stopping_holds_when_training_is_continued(tmp_path, monkeypatch):
    ds = make_dataset()
    options = dict(model_name='test', model_dir=str(tmp_path), batch_size=4, timesteps=20, base_channels=8,
                   device='cpu', seed=0, verbose=False, epochs=10, patience=2)
    losses = iter(range(100))
    monkeypatch.setattr(diffusion, '_validation_loss', lambda *args: float(next(losses)))  # Never improves

    _, history = diffusion.train(ds, **options)
    assert len(history['val_loss']) == 3

    _, history = diffusion.train(ds, continue_training=True, **options)
    assert len(history['val_loss']) == 3


def test_training_reduces_the_loss(tmp_path):
    ds = make_dataset()
    _, history = diffusion.train(ds, model_name='test', model_dir=str(tmp_path), epochs=15, batch_size=4,
                                 timesteps=20, base_channels=8, lr=2e-3, device='cpu', seed=0, verbose=False)
    assert history['loss'][-1] < 0.8 * history['loss'][0]


def test_diffusion_predictions_work_with_analysis_metrics(tmp_path):
    import sys, types
    sys.modules.setdefault('mssfp', types.ModuleType('mssfp'))  # mssfp is only needed to create datasets
    import deepssfp.analysis as analysis

    ds = make_dataset()
    model = small_model().eval()
    pred, target = analysis.run_inference_on_test_dataset(ds, model, predict=diffusion.predict)
    assert pred.shape == target.shape == (4, 16, 16)
    assert np.iscomplexobj(pred) and np.iscomplexobj(target)
    metrics = analysis.compute_image_metrics(pred, target)
    assert np.isfinite(metrics['psnr']['mean'])
