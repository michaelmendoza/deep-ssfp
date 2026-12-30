"""
Conditional diffusion model (DDPM) for DeepSSFP experiments. Uses PyTorch.

The model learns to generate the target of a deepssfp Dataset (for example the
real/imaginary channels of the GS image) from noise, conditioned on the input
of the Dataset (the phase-cycled images). It uses the same data, scaling and
training/validation/test split as the U-Net models, so results can be compared
with the same metrics.

Usage
-----
from deepssfp import diffusion
ds = deepssfp.Dataset('BandRemoval:4', input_data=data)
model, history = diffusion.train(ds, model_name='phantom', epochs=200)
predictions = diffusion.predict(model, ds.x_test)    # scaled, like deepssfp.predict

This module is not imported by `import deepssfp`, so PyTorch is only needed
when the diffusion model is used.
"""
import os
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_device(device: Optional[str] = None) -> torch.device:
    """Returns the given device, or the best available one (CUDA, Apple MPS, CPU)."""
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def to_tensor(data: np.ndarray) -> torch.Tensor:
    """Converts [slices, height, width, channels] data to a [slices, channels, height, width] float tensor."""
    return torch.from_numpy(np.ascontiguousarray(np.moveaxis(data, -1, 1))).float()


def to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Converts a [slices, channels, height, width] tensor to [slices, height, width, channels] data."""
    return np.moveaxis(tensor.detach().cpu().numpy(), 1, -1)


# -------------------------------------------------
# Network
# -------------------------------------------------

class TimeEmbedding(nn.Module):
    """Sinusoidal embedding of the diffusion step, followed by a small MLP."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim * 4))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t.float()[:, None] * freqs[None, :]
        return self.mlp(torch.cat([torch.sin(args), torch.cos(args)], dim=1))


class ResBlock(nn.Module):
    """Residual block of two convolutions. The time embedding is added between them."""

    def __init__(self, in_channels: int, out_channels: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(time_embedding)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class ConditionalUNet(nn.Module):
    """U-Net that denoises a noisy target, given the conditioning images.

    Parameters
    ----------
    cond_channels : int
        Number of conditioning channels (channels of the Dataset input)
    out_channels : int
        Number of target channels (channels of the Dataset output)
    base_channels : int
        Number of features of the first level (a multiple of 8)
    channel_mults : tuple
        Feature multiplier of every level. The image is downsampled by 2
        between levels, so height and width must be divisible by
        2 ** (len(channel_mults) - 1).
    """

    def __init__(self, cond_channels: int, out_channels: int, base_channels: int = 48,
                 channel_mults: Tuple[int, ...] = (1, 2, 4)):
        super().__init__()
        self.cond_channels = cond_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.channel_mults = tuple(channel_mults)

        time_dim = base_channels * 4
        self.time_embedding = TimeEmbedding(base_channels)
        self.conv_in = nn.Conv2d(out_channels + cond_channels, base_channels, 3, padding=1)

        channels = [base_channels * m for m in self.channel_mults]
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        previous = base_channels
        for index, count in enumerate(channels):
            self.down_blocks.append(nn.ModuleList([ResBlock(previous, count, time_dim), ResBlock(count, count, time_dim)]))
            previous = count
            if index < len(channels) - 1:
                self.downsamples.append(nn.Conv2d(count, count, 3, stride=2, padding=1))

        self.up_convs = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        for count in reversed(channels[:-1]):
            self.up_convs.append(nn.Conv2d(previous, count, 3, padding=1))
            self.up_blocks.append(nn.ModuleList([ResBlock(count * 2, count, time_dim), ResBlock(count, count, time_dim)]))
            previous = count

        self.norm_out = nn.GroupNorm(8, previous)
        self.conv_out = nn.Conv2d(previous, out_channels, 3, padding=1)

    def forward(self, x_t: torch.Tensor, cond: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        factor = 2 ** (len(self.channel_mults) - 1)
        if x_t.shape[-2] % factor != 0 or x_t.shape[-1] % factor != 0:
            raise ValueError(f"Image height and width must be divisible by {factor}, got {tuple(x_t.shape[-2:])}")

        time_embedding = self.time_embedding(t)
        h = self.conv_in(torch.cat([x_t, cond], dim=1))

        skips = []
        for index, blocks in enumerate(self.down_blocks):
            for block in blocks:
                h = block(h, time_embedding)
            if index < len(self.downsamples):
                skips.append(h)
                h = self.downsamples[index](h)

        for up_conv, blocks in zip(self.up_convs, self.up_blocks):
            h = up_conv(F.interpolate(h, scale_factor=2, mode='nearest'))
            h = torch.cat([h, skips.pop()], dim=1)
            for block in blocks:
                h = block(h, time_embedding)

        return self.conv_out(F.silu(self.norm_out(h)))


# -------------------------------------------------
# Diffusion process
# -------------------------------------------------

class GaussianDiffusion(nn.Module):
    """Denoising diffusion (DDPM) of the target, conditioned on the input images.

    Parameters
    ----------
    model : ConditionalUNet
        Denoising network
    timesteps : int
        Number of diffusion steps
    prediction : str
        What the network predicts from the noisy target: 'x0' (the clean
        target, default) or 'eps' (the noise). Predicting the clean target
        trains faster for image-to-image tasks like band removal, where the
        conditioning images nearly determine the target.
    beta_start, beta_end : float
        Linear noise schedule for 1000 steps. It is rescaled for other numbers
        of steps, so that the last step is always (almost) pure noise.
    """

    def __init__(self, model: ConditionalUNet, timesteps: int = 400, prediction: str = 'x0',
                 beta_start: float = 1e-4, beta_end: float = 0.02):
        super().__init__()
        if prediction not in ('x0', 'eps'):
            raise ValueError("prediction must be 'x0' or 'eps'")
        self.model = model
        self.timesteps = timesteps
        self.prediction = prediction

        scale = 1000 / timesteps
        betas = torch.linspace(beta_start * scale, beta_end * scale, timesteps, dtype=torch.float64).clamp(max=0.999)
        alphas = 1.0 - betas
        alphas_bar = torch.cumprod(alphas, dim=0)
        self.register_buffer('betas', betas.float())
        self.register_buffer('alphas', alphas.float())
        self.register_buffer('alphas_bar', alphas_bar.float())

    def add_noise(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Returns the noisy target x_t of the forward process."""
        a_bar = self.alphas_bar[t].view(-1, 1, 1, 1)
        return torch.sqrt(a_bar) * x0 + torch.sqrt(1 - a_bar) * noise

    def loss(self, cond: torch.Tensor, x0: torch.Tensor, t: Optional[torch.Tensor] = None,
             noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Mean squared error of the network prediction (the clean target or the noise)."""
        if t is None:
            t = torch.randint(0, self.timesteps, (x0.shape[0],), device=x0.device)
        if noise is None:
            noise = torch.randn_like(x0)
        output = self.model(self.add_noise(x0, t, noise), cond, t)
        return F.mse_loss(output, x0 if self.prediction == 'x0' else noise)

    def predict_x0_and_noise(self, x: torch.Tensor, cond: torch.Tensor, step: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns the clean target and the noise predicted from the noisy target x at a diffusion step."""
        t = torch.full((x.shape[0],), step, device=x.device, dtype=torch.long)
        output = self.model(x, cond, t)
        alpha_bar = self.alphas_bar[step]
        if self.prediction == 'x0':
            x0 = output
            eps = (x - torch.sqrt(alpha_bar) * x0) / torch.sqrt(1 - alpha_bar)
        else:
            eps = output
            x0 = (x - torch.sqrt(1 - alpha_bar) * eps) / torch.sqrt(alpha_bar)
        return x0, eps

    @torch.no_grad()
    def sample(self, cond: torch.Tensor, sampling_steps: Optional[int] = None,
               generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """Generates a target for every conditioning image.

        Parameters
        ----------
        cond : torch.Tensor
            Conditioning images [batch, cond_channels, height, width]
        sampling_steps : int, optional
            By default all diffusion steps are used (DDPM sampling). With fewer
            steps the deterministic DDIM sampler is used, which is faster.
        generator : torch.Generator, optional
            Random generator (on the CPU) for reproducible samples
        """
        device = cond.device
        shape = (cond.shape[0], self.model.out_channels, cond.shape[2], cond.shape[3])

        def randn():
            return torch.randn(shape, generator=generator).to(device)

        x = randn()
        if sampling_steps is None or sampling_steps >= self.timesteps:
            for step in reversed(range(self.timesteps)):
                x0, _ = self.predict_x0_and_noise(x, cond, step)
                if step == 0:
                    return x0
                # Mean and variance of q(x_{t-1} | x_t, x0)
                alpha, alpha_bar, beta = self.alphas[step], self.alphas_bar[step], self.betas[step]
                alpha_bar_prev = self.alphas_bar[step - 1]
                mean = (torch.sqrt(alpha_bar_prev) * beta * x0 + torch.sqrt(alpha) * (1 - alpha_bar_prev) * x) / (1 - alpha_bar)
                variance = beta * (1 - alpha_bar_prev) / (1 - alpha_bar)
                x = mean + torch.sqrt(variance) * randn()

        steps = np.unique(np.linspace(0, self.timesteps - 1, sampling_steps).round().astype(int))[::-1]
        for index, step in enumerate(steps):
            x0, eps = self.predict_x0_and_noise(x, cond, int(step))
            if index == len(steps) - 1:
                x = x0
            else:
                alpha_bar_prev = self.alphas_bar[int(steps[index + 1])]
                x = torch.sqrt(alpha_bar_prev) * x0 + torch.sqrt(1 - alpha_bar_prev) * eps
        return x


# -------------------------------------------------
# Training and inference
# -------------------------------------------------

def get_path(mode: str, model_name: str, model_dir: str) -> str:
    """Path of a saved diffusion model, without extension."""
    return os.path.join(model_dir, f"{model_name}_{mode.lower().replace(':', '_')}_diffusion")


def create_model(cond_channels: int, out_channels: int, base_channels: int = 48,
                 channel_mults: Tuple[int, ...] = (1, 2, 4), timesteps: int = 400,
                 prediction: str = 'x0') -> GaussianDiffusion:
    """Creates a diffusion model with a new network."""
    network = ConditionalUNet(cond_channels, out_channels, base_channels, channel_mults)
    return GaussianDiffusion(network, timesteps=timesteps, prediction=prediction)


def _config(diffusion: GaussianDiffusion) -> Dict:
    network = diffusion.model
    return {
        'cond_channels': network.cond_channels,
        'out_channels': network.out_channels,
        'base_channels': network.base_channels,
        'channel_mults': list(network.channel_mults),
        'timesteps': diffusion.timesteps,
        'prediction': diffusion.prediction,
    }


def _save(path: str, diffusion: GaussianDiffusion, history: Dict[str, List], optimizer=None):
    checkpoint = {'model': diffusion.state_dict(), 'config': _config(diffusion), 'history': history}
    if optimizer is not None:
        checkpoint['optimizer'] = optimizer.state_dict()
    torch.save(checkpoint, path)


def load_model(mode: Optional[str] = None, model_name: str = 'deepssfp', model_dir: str = 'saved_models',
               path: Optional[str] = None, device: Optional[str] = None) -> Tuple[GaussianDiffusion, Dict[str, List]]:
    """Loads a trained diffusion model (the best model of a training run).

    Give either the mode, model_name and model_dir used for training, or the
    path of a checkpoint file.

    Returns
    -------
    diffusion : GaussianDiffusion
        Loaded model, ready for predict
    history : dict
        Training history
    """
    if path is None:
        path = f"{get_path(mode, model_name, model_dir)}.pt"
    if not os.path.exists(path):
        raise FileNotFoundError(f"No saved diffusion model found at {path}")

    device = get_device(device)
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    diffusion = create_model(**checkpoint['config'])
    diffusion.load_state_dict(checkpoint['model'])
    return diffusion.to(device).eval(), checkpoint['history']


@torch.no_grad()
def _validation_loss(diffusion: GaussianDiffusion, x_val: torch.Tensor, y_val: torch.Tensor,
                     batch_size: int, device: torch.device) -> float:
    """Training loss on the validation data.

    The diffusion steps and the noise are the same every time, so that the
    loss can be compared between epochs.
    """
    diffusion.eval()
    count = x_val.shape[0]
    generator = torch.Generator().manual_seed(0)
    steps = torch.linspace(0, diffusion.timesteps - 1, count).round().long()
    total = 0.0
    for start in range(0, count, batch_size):
        cond = x_val[start:start + batch_size].to(device)
        x0 = y_val[start:start + batch_size].to(device)
        t = steps[start:start + batch_size].to(device)
        noise = torch.randn(x0.shape, generator=generator).to(device)
        total += float(diffusion.loss(cond, x0, t, noise)) * cond.shape[0]
    return total / count


def train(
    dataset,
    model_name: str = 'deepssfp',
    model_dir: str = 'saved_models',
    epochs: int = 200,
    batch_size: int = 8,
    lr: float = 2e-4,
    timesteps: int = 400,
    base_channels: int = 48,
    channel_mults: Tuple[int, ...] = (1, 2, 4),
    prediction: str = 'x0',
    patience: Optional[int] = None,
    continue_training: bool = False,
    seed: Optional[int] = None,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Tuple[GaussianDiffusion, Dict[str, List]]:
    """Train a conditional diffusion model on a deepssfp Dataset.

    The model generates the (scaled) output of the dataset from noise,
    conditioned on the (scaled) input of the dataset. The validation data of
    the dataset is used to select the best model and for early stopping. The
    test data is not used.

    Parameters
    ----------
    dataset : deepssfp.Dataset
        Dataset with x_train, y_train and x_val, y_val of shape
        [slices, height, width, channels]
    model_name : str
        Base name for the model (will be combined with the dataset mode)
    model_dir : str
        Directory to save the model
    epochs : int
        Number of passes over the training data
    batch_size : int
        Batch size for training
    lr : float
        Learning rate
    timesteps : int
        Number of diffusion steps
    base_channels : int
        Number of features of the first level of the network
    channel_mults : tuple
        Feature multiplier of every level of the network
    prediction : str
        'x0' (the network predicts the clean target) or 'eps' (the noise)
    patience : int, optional
        Stop when the validation loss has not improved for this number of
        epochs. By default training runs for all epochs.
    continue_training : bool
        If True, continue from the last saved state of this model when available
    seed : int, optional
        Seed for the network weights and the training noise
    device : str, optional
        'cuda', 'mps' or 'cpu'. By default the best available device.
    verbose : bool
        Print the losses of every epoch

    Returns
    -------
    diffusion : GaussianDiffusion
        Trained model with the weights of the best epoch
    history : dict
        Training history with 'loss' and 'val_loss' per epoch
    """
    os.makedirs(model_dir, exist_ok=True)
    path = get_path(dataset.mode, model_name, model_dir)
    best_path = f"{path}.pt"
    last_path = f"{path}_last.pt"
    device = get_device(device)

    if seed is not None:
        torch.manual_seed(seed)

    x_train, y_train = to_tensor(dataset.x_train), to_tensor(dataset.y_train)
    x_val = getattr(dataset, 'x_val', None)
    has_validation = x_val is not None and len(x_val) > 0
    if has_validation:
        x_val, y_val = to_tensor(dataset.x_val), to_tensor(dataset.y_val)
    monitor = 'val_loss' if has_validation else 'loss'

    diffusion = create_model(x_train.shape[1], y_train.shape[1], base_channels, channel_mults, timesteps, prediction).to(device)
    optimizer = torch.optim.AdamW(diffusion.parameters(), lr=lr, weight_decay=1e-4)
    history = {'loss': [], 'val_loss': []}

    if continue_training and os.path.exists(last_path):
        checkpoint = torch.load(last_path, map_location=device, weights_only=True)
        diffusion.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        history = checkpoint['history']
        if verbose:
            print(f"Continuing training from epoch {len(history['loss'])}: {last_path}")

    if verbose:
        parameters = sum(p.numel() for p in diffusion.parameters())
        print(f"Diffusion model: {parameters / 1e6:.1f} M parameters, {timesteps} steps, predicts {prediction}, device: {device}")
        print(f"Training data: {tuple(x_train.shape)} | {tuple(y_train.shape)}")
        if has_validation:
            print(f"Validation data: {tuple(x_val.shape)} | {tuple(y_val.shape)}")
        print(f"Model will be saved to: {best_path}")

    best = min(history[monitor]) if history[monitor] else float('inf')
    best_epoch = int(np.argmin(history[monitor])) if history[monitor] else -1
    count = x_train.shape[0]
    start_time = time.time()

    try:
        for epoch in range(len(history['loss']), epochs):
            # Checked before the epoch, so a run that already stopped early does not train further when continued
            if patience is not None and best_epoch >= 0 and epoch - 1 - best_epoch >= patience:
                if verbose:
                    print(f"Early stopping: no improvement for {patience} epochs")
                break

            diffusion.train()
            order = torch.randperm(count)
            total = 0.0
            for start in range(0, count, batch_size):
                indices = order[start:start + batch_size]
                cond, x0 = x_train[indices].to(device), y_train[indices].to(device)
                loss = diffusion.loss(cond, x0)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(diffusion.parameters(), 1.0)
                optimizer.step()
                total += float(loss.detach()) * len(indices)

            history['loss'].append(total / count)
            if has_validation:
                history['val_loss'].append(_validation_loss(diffusion, x_val, y_val, batch_size, device))

            improved = history[monitor][-1] < best
            if improved:
                best, best_epoch = history[monitor][-1], epoch
                _save(best_path, diffusion, history)
            _save(last_path, diffusion, history, optimizer)

            if verbose:
                status = f"Epoch {epoch + 1}/{epochs} - loss: {history['loss'][-1]:.4f}"
                if has_validation:
                    status += f" - val_loss: {history['val_loss'][-1]:.4f}"
                print(status + (" *" if improved else ""))
    except KeyboardInterrupt:
        print("Training interrupted.")

    if verbose:
        print(f"Time elapsed: {time.time() - start_time:.1f} seconds. Best epoch: {best_epoch + 1}")

    # Use the best model, not the model of the last epoch
    if os.path.exists(best_path):
        diffusion, _ = load_model(path=best_path, device=str(device))
    return diffusion.eval(), history


@torch.no_grad()
def predict(
    diffusion: GaussianDiffusion,
    input_data: np.ndarray,
    batch_size: int = 8,
    sampling_steps: Optional[int] = None,
    num_averages: int = 1,
    seed: Optional[int] = 0,
    verbose: bool = False,
) -> np.ndarray:
    """Make predictions with a trained diffusion model.

    Parameters
    ----------
    diffusion : GaussianDiffusion
        Trained model
    input_data : np.ndarray
        Scaled input data [slices, height, width, channels], for example ds.x_test
    batch_size : int
        Batch size for prediction
    sampling_steps : int, optional
        Number of sampling steps. By default all diffusion steps are used.
    num_averages : int
        Number of samples to average for every slice. A single sample has
        random detail; the average of several samples has a lower error.
    seed : int, optional
        Seed for the sampling noise. With a seed the predictions are reproducible.

    Returns
    -------
    np.ndarray
        Scaled predictions [slices, height, width, channels], like deepssfp.predict
    """
    diffusion.eval()
    device = next(diffusion.parameters()).device
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    cond_all = to_tensor(input_data)

    outputs = []
    for start in range(0, cond_all.shape[0], batch_size):
        cond = cond_all[start:start + batch_size].to(device)
        result = torch.zeros((cond.shape[0], diffusion.model.out_channels, cond.shape[2], cond.shape[3]), device=device)
        for _ in range(num_averages):
            result += diffusion.sample(cond, sampling_steps=sampling_steps, generator=generator)
        outputs.append((result / num_averages).cpu())
        if verbose:
            print(f"Predicted {min(start + batch_size, cond_all.shape[0])}/{cond_all.shape[0]} slices")

    return to_numpy(torch.cat(outputs, dim=0))
