# DeepSSFP 

DeepSSFP is library for medical imaging using SSFP. This library contains code implementations for a variety of deep learning techniques for accelerated bSSFP MRI imaging. These techiques are as follows:

1. Deep Learning for bSSFP Banding Reduction
2. Synthetic Banding for bSSFP Data Augmentation
3. Deep Learning Super-FOV for Accelerated bSSFP Banding Reduction

## Notebooks

Jupyter notebooks for examples of how to use the DeepSSFP library.

1. Deep Learning bSSFP Banding Reduction ([notebook](notebooks/deepssfp_bandremoval2_experiment_v0.ipynb))
2. Synthetic Banding for bSSFP Data Augmentation ([notebook](notebooks/deepssfp_syntheticbanding_experiment_v0.ipynb))
3. Super-FOV for Accelerated bSSFP Banding Reduction ([notebook](notebooks/deepssfp_superfov_experiment_v0.ipynb))

## Development

This project requires python 3.10+ and has the following dependancies: 
numpy, scipy, matplotlib, scikit-image, tensorflow, pymapvbvd, pydicom, tqdm, mssfp, pandas, seaborn and jupyterlab. The diffusion model (`deepssfp.diffusion`) also needs torch.

To setup a python enviroment with conda:

1. Create a new conda environment from scatch 
> ```
> conda create -n deepssfp python=3.12
> conda activate deepssfp
> ```
> Then install packages with pip:
> ```
> pip install -r requirements.txt
> ```

2. On an Apple Silicon Mac, install the Mac requirements instead, so that TensorFlow trains on the GPU (Metal):
> ```
> conda create -n deepssfp python=3.12
> conda activate deepssfp
> pip install -r requirements-mac.txt
> ```
> `deepssfp.train` logs the device it uses. The U-Net trains about 18 times faster on the GPU than on the CPU (128x128 images, M-series Mac). The diffusion model (PyTorch) uses the GPU on its own.

Saved models are written to `saved_models/` by default. Set the `DEEPSSFP_MODEL_DIR` environment variable, or pass `model_dir`, to use another directory.

### Training, validation and test data

`deepssfp.Dataset` splits the data, in order, into training, validation and test data (70% / 10% / 20% by default, set with `ratio` and `val_ratio`). The validation data is used to select the best model, for early stopping and for the learning rate schedule. The test data is only used after training, so report metrics on the test data.

For data with several slices per subject, pass `group_size` (slices per volume) or `groups` (one subject label per slice), so that a subject is never in both training and test data:

```
ds = deepssfp.Dataset(mode, input_data=data, group_size=80)
```

### Diffusion model

`deepssfp.diffusion` is a conditional diffusion model (DDPM, PyTorch) that uses the same `Dataset`, split and scaling as the U-Net models:

```
from deepssfp import diffusion
model, history = diffusion.train(ds, model_name='phantom', epochs=300)
pred, target = deepssfp.analysis.run_inference_on_test_dataset(ds, model, predict=diffusion.predict)
```

See the [diffusion experiment notebook](notebooks/experiments/diffusion_e0_phantom.ipynb) for a comparison with the U-Net.

### Tests

```
pip install pytest
pytest tests
```

## Features

Implementations variety of deep learning techniques SSFP Band Removal is incomed in this library. 

### Deep Learning for bSSFP Banding Reduction

Four phased cycled SSFP images were taken with a 3D MRI Scanner of a phantom, and the Ellpitical Singal Model was used to generate an image with the bands removed as shown:

![Ellpitical Singal Model Results](legacy/assets/elliptical-model-results.png)

A deep learning model using the unet architecture was created to remove the banding artifacts. As input to the model, 2 phase cycled images were taken with the image generated from the Ellpitical Singal Model used as truth data. This deep learning model was implemented in tensorflow and trained for 10000 epochs. The results are as shown: 

![Reconstruction Results](legacy/assets/unet-results-2-inputs.png)

### Synthetic Banding for bSSFP Data Augmentation
### Deep Learning Super-FOV for Accelerated bSSFP Banding Reduction



