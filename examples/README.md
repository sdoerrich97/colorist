# Examples

Four notebooks, in the order worth reading them. All are committed **with their outputs**, so
you can see what Colorist does without running anything.

| Notebook | What it shows |
|---|---|
| [`01_quickstart.ipynb`](01_quickstart.ipynb) | The core operation, and a measurement proving the anatomy survives it |
| [`02_color_spaces_and_matching.ipynb`](02_color_spaces_and_matching.ipynb) | The two knobs the API exposes, thirteen colour spaces and three matching algorithms, compared side by side |
| [`03_dataloader_integration.ipynb`](03_dataloader_integration.ipynb) | Colorist as a training-time augmentation, the way the paper uses it |
| [`04_pretrained_classifiers.ipynb`](04_pretrained_classifiers.ipynb) | Loading a published DenseNet121 from the Hub, and why one seed is not enough |

The fourth downloads a published checkpoint, so it needs the optional weights extra:

```bash
pip install "colorist-aug[weights]"
```

## Running them

```bash
pip install "colorist-aug[examples]"
jupyter lab examples/
```

Or re-execute them headlessly:

```bash
cd examples
jupyter nbconvert --to notebook --execute --inplace 01_quickstart.ipynb
```

## Sample data

Every example needs a content image and a style image. `_sample_data.py` resolves them in three
steps, so the notebooks run whether or not you have the data:

1. A local MedMNIST `.npz`, if you have one. Point at it with `MEDMNIST_ROOT`.
2. The `medmnist` package, which downloads on first use (`pip install medmnist`).
3. Synthetic stand-ins, so a notebook still executes offline. Clearly not medical images, and
   only a fallback.

Only PathMNIST (colorectal histology) and BloodMNIST (peripheral blood smears) are used, both
redistributed under CC BY 4.0. Attribution is in `_sample_data.py`.

## A note on the "structure" score

Notebooks 1 and 2 report a structure score: the per-channel correlation between input and
output. It has to be computed **per channel**, because the transform is affine within each
channel with a *different* scale and offset per channel. Correlating the three jointly would
fold in the deliberate shift of their relative levels and understate how well the layout is
preserved.

Notebook 1 shows the score is exactly `1.00000` before clipping, in every image and channel.
Clipping at the `[0, 1]` boundary is the only thing that pulls it below, and it costs intensity
detail in the extremes rather than moving structure.

## Environment

The notebooks were executed against the versions `pyproject.toml` declares: Python 3.11,
NumPy 2.2, torch 2.9, torchvision 0.24. A torch built for NumPy 2.x paired with NumPy 1.x
raises `TypeError: expected np.ndarray (got numpy.ndarray)` from `torch.from_numpy`, which
affects the `ehm` matching method and torchvision's `v2.ToImage`. If you hit that, your
environment has a mismatched pairing rather than a broken install.
