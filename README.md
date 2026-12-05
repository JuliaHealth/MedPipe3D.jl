# MedPipe3D.jl

[![CI](https://github.com/JuliaHealth/MedPipe3D.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/JuliaHealth/MedPipe3D.jl/actions/workflows/CI.yml)
[![Documentation](https://img.shields.io/badge/docs-dev-blue.svg)](https://juliahealth.org/MedPipe3D.jl/dev/)

MedPipe3D trains 3D segmentation models on medical images. It reads NIfTI
volumes with [MedImages.jl](https://github.com/JuliaHealth/MedImages.jl),
stores them with their spacing, origin and direction in one HDF5 file, trains
a [Lux.jl](https://lux.csail.mit.edu) network on that file, and writes
predictions back as images with the same spatial metadata. Its two entry
points are `batch_main`, which builds the HDF5 dataset, and `main_loop`, which
trains on it. It runs on the CPU; [GPU backends](#gpu-backends) lists the
operations that also run on Apple Metal and says how a CUDA device is selected.

## Setup

MedPipe3D needs MedImages.jl from its `main` branch and one Python
interpreter with `SimpleITK`, `numpy` and `wandb`. The compat entry in
`Project.toml` admits Julia 1.10 and later 1.x releases. CI runs the tests on
Julia 1.11 with MedImages 2.0.1 from `main`; Julia 1.10, Julia 1.12 and the
MedImages 0.1.0 of the General registry are untested.

Set up Python first. MedImages.jl calls Python through PyCall and Wandb.jl
calls it through PythonCall, and both have to use that interpreter. MedPipe3D
loads Wandb.jl and does not log to it, so no Weights & Biases account is
needed.

```bash
pip install SimpleITK numpy wandb
export PYTHON=$(which python)                 # read by PyCall when it is built
export JULIA_CONDAPKG_BACKEND=Null            # PythonCall: do not create a Conda environment
export JULIA_PYTHONCALL_EXE=$(which python)   # PythonCall: use this interpreter
```

Then add the packages. If PyCall was built earlier with another interpreter,
run `Pkg.build("PyCall")` afterwards:

```julia
using Pkg
Pkg.add(url = "https://github.com/JuliaHealth/MedImages.jl")
Pkg.add(url = "https://github.com/JuliaHealth/MedPipe3D.jl")
```

Load MedPipe3D before MedImages, so that PythonCall starts before PyCall. In
the other order the process can end with a segmentation fault:

```julia
using MedPipe3D
using MedImages
```

## Example config

The config is one JSON file. `batch_main` reads the keys that describe the
files and the preprocessing; `main_loop` reads the keys that describe the
split, the model and the training. This `config.json` drives both:

```json
{
    "data": {
        "batch_size": 2,
        "has_mask": true,
        "channel_size_imgs": 1,
        "channel_size_masks": 1,
        "resample_to_target": false,
        "resampling": {"strategy": "none", "target_spacing": null, "target_size": "avg"},
        "normalisation": {"standardize": false, "normalize": false}
    },
    "augmentation": {"processing_unit": "CPU", "order": [], "augmentations": []},
    "learning": {
        "split": {"json_path": null},
        "class_json_path": null,
        "test_train_validation": [0.6, 0.2, 0.2],
        "shuffle": false,
        "patch_size": [16, 16, 16],
        "metric": "dice"
    },
    "model": {
        "optimizer_name": "AdaGrad",
        "loss_function_name": "dice",
        "num_epochs": 20,
        "save_path": "model"
    }
}
```

`test_train_validation` holds the shares of training, validation and test
data, in that order. `main_loop` does not apply the entries of `augmentation`;
`MedPipe3D.apply_augmentations` does, on a batch you pass to it. A file
written by `MedPipe3D.create_config` uses other names for some keys and needs
the conversion shown in `docs/src/howto/write_a_config.md`. The documentation
lists
[every key with its type and default](https://juliahealth.org/MedPipe3D.jl/dev/reference/config).

## A training run

This script writes ten synthetic patients as NIfTI files, builds the HDF5
dataset and trains for 20 epochs on the CPU. It needs the `config.json` above
in the working directory and JSON.jl in the environment (`Pkg.add("JSON")`),
and no download.

```julia
using MedPipe3D            # before MedImages
using MedImages, JSON, Random

# ten synthetic patients: noise with one bright box, and the box as the mask
rng = Xoshiro(2026)
for p in 1:10
    lo = rand(rng, 3:5, 3)
    hi = lo .+ rand(rng, 5:7, 3)
    mask = zeros(Float32, 16, 16, 16)
    mask[lo[1]:hi[1], lo[2]:hi[2], lo[3]:hi[3]] .= 1
    image = mask .+ 0.1f0 .* randn(rng, Float32, 16, 16, 16)
    for (folder, voxels) in (("Images", image), ("Masks", mask))
        dir = mkpath(joinpath("patients", "patient_" * lpad(p, 2, '0'), folder))
        volume = MedPipe3D.medimage_from_array(voxels; spacing = (0.75, 1.25, 2.5))
        create_nii_from_medimage(volume, joinpath(dir, "scan.nii.gz"))
    end
end

h5_path = batch_main("patients", "dataset.h5", "config.json")    # NIfTI files -> HDF5 dataset
tstate = main_loop(h5_path, "config.json", 42)                   # train; 42 seeds the random numbers
checkpoint = MedPipe3D.save_model(tstate, JSON.parsefile("config.json"))
```

`batch_main` and `main_loop` print a line for every file, batch and
validation patient. The run took 91 s on an Apple M5 Pro, loading and
compiling included, and these are three of its lines:

```
Epoch 1, Validation Metric: (0.5946748331189156, 0.40532517f0)
Epoch 20, Validation Metric: (0.9723823666572571, 0.027617633f0)
Saving model state to model.jld2
```

The pair after `Validation Metric` is the Dice score averaged over the two
validation patients and the two classes (background and box), and the mean
validation loss. `main_loop` returns a `Lux.Training.TrainState`;
`tstate.step` is 60 after 20 epochs of 3 batches (6 training patients in
batches of 2). `save_model` writes it to `model.jld2`, and with JLD2.jl in the
environment `JLD2.load("model.jld2", "tstate")` reads it back.

The [tutorial](https://juliahealth.org/MedPipe3D.jl/dev/tutorials/first_segmentation)
continues from here: it predicts the two test patients, scores the masks and
writes one of them as a NIfTI file with the spacing and origin of its patient.

## Documentation

The documentation is at <https://juliahealth.org/MedPipe3D.jl/dev/>. Its
sources are in `docs/`:

- a tutorial that runs the pipeline on synthetic data,
- a worked example that takes one synthetic dataset through MedImages,
  MedPipe3D, MedEval3D and MedEye3d and prints the spatial metadata at every
  hand-off,
- how-to guides: write a config, build the HDF5 dataset, choose CPU or GPU,
  save and resume a model,
- a reference of the config keys and of the docstrings,
- an explanation of the pipeline stages, the HDF5 layout and the spatial
  metadata.

To build it locally:

```bash
julia --project=docs -e 'using Pkg; Pkg.develop([PackageSpec(path="."), PackageSpec(url="https://github.com/JuliaHealth/MedImages.jl"), PackageSpec(url="https://github.com/JuliaHealth/MedEval3D.jl")]); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

The tutorial repository <https://github.com/JuliaHealth/MedPipe3DTutorial>
was last updated in March 2024 and has not been checked against the current
code.

## GPU backends

MedPipe3D loads no GPU package itself. Load the one for your machine first, and set `"processing_unit": "GPU"` in the config:

```julia
using LuxCUDA     # NVIDIA: loads CUDA.jl and cuDNN
# or
using Metal       # Apple Silicon

using MedPipe3D
```

If the config asks for a GPU and no functional GPU package is loaded, MedPipe3D warns once and computes on the CPU.

| Operation | CPU | Apple Metal |
|---|---|---|
| `largest_connected_components` | yes | yes, identical to the CPU |
| `dilate!`, `erode!` | yes | yes, identical to the CPU |
| `augment_gaussian_blur` (`"2D"`, `"3D"`) | yes | yes, within `1e-5` relative (the GPU accumulates in `Float32`) |
| `elastic_deformation3d`, nearest and linear | yes | yes, nearest identical, linear within `1e-3` |
| `elastic_deformation3d`, `:B_spline_en` | yes | no, it uses Interpolations.jl on the CPU |
| `evaluate_metric` (`"dice"`, `"accuracy"`) | yes | yes, within `1e-5` |
| `dice_loss`, `evaluate_validation` | yes | yes, within `1e-5` |
| Model inference (`infer_model`), patch inference (`evaluate_patches`) | yes | yes, LuxLib uses its slow convolution fallback |
| Model training | yes | no, NNlib's convolution gradient indexes an `MtlArray` element by element and stops |
| Brightness, contrast, gamma, noise, mirror, scaling augmentations | yes | no, they accept `Array{Float32, 3}` only |

The Metal column was measured on an Apple M5 Pro with Metal.jl 1.11.1. The table has no CUDA column: nothing here was measured on an NVIDIA GPU. On NVIDIA hardware the same code selects CUDA through MLDataDevices; `test/backend_tests` compares it with the CPU when `nvidia-smi` is on the path.

Metal has no 64-bit floats. Arrays moved to Metal become `Float32`; spacing, origin and direction stay `Float64` on the CPU.

## Tests

From a clone, with the Python variables of [Setup](#setup) set, take MedImages
from its `main` branch once, then run one of the two test commands:

```bash
julia --project -e 'using Pkg; Pkg.develop(url="https://github.com/JuliaHealth/MedImages.jl")'
julia --project -e 'using Pkg; Pkg.test()'                      # CPU
julia --project -e 'using Pkg; Pkg.add("Metal"); Pkg.test()'    # CPU and Metal
```

The suite runs on synthetic data written to a temporary directory and
downloads nothing.

The GPU package has to be in the environment before the tests start. `MEDPIPE3D_TEST_BACKENDS` selects the GPU tests: `auto` (default: Metal on Apple Silicon, CUDA when `nvidia-smi` is on the path), `none`, `metal` or `cuda`. A selected package that is not installed, or whose `functional()` is false, is skipped with a log message.

With `MEDPIPE3D_TEST_BACKENDS=none` the suite passes 1594 tests and took
8 min 15 s on an Apple M5 Pro. With Metal.jl 1.11.1 added it passes 1640.

| File | Covers |
|---|---|
| `test/test_end_to_end.jl` | NIfTI files, `batch_main`, `main_loop`, a saved and reloaded model, a predicted mask written back as NIfTI and compared with the ground truth |
| `test/test_spatial_metadata.jl` | spacing, origin and direction from the NIfTI source through the HDF5 attributes to the exported NIfTI files and the saved prediction |
| `test/test_training_synthetic.jl` | seeds, epochs, custom loss, early stopping, cross-validation, `save_model` and resuming |
| `test/test_inference.jl` | `infer_model`, test-time augmentation, patches, `evaluate_patches` |
| `test/test_augmentations.jl`, `test/test_losses_metrics.jl`, `test/test_splits.jl` | the augmentations, the Dice loss and metrics, the split rules |
| `test/test_pipeline_synthetic.jl`, `test/backend_tests/` | the pipeline on synthetic spheres, and CPU against GPU when a GPU package is functional |
| `test/test_known_issues.jl` | 14 known defects, such as the two config schemas and the Dice of the test set; each testset states what the code does now and what one would expect |

### The test across the four packages

`test/ecosystem/runtests.jl` takes five synthetic patients through MedImages,
MedPipe3D, MedEval3D and MedEye3d. At every hand-off it compares array size,
spacing, origin and direction with values written out by hand. It opens no
window. It has its own environment, `test/ecosystem/Project.toml`, so
`Pkg.test()` does not install MedEye3d. The CI job `ecosystem` runs it.

```bash
julia --project=test/ecosystem -e 'using Pkg; Pkg.develop([
    PackageSpec(path = pwd()),
    PackageSpec(url = "https://github.com/JuliaHealth/MedImages.jl"),
    PackageSpec(url = "https://github.com/JuliaHealth/MedEval3D.jl"),
    PackageSpec(url = "https://github.com/JuliaHealth/MedEye3d.jl")]); Pkg.instantiate()'
julia --project=test/ecosystem test/ecosystem/runtests.jl
```

It passes 559 tests, and the second command took 45 s on an Apple M5 Pro with
the packages precompiled. The worked example in the documentation
(`docs/src/ecosystem.md`) walks the same path.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and the
[code of conduct](CODE_OF_CONDUCT.md). The code style is
[Blue](https://github.com/invenia/BlueStyle), configured in
`.JuliaFormatter.toml`.

## Citation

If you use MedPipe3D, please cite:

```
@Article{Mitura2021,
  author   = {Mitura, Jakub and Chrapko, Beata E.},
  journal  = {Zeszyty Naukowe WWSI},
  title    = {{3D Medical Segmentation Visualization in Julia with MedEye3d}},
  year     = {2021},
  number   = {25},
  pages    = {57--67},
  volume   = {15},
  doi      = {10.26348/znwwsi.25.57},
  keywords = {OpenGl, Computer Tomagraphy, PET/CT, medical image annotation, medical image visualization},
}
```
