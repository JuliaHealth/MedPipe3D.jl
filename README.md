# MedPipe3D.jl: GPU accelerated medical image segmentation framework
Package that enable working on GPU accelerated medical image segmentation using Julia. The tech stack includes :


MedEye3d.jl - OpenGL based tool for viewing and annotation of 3D medical imagiing


MedEval3D.jl - CUDA accelerated package with 3D medical image segmentation algorithms


HDF5.jl - Julia interface to HDF5 file system which is proven to give higher performance than native medical imagiing formats


MONAI - Python package called in Julia using PythonCall - used for preprocessing

Tutorial can be found on https://github.com/jakubMitura14/MedPipe3DTutorial/tree/master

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

The Metal column was measured on an Apple M5 Pro with Metal.jl 1.11.1. On NVIDIA hardware the same code selects CUDA through MLDataDevices; `test/backend_tests` compares it with the CPU when `nvidia-smi` is on the path.

Metal has no 64-bit floats. Arrays moved to Metal become `Float32`; spacing, origin and direction stay `Float64` on the CPU.

### Python

MedImages.jl calls Python through PyCall and Wandb.jl calls it through PythonCall. Both must use the same interpreter, with `wandb` installed in it:

```bash
export JULIA_CONDAPKG_BACKEND=Null
export JULIA_PYTHONCALL_EXE=/path/to/python   # the interpreter PyCall was built with
```

### Tests

```bash
julia --project -e 'using Pkg; Pkg.test()'                      # CPU
julia --project -e 'using Pkg; Pkg.add("Metal"); Pkg.test()'    # CPU and Metal
```

The GPU package has to be in the environment before the tests start. `MEDPIPE3D_TEST_BACKENDS` selects the GPU tests: `auto` (default: Metal on Apple Silicon, CUDA next to an NVIDIA driver), `none`, `metal` or `cuda`. A selected package that is not installed, or whose `functional()` is false, is skipped with a log message.

`test/test_pipeline_synthetic.jl` writes ten synthetic 16³ volumes to a temporary HDF5 file and runs `main_loop`, validation, patch inference and the largest connected component on the CPU. With a functional GPU package it repeats the inference half on the GPU with the CPU-trained parameters.

Use MedImages.jl from its `main` branch (`Pkg.develop(url="https://github.com/JuliaHealth/MedImages.jl")`). Its Metal support is not in the registered 0.1.0.


If You will find usefull my work please cite it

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