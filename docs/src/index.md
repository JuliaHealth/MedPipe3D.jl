# MedPipe3D.jl

MedPipe3D trains 3D segmentation models on medical images. It reads NIfTI
volumes with [MedImages.jl](https://github.com/JuliaHealth/MedImages.jl),
stores them with their spacing, origin and direction in one HDF5 file, trains
a [Lux.jl](https://lux.csail.mit.edu) network on that file, and writes
predictions back as images that carry the same spatial metadata.

The package exports three functions:

| Function | What it does |
|:---------|:-------------|
| [`batch_main`](@ref) | reads a folder of patients, resamples and crops the volumes, writes the HDF5 dataset |
| [`main_loop`](@ref) | splits the dataset, trains the model, returns the training state |
| [`print_hdf5_contents`](@ref) | prints the groups, datasets and attributes of an HDF5 file |

Every other function on these pages is unexported. Call it as
`MedPipe3D.save_model(...)`, or import it by name:
`using MedPipe3D: save_model`.

## Installation

MedPipe3D needs Julia 1.10 or 1.11, MedImages.jl from its `main` branch, and
one Python interpreter with `SimpleITK`, `numpy` and `wandb`. CI runs the
tests on Julia 1.11.

Set up Python first. MedImages calls Python through PyCall and Wandb.jl calls
it through PythonCall, and both have to use that interpreter. MedPipe3D loads
Wandb.jl and does not log to it, so no Weights & Biases account is needed.

```bash
pip install SimpleITK numpy wandb
export PYTHON=$(which python)                 # read by PyCall when it is built
export JULIA_CONDAPKG_BACKEND=Null            # PythonCall: do not create a Conda environment
export JULIA_PYTHONCALL_EXE=$(which python)   # PythonCall: use this interpreter
```

Then add the packages:

```julia
using Pkg
Pkg.add(url = "https://github.com/JuliaHealth/MedImages.jl")
Pkg.add(url = "https://github.com/JuliaHealth/MedPipe3D.jl")
```

Load MedPipe3D before MedImages:

```julia
using MedPipe3D
using MedImages
```

MedPipe3D loads Wandb.jl, and with it PythonCall, before MedImages loads
PyCall. In the other order the two Python bridges can crash the process when
they share one `libpython`.

## Where to start

- [Train a toy segmentation model](tutorials/first_segmentation.md) runs the
  whole pipeline on ten synthetic volumes on the CPU.
- [Worked example: one dataset through MedImages, MedPipe3D, MedEval3D and MedEye3d](ecosystem.md)
  follows the spatial metadata of five synthetic patients through all four
  packages.
- The how-to guides cover one task each: [write a config](howto/write_a_config.md),
  [build the HDF5 dataset](howto/build_the_hdf5_dataset.md),
  [choose CPU or GPU](howto/choose_cpu_or_gpu.md) and
  [save and resume a model](howto/save_and_resume_a_model.md).
- [Config keys](reference/config.md) lists every key the code reads, with its
  type and default. [API](reference/api.md) lists the docstrings.
- [Pipeline stages and data layout](explanation/pipeline.md) describes how the
  stages connect and where the spatial metadata is kept.
