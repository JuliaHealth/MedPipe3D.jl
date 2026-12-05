# Choose CPU or GPU

The config key `augmentation.processing_unit` selects the device for data
loading, training and inference: `"CPU"` or `"GPU"`. The key sits in the
`augmentation` section and applies to the whole pipeline.

```@setup device
using MedPipe3D
```

## Run on the CPU

Set the key to `"CPU"`. No GPU package is needed.

```json
"augmentation": {"processing_unit": "CPU", "order": [], "augmentations": []}
```

`MedPipe3D.processing_device` maps the config value to the device the
pipeline moves its arrays to:

```@example device
typeof(MedPipe3D.processing_device("CPU"))
```

## Run on a GPU

MedPipe3D loads no GPU package itself. Add the package for your hardware to
the environment, load it before MedPipe3D, and set the key to `"GPU"`:

```julia
using LuxCUDA     # NVIDIA: loads CUDA.jl and cuDNN
# or
using Metal       # Apple Silicon

using MedPipe3D
```

```json
"augmentation": {"processing_unit": "GPU", "order": [], "augmentations": []}
```

The [README](https://github.com/JuliaHealth/MedPipe3D.jl#gpu-backends) lists
which operations run on Metal. Training is not among them, so on Apple
Silicon set the key to `"CPU"` for `main_loop`. Nothing in that list was
measured on an NVIDIA GPU.

## Check which device a config will use

`MedPipe3D.functional_gpu_device()` returns the device of the first loaded and
working GPU package, CUDA before Metal, or `nothing`. This documentation is
built without a GPU package:

```@example device
MedPipe3D.functional_gpu_device() === nothing
```

When the config asks for a GPU and none is functional, MedPipe3D warns once
and computes on the CPU, so a config written for a GPU machine still runs:

```@example device
typeof(MedPipe3D.processing_device("GPU"))
```

`"AMD"` is accepted for configs that already use it and computes on the CPU.
Any other value is an error:

```@example device
try
    MedPipe3D.processing_device("TPU")
catch err
    println(err.msg)
end
```

## Set the device of one augmentation

The Gaussian blur takes its own `processing_unit`, with the same two values.
In a config it is one of the `params` of the entry:

```json
{"name": "Gaussian blur transform", "p_rand": 1.0,
 "params": {"sigma": 1.0, "kernel_size": 5, "shape": "3D", "processing_unit": "CPU"}}
```

In a direct call it is the last argument, after the image, sigma, shape and
kernel size:

```@example device
volume = rand(Float32, 10, 10, 10)
blurred = MedPipe3D.augment_gaussian_blur(volume, 1.0, "3D", 5, "CPU")
typeof(blurred), size(blurred)
```
