# API

MedPipe3D exports [`batch_main`](@ref), [`main_loop`](@ref) and
[`print_hdf5_contents`](@ref). Every other name on this page is unexported:
call it as `MedPipe3D.name`, or import it with `using MedPipe3D: name`.

The docstrings are grouped by the source file that defines them.

## Configuration

```@autodocs
Modules = [MedPipe3D]
Pages = ["configuration.jl", "parsing_utils.jl"]
```

## Building the HDF5 dataset

```@autodocs
Modules = [MedPipe3D]
Pages = ["batch_main.jl", "img_utils.jl"]
```

## Reading and writing HDF5 and NIfTI files

```@autodocs
Modules = [MedPipe3D]
Pages = ["io_utils.jl", "debug_utils.jl"]
```

## Batches and patches

```@autodocs
Modules = [MedPipe3D]
Pages = ["batch_loader.jl", "batching_channeling.jl"]
```

## Splits

```@autodocs
Modules = [MedPipe3D]
Pages = ["splits.jl"]
```

## Model, loss and optimiser

```@autodocs
Modules = [MedPipe3D]
Pages = ["model.jl", "get_loss_function.jl", "get_optimiser.jl", "model_utils.jl"]
```

## Training and validation

```@autodocs
Modules = [MedPipe3D]
Pages = ["main_loop.jl", "train.jl", "validation.jl"]
```

## Test-set evaluation

```@autodocs
Modules = [MedPipe3D]
Pages = ["test.jl"]
```

## Post-processing and morphology

```@autodocs
Modules = [MedPipe3D]
Pages = ["post-processing.jl", "dilation.jl", "erosion.jl"]
```

## Augmentations

```@autodocs
Modules = [MedPipe3D]
Pages = ["augmentation.jl", "apply.jl", "Utils.jl"]
```

## Devices

```@autodocs
Modules = [MedPipe3D]
Pages = ["device.jl"]
```
