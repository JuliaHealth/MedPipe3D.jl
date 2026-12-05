# test/setup.jl
# Loads MedPipe3D the way a user does and prepares what every test file needs.
# runtests.jl includes it once. To run one file on its own:
#
#     julia --project -e 'include("test/setup.jl"); include("test/test_splits.jl")'

using Test

# MedPipe3D first: it loads Wandb (PythonCall) before MedImages (PyCall). The
# other order segfaults when both use one libpython.
using MedPipe3D

# MedPipe3D exports three names. The tests call the unexported functions without
# a prefix, so every name the module defines is imported here. The import comes
# before `using MedImages`: MedPipe3D has its own `pad_mi`, `crop_mi` and
# `resample_to_spacing`, and inside the package those shadow the MedImages
# functions of the same name. An explicit import gives the tests the same view.
for name in names(MedPipe3D; all = true)
    s = string(name)
    (startswith(s, '#') || name in (:eval, :include, :MedPipe3D)) && continue
    @eval import MedPipe3D: $name
end

using MedImages
using HDF5, JSON, JLD2
using Lux, Optimisers, MLDataDevices, KernelAbstractions, ADTypes
using Random, Statistics, LinearAlgebra, Dates

include("fixtures.jl")

# Loads Metal.jl on Apple Silicon or CUDA.jl next to an NVIDIA driver when the
# package is in the environment. At top level, so that the packages are callable
# inside the testsets.
include("backend_tests/gpu_backends.jl")
