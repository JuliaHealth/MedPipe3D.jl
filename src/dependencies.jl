# Wandb loads PythonCall and MedImages loads PyCall. When both use the same
# libpython, PythonCall has to initialise it first: with PyCall first,
# PythonCall 0.9 segfaults in its __init__ (seen with Python 3.14 on macOS).
using Wandb
using MedImages
using HDF5
using JSON
using Statistics
using Zygote
using CUDA
using KernelAbstractions
using Lux, LuxCUDA
using Random, Optimisers
using ADTypes
using ComputerVisionMetrics
using MLDataDevices
# CUDA.allowscalar(true)
