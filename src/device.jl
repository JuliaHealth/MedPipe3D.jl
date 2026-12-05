# Device selection shared by data loading, training, augmentation and
# post-processing. MedPipe3D loads no GPU package itself. Load one before
# asking for a GPU:
#
#     using LuxCUDA   # NVIDIA (loads CUDA and cuDNN)
#     using Metal     # Apple Silicon
#
# MLDataDevices reports which of them is loaded and functional, and its device
# objects move arrays and parameter trees.

const GPU_DEVICE_TYPES = (MLDataDevices.CUDADevice, MLDataDevices.MetalDevice)

"""
    functional_gpu_device()

The MLDataDevices device of the first loaded and functional GPU package (CUDA,
then Metal), or `nothing` when there is none.
"""
function functional_gpu_device()
    for D in GPU_DEVICE_TYPES
        MLDataDevices.functional(D) && return D()
    end
    return nothing
end

"""
    select_device(use_gpu::Bool)

The device to compute on. With `use_gpu == true` this is the functional GPU
device; when no GPU package is loaded and functional it warns once and returns
the CPU device, so a config written for a GPU machine still runs.
"""
function select_device(use_gpu::Bool)
    use_gpu || return MLDataDevices.CPUDevice()
    dev = functional_gpu_device()
    if dev === nothing
        @warn "A GPU was requested but no functional GPU package is loaded; computing on the CPU. Load LuxCUDA (NVIDIA) or Metal (Apple Silicon) before MedPipe3D's GPU paths." maxlog = 1
        return MLDataDevices.CPUDevice()
    end
    return dev
end

"""
    processing_device(processing_unit::AbstractString)

Map the config value `"CPU"` or `"GPU"` to a device. `"AMD"` is accepted for
old configs and computes on the CPU, as it did before.
"""
function processing_device(processing_unit::AbstractString)
    if processing_unit == "GPU"
        return select_device(true)
    elseif processing_unit == "CPU" || processing_unit == "AMD"
        return MLDataDevices.CPUDevice()
    else
        error("Invalid processing unit \"$processing_unit\". Choose \"CPU\" or \"GPU\".")
    end
end
