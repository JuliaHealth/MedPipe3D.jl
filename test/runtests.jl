ENV["MEDPIPE_USE_GPU"] = "true"

using Test
using LinearAlgebra
using JLD2
# dependencies.jl first: it loads Wandb (PythonCall) before MedImages (PyCall)
include("../src/dependencies.jl")
using MedImages
include("../src/device.jl")
include("../src/utils/model_utils.jl")
include("../src/Configuration/configuration.jl")
include("../src/utils/img_utils.jl")
include("../src/utils/parsing_utils.jl")
include("../src/utils/io_utils.jl")
include("../src/Data_loading_to_HDF5_with_pre-processing/batch_main.jl")
include("../src/batch_loader.jl")
include("../src/Train_Validation_Test/validation.jl")
include("../src/Train_Validation_Test/test.jl")
include("../src/Train_Validation_Test/train.jl")
include("../src/Train_Validation_Test/get_loss_function.jl")
include("../src/Train_Validation_Test/get_optimiser.jl")
include("../src/Train_Validation_Test/model.jl")
include("../src/Train_Validation_Test/splits.jl")
include("../src/Train_Validation_Test/main_loop.jl")
include("../src/Post-processing/post-processing.jl")
include("../src/Morphology_operations/dilation.jl")
include("../src/Morphology_operations/erosion.jl")
include("../src/Augmentations/augmentation.jl")
include("../src/Augmentations/apply.jl")
include("../src/Batching_channeling/batching_channeling.jl")



# Loads Metal.jl on Apple Silicon or CUDA.jl next to an NVIDIA driver; at top
# level so that the packages are callable inside the testsets.
include("backend_tests/gpu_backends.jl")

@testset "MedPipe3D Tests" begin

    # include("test_dataset_to_hdf5.jl")
    # include("test_hdf5_to_nifti.jl")
    # include("test_training.jl")
    include("utils/test_parsing_utils.jl")
    include("utils/test_img_utils.jl")
    include("utils/test_io_utils.jl")
    include("utils/test_model_utils.jl")
    include("utils/test_batching_channeling.jl")
    include("utils/test_training_utils.jl")
    include("utils/test_postprocessing_utils.jl")
    include("backend_tests/test_backend_parity.jl")
    include("test_config.jl")
    include("test_pipeline_synthetic.jl")
end
