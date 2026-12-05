# test/runtests.jl
# Every file below runs on the CPU with synthetic data written to a temporary
# directory. Nothing is downloaded.
#
# A GPU package is used when it is in the environment and functional (see
# backend_tests/gpu_backends.jl); MEDPIPE3D_TEST_BACKENDS=none turns that off.
#
# Not included, because they need the Task02_Heart download or a CUDA device:
# test_dataset_to_hdf5.jl, test_hdf5_to_nifti.jl, test_training.jl and
# test_integration.jl.

include("setup.jl")

# Training epochs and the Dice the predicted masks must exceed in test_end_to_end.jl.
# Measured with these settings: a Dice of 1.0 on both test patients.
const E2E_EPOCHS = 20
const E2E_MIN_DICE = 0.8

@testset "MedPipe3D" begin
    include("test_package.jl")

    # units
    include("utils/test_parsing_utils.jl")
    include("utils/test_img_utils.jl")
    include("utils/test_io_utils.jl")
    include("utils/test_model_utils.jl")
    include("utils/test_batching_channeling.jl")
    include("utils/test_training_utils.jl")
    include("utils/test_postprocessing_utils.jl")
    include("test_config.jl")                 # defines with_stdin, which test_known_issues.jl uses
    include("test_augmentations.jl")
    include("test_losses_metrics.jl")
    include("test_splits.jl")
    include("test_batch_loader.jl")
    include("backend_tests/test_backend_parity.jl")

    # NIfTI -> HDF5 and back
    include("batch.jl")
    include("test_spatial_metadata.jl")

    # training and inference
    include("test_pipeline_synthetic.jl")
    include("test_training_synthetic.jl")
    include("test_inference.jl")
    include("test_end_to_end.jl")

    include("test_known_issues.jl")
end
