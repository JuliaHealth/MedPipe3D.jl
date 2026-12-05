# test/test_end_to_end.jl
# The whole pipeline on the CPU, from files to files:
#
#   NIfTI files written by MedImages
#     -> batch_main            HDF5 dataset with spatial metadata
#     -> main_loop             trained model
#     -> save_model, JLD2.load the model from disk
#     -> fetch_and_preprocess_data, evaluate_patches, process_results_test
#                              class probabilities for a patient of the test split
#     -> threshold             binary mask
#     -> MedImage with the geometry stored in the HDF5 file -> NIfTI file
#
# The mask read back from that NIfTI file is compared with the ground truth
# read from the patient's own mask file, voxel by voxel and in world coordinates.
# This is the path a cross-package test needs: the last two arrays are what a
# metrics package takes.

# Dice of two binary volumes, computed here so that the check does not depend on the code under test.
binary_dice(a, b) = 2 * count(a .& b) / (count(a) + count(b))

@testset "end to end: NIfTI -> HDF5 -> training -> predicted mask -> NIfTI" begin
    mktempdir() do dir
        root = write_nifti_dataset(joinpath(dir, "patients"); n = 10)
        # AdaGrad, because its default learning rate (0.1) separates the box from the noise in
        # 60 steps; main_loop has no way to set the learning rate of Adam (0.001). One patch
        # covers the volume, as in training.
        cfg = pipeline_config(model__num_epochs = E2E_EPOCHS, model__save_path = joinpath(dir, "model"),
            model__optimizer_name = "AdaGrad", learning__patch_size = [16, 16, 16])
        cfgpath = write_config(dir, cfg)

        h5path = quiet(() -> batch_main(root, joinpath(dir, "dataset.h5"), cfgpath))
        @test isfile(h5path)

        tstate = quiet(() -> main_loop(h5path, cfgpath, 42))
        @test tstate.step == 3 * E2E_EPOCHS                  # 6 training patients, batch size 2

        checkpoint = quiet(() -> save_model(tstate, cfg))
        trained = JLD2.load(checkpoint)["tstate"]
        @test trained.parameters == tstate.parameters

        out = mkpath(joinpath(dir, "predictions"))
        dices = Float64[]
        h5open(h5path, "r") do h5
            groups = proc_hdf5(h5, cfg, Xoshiro(42))["test"]
            @test groups == ["patient_09", "patient_10"]     # the last 20 % of the sorted patients

            for group in groups
                data, labels, _ = quiet(() -> fetch_and_preprocess_data([group], h5, cfg))
                @test size(data) == (16, 16, 16, 1, 1)
                means, _, metrics = quiet(() -> evaluate_patches(data, labels, trained, trained.model, cfg))
                probabilities, _ = quiet(() -> process_results_test(means, metrics, labels, cfg))
                @test size(probabilities) == (16, 16, 16, 2, 1)   # channel 1 background, channel 2 foreground
                mask = probabilities[:, :, :, 2, 1] .>= 0.5
                truth = labels[:, :, :, 1, 1] .== 1
                # The Dice process_results_test returns is not used here: it is computed on
                # sigmoid(probability), see issue 14 in test_known_issues.jl.

                # the geometry of the stored array goes onto the prediction
                meta = read_metadata(h5["$group/images/metadata/$(group)_1"])
                prediction = medimage_from_array(
                    Float32.(mask);
                    origin = Tuple(Float64.(meta["origin_final"])),
                    spacing = Tuple(Float64.(meta["spacing_final"])),
                    direction = Tuple(Float64.(meta["direction_final"])),
                )
                path = joinpath(out, "$(group)_prediction.nii.gz")
                quiet(() -> create_nii_from_medimage(prediction, path))

                # read both files the way another package would
                predicted = MedImages.load_image(path)
                reference = MedImages.load_image(joinpath(root, group, "Masks", "ch_1.nii.gz"))
                @test size(predicted.voxel_data) == size(reference.voxel_data)
                @test predicted.spacing == reference.spacing
                @test predicted.origin == reference.origin
                @test all(isapprox.(predicted.direction, reference.direction; atol = 1.0e-6))
                @test predicted.voxel_data == Float32.(mask)
                @test (reference.voxel_data .== 1) == truth

                push!(dices, binary_dice(predicted.voxel_data .== 1, reference.voxel_data .== 1))
            end
        end
        @info "end to end: Dice of the predicted masks on the test patients" dices epochs = E2E_EPOCHS
        # an untrained model gives a Dice of 0.07 on these two volumes
        @test all(>(E2E_MIN_DICE), dices)
    end
end
