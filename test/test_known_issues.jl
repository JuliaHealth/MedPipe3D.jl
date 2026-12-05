# test/test_known_issues.jl
# Behaviour that is wrong or surprising today and has not been changed, because
# the fix is a design decision for the maintainers. Each testset pins what the
# code does now and says what one would expect. When one of them is fixed its
# test fails; replace it then with a test of the new behaviour.
#
# The comments are written so that they can be pasted into an issue.

@testset "known issues (current behaviour, pinned)" begin
    mktempdir() do dir
        h5path = write_sphere_hdf5(joinpath(dir, "spheres.h5"))
        train(cfg; seed = 42) = quiet(() -> main_loop(h5path, write_config(dir, cfg), seed))

        # ISSUE 1: create_config and main_loop use two different config schemas.
        # create_config writes model.optimizer, model.loss, learning.split.ratios,
        # learning.patch.size, learning.cross_val.enabled and learning.class_json_path.
        # main_loop and the functions under it read model.optimizer_name,
        # model.loss_function_name, learning.test_train_validation,
        # learning.patch_size, learning.n_cross_val and learning.class_JSON_path.
        # A config written by create_config therefore stops main_loop at the first
        # missing key. batch_main reads the create_config names.
        # Expected: one schema, or main_loop accepting what create_config writes.
        @testset "1: a config from create_config does not run main_loop" begin
            generated = quiet(() -> with_stdin(() -> create_config(dir, "generated.json"), fill("", 24)))
            cfg = JSON.parsefile(generated)
            err = try
                quiet(() -> main_loop(h5path, generated, 42))
                nothing
            catch e
                e
            end
            @test err isa KeyError
            @test err.key == "test_train_validation"

            written_not_read = [
                ("learning", "split") => ("learning", "test_train_validation"),
                ("learning", "patch") => ("learning", "patch_size"),
                ("learning", "cross_val") => ("learning", "n_cross_val"),
                ("learning", "class_json_path") => ("learning", "class_JSON_path"),
                ("model", "optimizer") => ("model", "optimizer_name"),
                ("model", "loss") => ("model", "loss_function_name"),
            ]
            for (written, read) in written_not_read
                @test haskey(cfg[written[1]], written[2])
                @test !haskey(cfg[read[1]], read[2])
            end
            # model.optimizer_args (the learning rate) is written, and nothing reads it:
            # get_optimiser takes the name only and returns the defaults of Optimisers.jl
            @test cfg["model"]["optimizer_args"] == Dict("lr" => 0.001)
            @test length(methods(get_optimiser)) == 1
            @test only(methods(get_optimiser)).nargs == 2
            # the prompt of create_config offers "SGD", which get_optimiser does not know
            @test_throws ErrorException get_optimiser("SGD")
        end

        # ISSUE 2: the augmentation section of the config has no effect on training.
        # apply_augmentations exists and works on a batch, but main_loop, train_epoch
        # and fetch_and_preprocess_data never call it (main_loop.jl has a TODO).
        # Expected: training batches augmented as the config says.
        @testset "2: main_loop ignores the configured augmentations" begin
            plain = pipeline_config()
            augmented = pipeline_config()
            augmented["augmentation"]["order"] = ["Mirror transform", "Gaussian noise transform"]
            augmented["augmentation"]["augmentations"] = [
                Dict("name" => "Mirror transform", "p_rand" => 1.0, "params" => Dict("axes" => [1, 2, 3])),
                Dict("name" => "Gaussian noise transform", "p_rand" => 1.0, "params" => Dict("variance" => 5.0)),
            ]
            @test train(augmented).parameters == train(plain).parameters
        end

        # ISSUE 3: evaluate_metric(..., "hausdorff") fails on the (X, Y, Z, C, N) arrays
        # the pipeline produces. It takes view(y, :, :, :, c, :), which is 4D, and
        # ComputerVisionMetrics.hausdorff_metric accepts 2D and 3D masks. So
        # "metric": "hausdorff" stops main_loop at the first validation.
        # Expected: the distance per class, computed per volume of the batch.
        @testset "3: the hausdorff metric fails on a 5D batch" begin
            logits = randn(Xoshiro(1), Float32, 8, 8, 8, 2, 1)
            labels = UInt32.(rand(Xoshiro(2), Bool, 8, 8, 8, 1, 1))
            onehot = Float32.(cat(labels .== 0, labels .== 1; dims = 4))
            @test_throws MethodError evaluate_metric(logits, labels, "hausdorff")
            @test_throws MethodError evaluate_metric(logits, onehot, "hausdorff")
            @test_throws MethodError train(pipeline_config(learning__metric = "hausdorff"))
            # the 3D call it would need works
            @test MedPipe3D.hausdorff_metric(logits[:, :, :, 2, 1] .>= 0, labels[:, :, :, 1, 1] .== 1) >= 0
        end

        # ISSUE 4: of the names get_loss_function knows, only "dice" trains. The masks in
        # the HDF5 file have one channel of class indices and the model has one output
        # channel per class; dice_loss handles that, the Lux losses compare the two
        # arrays directly. "crossentropy" is Lux.CrossEntropyLoss() with its default
        # logits = Val(false), so it also takes the logarithm of raw logits.
        # Expected: labels one-hot encoded for these losses, and logits = Val(true).
        @testset "4: l1, mse and crossentropy do not train on single-channel masks" begin
            for name in ("l1", "mse", "crossentropy")
                @test_throws DimensionMismatch train(pipeline_config(model__loss_function_name = name))
            end
            logits = Float32[-2.0, 3.0]
            target = Float32[0.0, 1.0]
            @test_throws DomainError get_loss_function("crossentropy")(logits, target)
        end

        # ISSUE 5: main_loop with "n_cross_val": true and no "n_folds" trains nothing and
        # returns the initial state without a message: the default of n_folds is `false`,
        # and `for fold in 1:false` has no iterations.
        # Expected: an error that names the missing key, or a default number of folds.
        @testset "5: cross-validation without n_folds returns an untrained state" begin
            tstate = train(pipeline_config(learning__n_cross_val = true))
            @test tstate.step == 0
        end

        # ISSUE 6: the rng_seed of main_loop does not fix the patches. extract_patch,
        # extract_nonzero_patch and get_random_patch call rand() on the global RNG, so two
        # runs with the same seed and "patch_probabilistic_oversampling": true differ.
        # Expected: the patches drawn from the Xoshiro(rng_seed) main_loop creates.
        @testset "6: patch sampling follows the global RNG, not the seed" begin
            image = rand(Xoshiro(3), Float32, 20, 20, 20)
            label = zeros(Float32, 20, 20, 20)
            cfg = Dict("learning" => Dict("oversampling_probability" => 0.0))
            draw(seed) = (Random.seed!(seed); quiet(() -> extract_patch(image, label, (4, 4, 4), cfg)))
            @test draw(1) == draw(1)
            @test draw(1) != draw(2)

            oversampling = pipeline_config(learning__patch_probabilistic_oversampling = true)
            run(global_seed) = (Random.seed!(global_seed); train(oversampling; seed = 42))
            @test run(5).parameters == run(5).parameters
            @test run(5).parameters != run(6).parameters      # same rng_seed, different result
        end

        # ISSUE 7: with test-time augmentation, evaluate_patches loops n_invertible times
        # around infer_model_tta, which itself runs n_invertible flipped passes. The result
        # is n_invertible identical members at n_invertible² forward passes per patch.
        # Expected: one call of infer_model_tta per patch.
        @testset "7: test-time augmentation repeats identical members" begin
            h5open(h5path, "r") do h5
                cfg = pipeline_config(learning__invertible_augmentations = true, learning__n_invertible = 3)
                model = create_segmentation_model(2, 1)
                tstate = initialize_train_state(Xoshiro(1), model, get_optimiser("adam"))
                data, labels, _ = quiet(() -> fetch_and_preprocess_data(["0"], h5, cfg))
                means, stds, metrics = quiet(() -> evaluate_patches(data, labels, tstate, model, cfg))
                @test length(means) == 3
                @test means[1] == means[2] == means[3]
                @test stds[1] == stds[2] == stds[3]
            end
        end
    end

    # ISSUE 8: early stopping on the validation metric is inverted for Dice and accuracy.
    # check_early_stopping computes improvement = best - current, which is right for a
    # loss. With "early_stopping_metric": "metric" the current value is the mean Dice,
    # where higher is better, so a rising Dice counts against the patience and a
    # falling one resets it.
    # Expected: the comparison reversed for metrics that are better when higher.
    @testset "8: early stopping treats a rising Dice as no improvement" begin
        cfg = Dict("model" => Dict("early_stopping" => Dict("enabled" => true, "patience" => 3, "min_delta" => 0.01)))
        check(args...) = quiet(() -> check_early_stopping(args...))
        @test check(0.9, 0.5, cfg, 0) == (0.5, 1, false)     # Dice 0.5 -> 0.9: best stays 0.5, counter goes up
        @test check(0.2, 0.5, cfg, 2) == (0.2, 0, false)     # Dice 0.5 -> 0.2: taken as the new best
    end

    # ISSUE 9: augment_gaussian_blur does not preserve a constant image.
    # (a) "3D": the voxels of the first plane of each axis come out darker. A flat image
    #     of 7 with kernel_size 5 and sigma 1 gives 6.62 on the first plane, 6.26 on its
    #     edges and 5.92 at [1, 1, 1]; the 729 other voxels of a 10³ image stay 7. The
    #     kernel loop starts at max(pad, x - pad), which drops the first plane of the
    #     padded image, so these voxels lose the outermost kernel weight (0.054).
    # (b) "2D": the 2D kernel is applied to kernel_size neighbouring slices and the sum
    #     is not divided by their number; a flat image of 7 gives 35 with kernel_size 5.
    # Expected: a flat image of 7 stays 7 everywhere for both shapes.
    @testset "9: Gaussian blur changes a flat image" begin
        flat = fill(7.0f0, 10, 10, 10)
        blurred = augment_gaussian_blur(copy(flat), 1.0, "3D", 5, "CPU")
        @test all(≈(7.0f0), blurred[2:end, 2:end, 2:end])      # 9³ = 729 voxels unchanged
        @test count(v -> abs(v - 7) > 1.0f-3, blurred) == 1000 - 729
        @test blurred[1, 5, 5] ≈ 6.619 atol = 0.01
        @test blurred[1, 1, 5] ≈ 6.258 atol = 0.01
        @test blurred[1, 1, 1] ≈ 5.917 atol = 0.01

        blurred2d = augment_gaussian_blur(copy(flat), 1.0, "2D", 5, "CPU")
        @test blurred2d[5, 5, 5] ≈ 35
        @test augment_gaussian_blur(copy(flat), 1.0, "2D", 3, "CPU")[5, 5, 5] ≈ 21
    end

    # ISSUE 10: augment_scaling does nothing to an array and fails on a MedImage.
    # Inside MedPipe3D, resample_to_spacing is the placeholder in
    # src/Augmentations/Resample_to_target.jl, not MedImages.resample_to_spacing. For an
    # array it returns the array; for a MedImage it calls a MedImage constructor that
    # does not exist. augment_simulate_low_resolution scales twice, so on an array it is
    # a Gaussian blur only, and on a MedImage it fails the same way.
    # Expected: the image resampled by scale_factor, then padded or cropped to its size.
    @testset "10: the scale transform is a no-op on arrays and fails on a MedImage" begin
        image = rand(Xoshiro(4), Float32, 8, 8, 8)
        @test augment_scaling(copy(image), 0.5, :Linear_en) == image
        @test augment_scaling(copy(image), 2.0, :Linear_en) == image
        @test augment_simulate_low_resolution(copy(image), 0.5, 3, 0.5) ==
              augment_gaussian_blur(copy(image), 0.5, "3D", 3, "CPU")
        mi = medimage_from_array(copy(image))
        @test_throws MethodError augment_scaling(mi, 0.5, :Linear_en)
        @test_throws MethodError augment_simulate_low_resolution(mi, 0.5, 3, 0.5)
    end

    # ISSUE 11: the `variance` argument of augment_gaussian_noise and augment_rician_noise
    # is used as the standard deviation: the code draws from Normal(0, variance).
    # Expected: Normal(0, sqrt(variance)), or the argument renamed.
    @testset "11: the noise 'variance' is a standard deviation" begin
        Random.seed!(1)
        noise = augment_gaussian_noise(zeros(Float32, 40, 40, 40), 0.25)
        @test std(noise) ≈ 0.25 atol = 0.01                   # sqrt(0.25) would be 0.5
    end

    # ISSUE 12: largest_connected_components runs maximum(size(mask)) propagation steps.
    # A component whose voxels are further apart than that along the component (a
    # winding vessel, a spiral) does not finish labelling and is split into pieces:
    # a snake of 31 voxels in a 7 x 7 slice comes back in more than 10 pieces, the
    # largest of 10 voxels. A straight line of 40 voxels is labelled as one component.
    # Expected: propagation until no label changes.
    @testset "12: a long winding component is split" begin
        mask = zeros(Int32, 7, 7, 1)
        mask[:, [1, 3, 5, 7], 1] .= 1                         # four bars ...
        mask[7, 2, 1] = mask[1, 4, 1] = mask[7, 6, 1] = 1     # ... joined at alternating ends: one snake of 31 voxels
        components = largest_connected_components(mask, 31; device = MLDataDevices.CPUDevice())
        @test sum(mask) == 31
        @test length(components) > 10                         # one component expected
        @test sum(components[1]) == 10                        # 31 expected
        @test sum(sum, components) == 31
        line = largest_connected_components(ones(Int32, 40, 1, 1), 5; device = MLDataDevices.CPUDevice())
        @test length(line) == 1
        @test sum(line[1]) == 40
    end

    # ISSUE 14: the Dice reported for the test set is computed on sigmoid(probability).
    # infer_model_tta returns probabilities, the sigmoid of the logits. evaluate_patches
    # and process_results_test pass them to evaluate_metric(..., "dice"), which expects
    # logits and applies the sigmoid again. Every value then lies between 0.5 and 0.731,
    # so a perfect prediction of a foreground that fills a quarter of the volume scores
    # 0.45 instead of 1. The Dice of the validation set is not affected: evaluate_validation
    # passes logits. The returned probabilities are right; only the metric is off.
    # Expected: the metric computed on the probabilities as they are.
    @testset "14: the test-set Dice applies the sigmoid twice" begin
        labels = zeros(UInt32, 4, 4, 4, 1, 1)
        labels[:, :, 1, 1, 1] .= 1                               # 16 of 64 voxels
        foreground = Float32.(labels .== 1)
        logits = cat(20 .* (1 .- 2 .* foreground), 20 .* (2 .* foreground .- 1); dims = 4)   # a perfect prediction
        @test evaluate_metric(logits, labels, "dice")[1] ≈ 1 atol = 1.0e-4

        probabilities = 1 ./ (1 .+ exp.(-logits))
        @test probabilities[:, :, :, 2, 1] ≈ foreground[:, :, :, 1, 1]
        s1, s0 = 1 / (1 + exp(-1)), 0.5                          # sigmoid(1) and sigmoid(0)
        twice = 2 * 16 * s1 / (16 * s1 + 48 * s0 + 16)
        @test twice ≈ 0.4525 atol = 1.0e-3
        cfg = pipeline_config()
        _, reported = quiet(() -> process_results_test([probabilities], [], labels, cfg))
        @test reported[1] ≈ twice atol = 1.0e-4
    end

    # ISSUE 13: batch_main(main_folder, save_path) without a config path uses save_path
    # twice: as the directory create_config writes config.json into, and as the HDF5 file
    # to write. No value serves both; with a file path the config cannot be written.
    # Expected: the config written next to the HDF5 file.
    @testset "13: batch_main without a config path cannot use save_path" begin
        mktempdir() do dir
            root = write_nifti_dataset(joinpath(dir, "patients"); n = 1)
            @test_throws SystemError quiet(() -> with_stdin(() -> batch_main(root, joinpath(dir, "data.h5")), fill("", 24)))
        end
    end
end
