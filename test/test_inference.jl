# test/test_inference.jl
# Inference on the CPU: infer_model, invertible test-time augmentation, cutting a
# volume into patches and stitching it back, evaluate_patches and
# process_results_test.

sigmoid_array(x) = 1 ./ (1 .+ exp.(-x))

# The fields of a TrainState that inference reads.
inference_state(model; rng = Xoshiro(1)) = (ps_st = Lux.setup(rng, model); (parameters = ps_st[1], states = ps_st[2]))

@testset "inference" begin
    x = randn(Xoshiro(21), Float32, 8, 8, 8, 1, 2)

    @testset "infer_model" begin
        model = create_segmentation_model(3, 1)
        tstate = inference_state(model)
        y, st = infer_model(tstate, model, x)
        @test size(y) == (8, 8, 8, 3, 2)
        @test y isa Array{Float32,5}
        @test infer_model(tstate, model, x)[1] == y              # test mode: no randomness
    end

    @testset "infer_model_tta" begin
        tta(n) = Dict("learning" => Dict("invertible_augmentations" => true, "n_invertible" => n))
        off = Dict("learning" => Dict{String,Any}())

        # A model that returns its input: a 1x1x1 convolution with weight 1. Flip,
        # identity, flip back is the input again, so every pass agrees when the
        # flips are inverted exactly.
        identity_model = Lux.Conv((1, 1, 1), 1 => 1; use_bias = false)
        identity_state = (parameters = (weight = ones(Float32, 1, 1, 1, 1, 1),), states = NamedTuple())
        @test infer_model(identity_state, identity_model, x)[1] == x
        for n in (2, 5, 8, 11)                                    # 11 wraps around the 8 flips
            mean_prob, std_prob, _ = infer_model_tta(identity_state, identity_model, x, tta(n))
            @test mean_prob ≈ sigmoid_array(x)
            @test maximum(std_prob) <= 1.0f-6
        end

        # A convolution with random weights is not symmetric under flips: the passes differ.
        model = create_segmentation_model(2, 1)
        tstate = inference_state(model)
        plain = sigmoid_array(infer_model(tstate, model, x)[1])

        mean_prob, std_prob, _ = infer_model_tta(tstate, model, x, tta(8))
        @test size(mean_prob) == size(std_prob) == (8, 8, 8, 2, 2)
        @test all(p -> 0 <= p <= 1, mean_prob)
        @test all(>=(0), std_prob)
        @test maximum(std_prob) > 1.0f-4
        @test mean_prob != plain

        # the mean and the sample standard deviation over the 8 flips, computed directly
        flips = [(a, b, c) for c in (false, true), b in (false, true), a in (false, true)]
        flip(v, f) = (f[1] && (v = reverse(v; dims = 1)); f[2] && (v = reverse(v; dims = 2)); f[3] && (v = reverse(v; dims = 3)); v)
        passes = [flip(sigmoid_array(infer_model(tstate, model, flip(x, f))[1]), f) for f in vec(flips)]
        @test mean_prob ≈ mean(passes)
        @test std_prob ≈ dropdims(std(stack(passes); dims = 6); dims = 6) atol = 1.0e-5

        # disabled, or one pass: the plain prediction and a zero standard deviation
        for cfg in (off, tta(1), Dict("learning" => Dict("invertible_augmentations" => false, "n_invertible" => 4)))
            mean_prob, std_prob, _ = infer_model_tta(tstate, model, x, cfg)
            @test mean_prob == plain
            @test all(iszero, std_prob)
        end
    end

    @testset "patches: divide and recreate" begin
        volume = rand(Xoshiro(22), Float32, 16, 12, 8, 2, 1)

        # sizes that divide the volume: no padding
        patches, padded_size = quiet(() -> divide_into_patches_test(volume, (8, 4, 8)))
        @test padded_size == size(volume)
        @test length(patches) == 2 * 3 * 1
        @test patches[1][1] == (1, 1, 1)
        @test all(p -> size(p[2]) == (8, 4, 8, 2, 1), patches)
        rebuilt = quiet(() -> recreate_image_from_patches_test(patches, padded_size, (8, 4, 8), size(volume)))
        @test rebuilt == volume

        # sizes that do not: the volume is padded up to the next multiple and cropped back
        patches, padded_size = quiet(() -> divide_into_patches_test(volume, (6, 5, 3)))
        @test padded_size == (18, 15, 9, 2, 1)
        @test length(patches) == 3 * 3 * 3
        rebuilt = quiet(() -> recreate_image_from_patches_test(patches, padded_size, (6, 5, 3), size(volume)))
        @test size(rebuilt) == size(volume)
        @test rebuilt == volume

        # the channel count of the output follows the patches, not the input
        three = [[p[1], repeat(p[2][:, :, :, 1:1, :], 1, 1, 1, 3, 1)] for p in patches]
        @test size(quiet(() -> recreate_image_from_patches_test(three, padded_size, (6, 5, 3), size(volume)))) == (16, 12, 8, 3, 1)
    end

    @testset "pad_spatial_5d_with_medimage" begin
        volume = rand(Xoshiro(23), Float32, 4, 4, 4, 2, 2)
        padded = pad_spatial_5d_with_medimage(volume, (8, 6, 4))
        @test size(padded) == (8, 6, 4, 2, 2)
        @test padded[3:6, 2:5, :, :, :] == volume                # centred
        @test sum(padded) ≈ sum(volume)                          # padded with zeros
        cropped = pad_spatial_5d_with_medimage(volume, (2, 2, 2))
        @test cropped == volume[2:3, 2:3, 2:3, :, :]
    end

    @testset "rotate_5d_batch" begin
        volume = rand(Xoshiro(24), Float32, 8, 8, 8, 1, 2)
        @test rotate_5d_batch(volume, (1, 0, 0), 0.0) === volume
        @test rotate_5d_batch(volume, (0, 0, 0), 45.0) === volume    # no axis selected
        rotated = quiet(() -> rotate_5d_batch(volume, (0, 0, 1), 90.0))
        @test size(rotated) == size(volume)
        @test rotated != volume
    end

    @testset "evaluate_patches and process_results_test" begin
        mktempdir() do dir
            h5path = write_sphere_hdf5(joinpath(dir, "spheres.h5"); n = 2)
            model = create_segmentation_model(2, 1)
            tstate = initialize_train_state(Xoshiro(1), model, get_optimiser("adam"))
            h5open(h5path, "r") do h5
                cfg = pipeline_config()
                data, labels, _ = quiet(() -> fetch_and_preprocess_data(["0"], h5, cfg))

                means, stds, metrics = quiet(() -> evaluate_patches(data, labels, tstate, model, cfg))
                @test length(means) == length(stds) == length(metrics) == 1
                @test size(means[1]) == (16, 16, 16, 2, 1)
                @test all(p -> 0 <= p <= 1, means[1])
                @test all(iszero, stds[1])
                @test sort(collect(keys(metrics[1]))) == [0, 1]
                # patches of 8³ and the whole volume give the same probabilities: InstanceNorm
                # aside, every patch is normalised on its own, so only the range is compared
                @test all(v -> 0 <= v <= 1, values(metrics[1]))

                # the nested patch size of create_config takes precedence over learning.patch_size
                nested = pipeline_config()
                nested["learning"]["patch"] = Dict("size" => [16, 16, 16])
                whole, _, _ = quiet(() -> evaluate_patches(data, labels, tstate, model, nested))
                @test whole[1] ≈ sigmoid_array(infer_model(tstate, model, data)[1])

                # test-time augmentation fills the standard deviation
                tta = pipeline_config(learning__invertible_augmentations = true, learning__n_invertible = 2)
                _, tta_stds, _ = quiet(() -> evaluate_patches(data, labels, tstate, model, tta))
                @test maximum(tta_stds[1]) > 0

                # largest connected component: a 0/1 volume per class
                lcc = pipeline_config(learning__largest_connected_component = true)
                lcc_means, _, _ = quiet(() -> evaluate_patches(data, labels, tstate, model, lcc))
                @test is_binary_tensor(lcc_means[1])

                pred, metric = quiet(() -> process_results_test(means, metrics, labels, cfg))
                @test pred == means[1]                           # one member: the mean is the member
                @test metric == metrics[1]
                pred, metric = quiet(() -> process_results_test([means[1], zero(means[1])], metrics, labels, cfg))
                @test pred ≈ means[1] ./ 2
                pred, _ = quiet(() -> process_results_test(means, metrics, labels, lcc))
                @test is_binary_tensor(pred)
            end
            @test (@test_logs (:warn, r"empty results") quiet(() -> process_results_test([], [], nothing, pipeline_config()))) == (nothing, Dict{Int,Float64}())
        end
    end
end
