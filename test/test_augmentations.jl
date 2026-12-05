# test/test_augmentations.jl
# The augmentations on 3D Float32 arrays, on a MedImage, and through
# apply_augmentation / apply_augmentations. CPU only. The Gaussian blur and the
# elastic deformation kernels have more tests in backend_tests/.

# All ten names of AUGMENTATION_MENU with parameters that apply_augmentation accepts.
function all_augmentation_entries(; p_rand = 1.0)
    return Any[
        Dict("name" => "Brightness transform", "p_rand" => p_rand, "params" => Dict("value" => 0.1, "mode" => "additive")),
        Dict("name" => "Contrast augmentation transform", "p_rand" => p_rand, "params" => Dict("factor" => 1.2)),
        Dict("name" => "Gamma transform", "p_rand" => p_rand, "params" => Dict("gamma" => 0.8)),
        Dict("name" => "Gaussian noise transform", "p_rand" => p_rand, "params" => Dict("variance" => 0.05)),
        Dict("name" => "Rician noise transform", "p_rand" => p_rand, "params" => Dict("variance" => 0.05)),
        Dict("name" => "Mirror transform", "p_rand" => p_rand, "params" => Dict("axes" => [1, 2])),
        Dict("name" => "Scale transform", "p_rand" => p_rand, "params" => Dict("scale_factor" => 0.9, "interpolator_enum" => "Linear_en")),
        Dict("name" => "Gaussian blur transform", "p_rand" => p_rand, "params" => Dict("sigma" => 1.0, "kernel_size" => 3, "shape" => "3D", "processing_unit" => "CPU")),
        Dict("name" => "Simulate low-resolution transform", "p_rand" => p_rand, "params" => Dict("blur_sigma" => 0.5, "kernel_size" => 3, "downsample_scale" => 0.5)),
        Dict("name" => "Elastic deformation transform", "p_rand" => p_rand, "params" => Dict("strength" => 0.5, "interpolator_enum" => "Linear_en")),
    ]
end

@testset "augmentations" begin
    rng = Xoshiro(11)
    base = rand(rng, Float32, 10, 12, 14)

    @testset "augment_brightness" begin
        img = copy(base)
        lowest = argmin(img)
        out = augment_brightness(img, 0.25, "additive")
        @test out === img                                  # works in place
        @test out[lowest] == base[lowest]                  # the minimum is treated as background
        others = setdiff(eachindex(base), [LinearIndices(base)[lowest]])
        @test out[others] ≈ base[others] .+ 0.25f0

        out = augment_brightness(copy(base), 2.0, "multiplicative")
        @test out[lowest] == base[lowest]
        @test out[others] ≈ base[others] .* 2

        @test_throws ErrorException augment_brightness(copy(base), 1.0, "gamma")
    end

    @testset "augment_contrast" begin
        out = augment_contrast(copy(base), 1.5)
        @test mean(out) ≈ mean(base) atol = 1.0e-5
        @test out .- mean(base) ≈ (base .- mean(base)) .* 1.5f0
        @test augment_contrast(copy(base), 1.0) ≈ base
    end

    @testset "augment_gamma" begin
        out = augment_gamma(copy(base), 0.5)
        lo, hi = extrema(base)
        @test minimum(out) ≈ lo
        @test maximum(out) ≈ hi
        @test out ≈ sqrt.((base .- lo) ./ (hi - lo)) .* (hi - lo) .+ lo
        @test augment_gamma(copy(base), 1.0) ≈ base
        # gamma below 1 brightens everything between the extremes
        @test all(out .>= base .- 1.0f-6)
    end

    @testset "augment_gaussian_noise and augment_rician_noise" begin
        Random.seed!(3)
        big = fill(2.0f0, 24, 24, 24)
        noisy = augment_gaussian_noise(copy(big), 0.1)
        @test size(noisy) == size(big)
        @test abs(mean(noisy .- big)) < 0.01
        @test noisy != big

        rician = augment_rician_noise(copy(big), 0.1)
        @test size(rician) == size(big)
        @test all(rician .>= 0)                             # magnitude of a positive image
        @test rician != big
        # the sign of the voxel is kept
        @test all(augment_rician_noise(fill(-2.0f0, 8, 8, 8), 0.1) .<= 0)
    end

    @testset "augment_mirror" begin
        @test augment_mirror(copy(base), (1,)) == base[end:-1:1, :, :]
        @test augment_mirror(copy(base), (2,)) == base[:, end:-1:1, :]
        @test augment_mirror(copy(base), (3,)) == base[:, :, end:-1:1]
        @test augment_mirror(copy(base), (1, 3)) == base[end:-1:1, :, end:-1:1]
        @test augment_mirror(copy(base)) == base[end:-1:1, end:-1:1, end:-1:1]
        # mirroring twice gives the input back
        @test augment_mirror(augment_mirror(copy(base), (1, 2)), (1, 2)) == base
    end

    @testset "augment_gaussian_blur" begin
        kernel = create_gaussian_kernel(1.0, 5, "3D")
        @test size(kernel) == (5, 5, 5)
        @test sum(kernel) ≈ 1
        @test kernel[3, 3, 3] == maximum(kernel)
        @test kernel == reverse(kernel)                     # symmetric
        @test size(create_gaussian_kernel(1.0, 3, "2D")) == (3, 3)
        @test sum(create_gaussian_kernel(1.0, 3, "2D")) ≈ 1

        # away from the border a flat image stays flat
        flat = fill(7.0f0, 12, 12, 12)
        blurred = augment_gaussian_blur(copy(flat), 1.0, "3D", 5, "CPU")
        @test size(blurred) == size(flat)
        @test all(≈(7.0f0), blurred[4:9, 4:9, 4:9])

        # a single bright voxel becomes the kernel
        delta = zeros(Float32, 11, 11, 11)
        delta[6, 6, 6] = 1
        spread = augment_gaussian_blur(delta, 1.0, "3D", 3, "CPU")
        @test spread[5:7, 5:7, 5:7] ≈ create_gaussian_kernel(1.0, 3, "3D")
        @test sum(spread) ≈ 1

        @test_throws ErrorException augment_gaussian_blur(copy(flat), 1.0, "4D", 3, "CPU")
        @test_throws ErrorException augment_gaussian_blur(copy(flat), 1.0, "3D", 3, "TPU")
    end

    @testset "elastic_deformation3d" begin
        zero_field = ntuple(_ -> zeros(Float32, size(base)), 3)
        for interpolator in (:Nearest_neighbour_en, :Linear_en, :B_spline_en)
            out = elastic_deformation3d(copy(base), 1.0, interpolator; displacement = zero_field)
            @test out ≈ base atol = 1.0e-5
        end
        @test_throws ErrorException elastic_deformation3d(copy(base), 1.0, :Cubic_en)
        @test_throws ErrorException elastic_deformation3d(copy(base), 1.0, :B_spline_en; processing_unit = "GPU")
        # a random field keeps the size and gives finite values
        out = elastic_deformation3d(copy(base), 0.5, :Linear_en)
        @test size(out) == size(base)
        @test all(isfinite, out)
    end

    @testset "augment_simulate_low_resolution" begin
        out = augment_simulate_low_resolution(copy(base), 0.5, 3, 0.5)
        @test size(out) == size(base)
        @test all(isfinite, out)
        @test out != base
    end

    @testset "apply_augmentation dispatches every name" begin
        @test Set(AUGMENTATION_MENU) == Set(e["name"] for e in all_augmentation_entries())
        for entry in all_augmentation_entries()
            out = apply_augmentation(copy(base), entry["name"], entry["params"])
            @test size(out) == size(base)
            @test eltype(out) == Float32
            @test all(isfinite, out)
        end
        # axes of the mirror transform as a string, the form the old configs used
        @test apply_augmentation(copy(base), "Mirror transform", Dict("axes" => "(1, 2)")) == base[end:-1:1, end:-1:1, :]
        @test_throws ErrorException apply_augmentation(copy(base), "Sharpen transform", Dict())
    end

    @testset "apply_augmentations reads the config file" begin
        mktempdir() do dir
            batch = rand(Xoshiro(5), Float32, 8, 8, 8, 2, 3)

            # brightness then mirror: a known answer for every channel and batch entry
            entries = [
                Dict("name" => "Mirror transform", "p_rand" => 1.0, "params" => Dict("axes" => [1])),
                Dict("name" => "Contrast augmentation transform", "p_rand" => 1.0, "params" => Dict("factor" => 2.0)),
            ]
            cfg = Dict("augmentation" => Dict("order" => ["Contrast augmentation transform", "Mirror transform"], "augmentations" => entries))
            out = apply_augmentations(copy(batch), write_config(dir, cfg))
            @test size(out) == size(batch)
            for b in 1:3, c in 1:2
                vol = batch[:, :, :, c, b]
                expected = ((vol .- mean(vol)) .* 2 .+ mean(vol))[end:-1:1, :, :]
                @test out[:, :, :, c, b] ≈ expected
            end

            # p_rand = 0 never applies, and a name missing from the list is skipped
            never = [Dict("name" => "Mirror transform", "p_rand" => 0.0, "params" => Dict("axes" => [1]))]
            cfg = Dict("augmentation" => Dict("order" => ["Mirror transform", "Gamma transform"], "augmentations" => never))
            @test apply_augmentations(copy(batch), write_config(dir, cfg)) == batch

            # all ten in the menu order
            cfg = Dict("augmentation" => Dict("order" => AUGMENTATION_MENU, "augmentations" => all_augmentation_entries()))
            out = apply_augmentations(copy(batch), write_config(dir, cfg))
            @test size(out) == size(batch)
            @test all(isfinite, out)
            @test out != batch
        end
    end

    @testset "a MedImage keeps its spatial metadata" begin
        make() = medimage_from_array(
            copy(base);
            spacing = (0.75, 1.25, 2.5),
            origin = (-12.5, 30.25, 100.0),
            direction = (0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        )
        zero_field = ntuple(_ -> zeros(Float32, size(base)), 3)
        cases = [
            "brightness" => mi -> augment_brightness(mi, 0.1, "additive"),
            "contrast" => mi -> augment_contrast(mi, 1.5),
            "gamma" => mi -> augment_gamma(mi, 0.8),
            "gaussian noise" => mi -> augment_gaussian_noise(mi, 0.05),
            "rician noise" => mi -> augment_rician_noise(mi, 0.05),
            "mirror" => mi -> augment_mirror(mi, (1,)),
            "gaussian blur" => mi -> augment_gaussian_blur(mi, 1.0, "3D", 3, "CPU"),
            "elastic" => mi -> elastic_deformation3d(mi, 1.0, :Linear_en; displacement = zero_field),
        ]
        @testset "$name" for (name, augment) in cases
            original = make()
            out = augment(original)
            @test out isa MedImage
            @test out.spacing == (0.75, 1.25, 2.5)
            @test out.origin == (-12.5, 30.25, 100.0)
            @test out.direction == (0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
            @test out.patient_id == original.patient_id
            @test size(out.voxel_data) == size(base)
        end
        # same voxels as the array method
        @test augment_contrast(make(), 1.5).voxel_data == augment_contrast(copy(base), 1.5)
        @test augment_mirror(make(), (1,)).voxel_data == base[end:-1:1, :, :]
    end
end
