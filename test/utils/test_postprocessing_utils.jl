using Test
using CUDA
using KernelAbstractions

if !@isdefined(largest_connected_components)
    try
        using MedPipe3D
    catch
        include(joinpath(@__DIR__, "..", "..", "src", "Post-processing", "post-processing.jl"))
    end
end

@testset "Post-processing: largest_connected_components" begin
    @testset "CPU 3D binary mask" begin
        # Two disjoint components: 3 voxels vs 1 voxel
        mask = zeros(Int32, 3, 3, 3)
        mask[1, 1, 1] = 1
        mask[1, 1, 2] = 1
        mask[1, 2, 1] = 1
        mask[3, 3, 3] = 1

        comps = largest_connected_components(mask, 1; use_gpu = false)
        @test length(comps) == 1
        @test comps[1] isa BitArray{3}
        @test count(comps[1]) == 3
        @test comps[1][1, 1, 1]
        @test comps[1][1, 1, 2]
        @test comps[1][1, 2, 1]
        @test !comps[1][3, 3, 3]

        # Retrieve top 2 components (sorted descending by size)
        comps2 = largest_connected_components(mask, 2; use_gpu = false)
        @test length(comps2) == 2
        @test count(comps2[1]) == 3
        @test count(comps2[2]) == 1
        @test comps2[2][3, 3, 3]

        # n_lcc larger than number of components returns all available
        comps5 = largest_connected_components(mask, 5; use_gpu = false)
        @test length(comps5) == 2

        # n_lcc == 0 returns empty
        @test isempty(largest_connected_components(mask, 0; use_gpu = false))

        # Empty mask returns empty
        @test isempty(largest_connected_components(zeros(Int32, 3, 3, 3), 2; use_gpu = false))

        # Negative n_lcc throws ArgumentError
        @test_throws ArgumentError largest_connected_components(mask, -1; use_gpu = false)
    end

    @testset "CPU 26-connectivity (diagonal neighbors)" begin
        mask = falses(3, 3, 3)
        mask[1, 1, 1] = true
        mask[2, 2, 2] = true
        mask[3, 3, 3] = true

        comps = largest_connected_components(mask, 2; use_gpu = false)
        @test length(comps) == 1
        @test count(comps[1]) == 3
    end

    @testset "apply_largest_connected_components (3D, 4D, 5D + per-channel thresholds)" begin
        # 3D probability volume
        probs3d = zeros(Float32, 4, 4, 4)
        probs3d[1, 1, 1] = 0.9f0
        probs3d[1, 1, 2] = 0.8f0
        probs3d[4, 4, 4] = 0.6f0

        # With threshold 0.5: 2-voxel component vs 1-voxel component -> keeps 2-voxel
        out_05 = apply_largest_connected_components(probs3d, 0.5f0, 1; use_gpu = false)
        @test size(out_05) == (4, 4, 4)
        @test eltype(out_05) == Float32
        @test out_05[1, 1, 1] == 1.0f0
        @test out_05[1, 1, 2] == 1.0f0
        @test out_05[4, 4, 4] == 0.0f0

        # With threshold 0.85: only [1, 1, 1] survives
        out_085 = apply_largest_connected_components(probs3d, 0.85f0, 1; use_gpu = false)
        @test count(==(1.0f0), out_085) == 1
        @test out_085[1, 1, 1] == 1.0f0

        # 4D multi-channel volume (W, H, D, C) with per-channel thresholds
        probs4d = zeros(Float32, 4, 4, 4, 2)
        # Channel 1: 2-voxel component (0.7) and 1-voxel component (0.9)
        probs4d[1, 1, 1, 1] = 0.7f0
        probs4d[1, 1, 2, 1] = 0.7f0
        probs4d[4, 4, 4, 1] = 0.9f0
        # Channel 2: 2-voxel component (0.4) and 1-voxel component (0.8)
        probs4d[1, 1, 1, 2] = 0.4f0
        probs4d[1, 1, 2, 2] = 0.4f0
        probs4d[4, 4, 4, 2] = 0.8f0

        out4d = apply_largest_connected_components(probs4d, [0.5f0, 0.6f0], 1; use_gpu = false)
        @test size(out4d) == (4, 4, 4, 2)
        # Channel 1 keeps the 2-voxel component
        @test out4d[1, 1, 1, 1] == 1.0f0 && out4d[1, 1, 2, 1] == 1.0f0
        @test out4d[4, 4, 4, 1] == 0.0f0
        # Channel 2 thresholded at 0.6 drops the 0.4 voxels and keeps [4, 4, 4]
        @test out4d[1, 1, 1, 2] == 0.0f0 && out4d[1, 1, 2, 2] == 0.0f0
        @test out4d[4, 4, 4, 2] == 1.0f0

        # 5D batched volume (W, H, D, C, B)
        probs5d = zeros(Float32, 4, 4, 4, 2, 2)
        probs5d[:, :, :, :, 1] .= probs4d
        probs5d[2, 2, 2, 1, 2] = 0.9f0
        probs5d[3, 3, 3, 2, 2] = 0.9f0

        out5d = apply_largest_connected_components(probs5d, [0.5f0, 0.6f0], 1; use_gpu = false)
        @test size(out5d) == (4, 4, 4, 2, 2)
        @test out5d[:, :, :, :, 1] == out4d
        @test out5d[2, 2, 2, 1, 2] == 1.0f0
        @test out5d[3, 3, 3, 2, 2] == 1.0f0

        # Mismatched threshold vector length throws ArgumentError
        @test_throws ArgumentError apply_largest_connected_components(probs4d, [0.5f0], 1; use_gpu = false)
        @test_throws ArgumentError apply_largest_connected_components(probs5d, [0.5f0, 0.5f0, 0.5f0], 1; use_gpu = false)
    end

    @testset "GPU 3D binary mask (when CUDA functional)" begin
        if !CUDA.functional()
            @info "Skipping GPU largest_connected_components tests: CUDA not functional on this system."
            return
        end

        mask = zeros(Int32, 3, 3, 3)
        mask[1, 1, 1] = 1
        mask[1, 1, 2] = 1
        mask[1, 2, 1] = 1
        mask[3, 3, 3] = 1

        comps_gpu = largest_connected_components(mask, 1; use_gpu = true)
        comps_cpu = largest_connected_components(mask, 1; use_gpu = false)
        @test length(comps_gpu) == 1
        @test comps_gpu[1] == comps_cpu[1]
    end
end
