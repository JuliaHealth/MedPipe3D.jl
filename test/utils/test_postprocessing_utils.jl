using Test

# runtests.jl includes the sources into Main; a standalone run loads the package
if !isdefined(@__MODULE__, :largest_connected_components)
    using MedPipe3D
    using MedPipe3D: largest_connected_components
end

# Runs on the functional GPU (CUDA or Metal) when one is loaded, else on the CPU.
@testset "largest_connected_components (post-processing)" begin

    # Simple 3×3×3 volume with two disjoint components of different sizes
    mask = zeros(Int32, 3, 3, 3)
    # Component 1: three voxels
    mask[1, 1, 1] = 1
    mask[1, 1, 2] = 1
    mask[1, 2, 1] = 1
    # Component 2: single voxel
    mask[3, 3, 3] = 1

    comps = largest_connected_components(mask, 1)

    @test length(comps) == 1
    largest = comps[1]
    @test largest[1, 1, 1] == 1
    @test largest[1, 1, 2] == 1
    @test largest[1, 2, 1] == 1
    @test largest[3, 3, 3] == 0
end

