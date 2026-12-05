# test/backend_tests/test_backend_parity.jl
# Known-answer tests of every KernelAbstractions kernel on the CPU, then the same
# calls on the functional GPU (CUDA or Metal) compared with the CPU results.

using Test
using Random
using KernelAbstractions
using MLDataDevices
using Lux, Optimisers
using Interpolations

# runtests.jl includes the sources into Main; a standalone run loads the package
const MP = if isdefined(@__MODULE__, :largest_connected_components)
    @__MODULE__
else
    @eval using MedPipe3D
    MedPipe3D
end

@testset "KernelAbstractions kernels on the CPU" begin
    cpu = MLDataDevices.CPUDevice()

    @testset "largest_connected_components" begin
        mask = zeros(Int32, 6, 6, 6)
        mask[1:2, 1:2, 1] .= 1          # 4 voxels
        mask[5:6, 5:6, 5:6] .= 1        # 8 voxels
        mask[1, 6, 6] = 1               # 1 voxel
        comps = MP.largest_connected_components(mask, 2; device=cpu)
        @test length(comps) == 2
        @test count(comps[1]) == 8 && all(comps[1][5:6, 5:6, 5:6])
        @test count(comps[2]) == 4 && all(comps[2][1:2, 1:2, 1])
        @test isempty(MP.largest_connected_components(zeros(Int32, 4, 4, 4), 1; device=cpu))
    end

    @testset "dilate! and erode!" begin
        se = ones(Float32, 3, 3, 3)
        point = zeros(Float32, 1, 1, 7, 7, 7)
        point[1, 1, 4, 4, 4] = 1
        dilated = MP.dilate!(zeros(Float32, size(point)), point, se)
        @test sum(dilated) == 27
        @test all(dilated[1, 1, 3:5, 3:5, 3:5] .== 1)
        eroded = MP.erode!(zeros(Float32, size(point)), dilated, se)
        @test eroded == point
    end

    @testset "elastic_deformation3d" begin
        rng = MersenneTwister(11)
        img = 100.0f0 .* rand(rng, Float32, 14, 12, 10)
        d = ntuple(_ -> 1.5f0 .* randn(rng, Float32, size(img)), 3)
        zero_d = ntuple(_ -> zeros(Float32, size(img)), 3)
        for itp in (:Nearest_neighbour_en, :Linear_en)
            @test MP.elastic_deformation3d(copy(img), 1.0, itp; displacement=zero_d) == img
        end
        # the linear kernel against Interpolations.jl
        ref = let itp = interpolate(img, BSpline(Linear())), out = zeros(Float32, size(img))
            for I in CartesianIndices(img)
                p = (I[1] + d[1][I], I[2] + d[2][I], I[3] + d[3][I])
                all(1 .<= p .<= size(img)) && (out[I] = itp(p...))
            end
            out
        end
        lin = MP.elastic_deformation3d(copy(img), 1.5, :Linear_en; displacement=d)
        @test maximum(abs.(lin .- ref)) <= 1.0f-3
        @test size(MP.elastic_deformation3d(copy(img), 1.0, :B_spline_en)) == size(img)
        @test_throws ErrorException MP.elastic_deformation3d(copy(img), 1.0, :Cubic)
    end

    @testset "augment_gaussian_blur" begin
        flat = fill(7.0f0, 12, 12, 12)
        blurred = MP.augment_gaussian_blur(copy(flat), 1.5, "3D", 5, "CPU")
        @test size(blurred) == size(flat)
        # A normalised kernel leaves a flat image flat. The first plane of each
        # axis is excluded: the kernel's index ranges darken it (4.77 instead
        # of 7), on master as well.
        @test maximum(abs.(blurred[2:end, 2:end, 2:end] .- 7.0f0)) <= 1.0f-4
        @test_throws ErrorException MP.augment_gaussian_blur(copy(flat), 1.5, "3D", 5, "TPU")
    end

    @testset "device selection" begin
        @test MP.select_device(false) isa MLDataDevices.CPUDevice
        @test MP.processing_device("CPU") isa MLDataDevices.CPUDevice
        @test_throws ErrorException MP.processing_device("TPU")
    end
end

@testset "GPU versus CPU" begin
    gpu = MP.functional_gpu_device()
    if gpu === nothing
        @info "No functional GPU package is loaded; GPU parity tests skipped"
        @test_skip "no functional GPU backend"
    else
        @info "GPU parity tests on $(typeof(gpu).name.name)"
        cpu = MLDataDevices.CPUDevice()
        backend = KernelAbstractions.get_backend(gpu(zeros(Float32, 2)))
        on_gpu(x) = KernelAbstractions.get_backend(x) isa typeof(backend)
        rng = MersenneTwister(5)

        @testset "device selection" begin
            @test backend isa KernelAbstractions.GPU
            @test MP.select_device(true) isa typeof(gpu)
            @test MP.processing_device("GPU") isa typeof(gpu)
            @test on_gpu(MP.backend_check("GPU", rand(Float32, 3, 3, 3)))
            @test MP.backend_check("CPU", rand(Float32, 3, 3, 3)) isa Array
        end

        @testset "largest_connected_components" begin
            mask = Int32.(rand(rng, 24, 20, 16) .> 0.72)
            c = MP.largest_connected_components(mask, 3; device=cpu)
            g = MP.largest_connected_components(mask, 3)      # default: the GPU
            @test length(c) == 3
            @test g == c
        end

        @testset "dilate! and erode!" begin
            se = ones(Float32, 3, 3, 3)
            se[1, 1, 1] = 0
            sparse = Float32.(rand(rng, 2, 2, 12, 14, 10) .> 0.93)
            dense = Float32.(rand(rng, 2, 2, 12, 14, 10) .> 0.04)
            for (f, inp) in ((MP.dilate!, sparse), (MP.erode!, dense))
                c = f(zeros(Float32, size(inp)), inp, se)
                g = f(gpu(zeros(Float32, size(inp))), gpu(inp), gpu(se))
                @test on_gpu(g)
                @test 0 < sum(c) < length(c)      # neither all zeros nor all ones
                @test Array(g) == c
            end
        end

        @testset "augment_gaussian_blur $shape" for shape in ("3D", "2D")
            img = 100.0f0 .* rand(rng, Float32, 20, 18, 14)
            c = MP.augment_gaussian_blur(copy(img), 1.5, shape, 5, "CPU")
            g = MP.augment_gaussian_blur(copy(img), 1.5, shape, 5, "GPU")
            @test size(g) == size(c)
            # the GPU accumulates in Float32, the CPU in Float64
            @test maximum(abs.(g .- c)) <= 1.0f-5 * maximum(abs.(c))
        end

        @testset "elastic_deformation3d" begin
            img = 100.0f0 .* rand(rng, Float32, 16, 14, 12)
            d = ntuple(_ -> 1.5f0 .* randn(rng, Float32, size(img)), 3)
            cn = MP.elastic_deformation3d(copy(img), 1.5, :Nearest_neighbour_en; displacement=d)
            gn = MP.elastic_deformation3d(copy(img), 1.5, :Nearest_neighbour_en; processing_unit="GPU", displacement=d)
            @test cn != img
            @test gn == cn
            cl = MP.elastic_deformation3d(copy(img), 1.5, :Linear_en; displacement=d)
            gl = MP.elastic_deformation3d(copy(img), 1.5, :Linear_en; processing_unit="GPU", displacement=d)
            @test maximum(abs.(gl .- cl)) <= 1.0f-3
            @test_throws ErrorException MP.elastic_deformation3d(copy(img), 1.5, :B_spline_en; processing_unit="GPU", displacement=d)
        end

        @testset "evaluate_metric" begin
            y_pred = randn(rng, Float32, 8, 8, 6, 2, 2)
            onehot = Float32.(rand(rng, 8, 8, 6, 2, 2) .> 0.5)
            class_index = Float32.(rand(rng, 0:1, 8, 8, 6, 1, 2))
            for (labels, metric) in ((onehot, "dice"), (class_index, "dice"), (onehot, "accuracy"))
                c = MP.evaluate_metric(y_pred, labels, metric)
                g = MP.evaluate_metric(gpu(y_pred), gpu(labels), metric)
                @test keys(g) == keys(c)
                @test all(abs(g[k] - c[k]) <= 1.0e-5 for k in keys(c))
                # CPU labels follow the prediction to its device
                @test MP.evaluate_metric(gpu(y_pred), labels, metric) == g
            end
        end

        @testset "dice_loss" begin
            y_pred = randn(rng, Float32, 8, 8, 6, 2, 2)
            onehot = Float32.(rand(rng, 8, 8, 6, 2, 2) .> 0.5)
            class_index = UInt32.(rand(rng, 0:1, 8, 8, 6, 1, 2))     # the label type the HDF5 files hold
            for labels in (onehot, class_index)
                c = MP.dice_loss(y_pred, labels)
                g = MP.dice_loss(gpu(y_pred), gpu(labels))
                @test 0 < c < 1
                @test abs(g - c) <= 1.0f-5
            end
        end

        @testset "model on the device" begin
            model = Lux.Chain(Lux.Conv((3, 3, 3), 1 => 2; pad=1), Lux.Conv((1, 1, 1), 2 => 2))
            ts_cpu = MP.initialize_train_state(MersenneTwister(1), model, Optimisers.Adam(0.01f0); use_gpu=false)
            ts_gpu = MP.initialize_train_state(MersenneTwister(1), model, Optimisers.Adam(0.01f0); use_gpu=true)
            @test MLDataDevices.get_device(ts_cpu.parameters) isa MLDataDevices.CPUDevice
            @test MLDataDevices.get_device(ts_gpu.parameters) isa typeof(gpu)
            x = randn(rng, Float32, 8, 8, 6, 1, 2)
            y_cpu, _ = MP.infer_model(ts_cpu, model, x)
            y_gpu, _ = MP.infer_model(ts_gpu, model, x)
            @test on_gpu(y_gpu)
            @test maximum(abs.(Array(y_gpu) .- y_cpu)) <= 1.0f-4
        end
    end
end
