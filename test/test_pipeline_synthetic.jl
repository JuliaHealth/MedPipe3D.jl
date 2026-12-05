# test/test_pipeline_synthetic.jl
# The pipeline from an HDF5 file to metrics, on synthetic spheres written to a
# temporary directory: main_loop, validation, patch inference, the largest
# connected component and the metric. It downloads no dataset and needs no GPU.
#
# With a functional GPU package loaded (see backend_tests/gpu_backends.jl) the
# inference half runs again on the GPU with the CPU-trained parameters and is
# compared with the CPU. Training on the GPU is not run here: on Metal, NNlib has
# no convolution gradient yet.

using Test
using Random
using HDF5, JSON
using Lux, MLDataDevices

# runtests.jl includes the sources into Main; a standalone run loads the package
const PIPE = if isdefined(@__MODULE__, :evaluate_validation)
    @__MODULE__
else
    @eval using MedPipe3D
    MedPipe3D
end

"""
Write `n` volumes of `s`³ voxels to `path` in the layout `main_loop` reads: one
group per volume, `images/data` (Float32) and `masks/data` (UInt32) of size
(s, s, s, 1), and one metadata group under each. Every volume holds one sphere
of intensity 1 on Gaussian noise, and the sphere as its label.
"""
function write_synthetic_spheres(path; n=10, s=16, rng=Xoshiro(2026))
    h5open(path, "w") do fid
        for i in 1:n
            c = rand(rng, 6:11, 3)
            r = rand(rng, 3:5)
            label = [(x - c[1])^2 + (y - c[2])^2 + (z - c[3])^2 <= r^2 for x in 1:s, y in 1:s, z in 1:s]
            image = Float32.(label) .+ 0.1f0 .* randn(rng, Float32, s, s, s)
            grp = create_group(fid, string(i - 1))
            for (kind, data) in (("images", image), ("masks", UInt32.(label)))
                g = create_group(grp, kind)
                g["data"] = reshape(data, s, s, s, 1)
                create_group(create_group(g, "metadata"), "0")
            end
        end
    end
    return path
end

function synthetic_config(unit; oversampling=false, lcc=true)
    return Dict{String,Any}(
        "data" => Dict{String,Any}("batch_size" => 2, "has_mask" => true),
        "augmentation" => Dict{String,Any}("processing_unit" => unit),
        "learning" => Dict{String,Any}(
            "test_train_validation" => [0.6, 0.2, 0.2],
            "shuffle" => true,
            "patch_size" => [8, 8, 8],
            "patch_probabilistic_oversampling" => oversampling,
            "oversampling_probability" => 0.5,
            "metric" => "dice",
            "largest_connected_component" => lcc,
            "n_lcc" => 1,
        ),
        "model" => Dict{String,Any}(
            "optimizer_name" => "Adam",
            "num_epochs" => 2,
            "loss_function_name" => "dice",
        ),
    )
end

# the pipeline prints every batch and every patch
quiet(f) = redirect_stdout(f, devnull)

@testset "pipeline on synthetic spheres" begin
    mktempdir() do dir
        h5path = write_synthetic_spheres(joinpath(dir, "spheres.hdf5"))

        @testset "main_loop on the CPU, patch oversampling $oversampling" for oversampling in (false, true)
            cfgpath = joinpath(dir, "config_$oversampling.json")
            open(io -> print(io, JSON.json(synthetic_config("CPU"; oversampling=oversampling))), cfgpath, "w")
            tstate = quiet(() -> PIPE.main_loop(h5path, cfgpath, 42))
            @test tstate isa Lux.Training.TrainState
            @test MLDataDevices.get_device(tstate.parameters) isa MLDataDevices.CPUDevice
            @test tstate.step == 6                  # 2 epochs of 3 batches of 2 volumes
            @test all(isfinite, tstate.parameters.layer_1.weight)
        end

        h5open(h5path, "r") do h5
            cfg = synthetic_config("CPU")
            rng = Xoshiro(42)
            splits = PIPE.proc_hdf5(h5, cfg, rng)
            model = PIPE.create_segmentation_model(2, 1)
            loss = PIPE.get_loss_function("dice")
            tstate = PIPE.initialize_train_state(rng, model, PIPE.get_optimiser("adam"))
            validate(c, ts) = quiet(() -> PIPE.evaluate_validation(splits["validation"], h5, model, ts, loss, c, 2))

            @test length.((splits["train"], splits["validation"], splits["test"])) == (6, 2, 2)

            dice_before, loss_before = validate(cfg, tstate)
            tstate = quiet(() -> PIPE.epoch_loop(3, splits["train"], splits["validation"], h5, model, tstate, cfg, loss, 2))
            dice_after, loss_after = validate(cfg, tstate)

            @testset "training and validation on the CPU" begin
                @test 0 <= dice_before <= 1
                @test 0 <= dice_after <= 1
                @test loss_after < loss_before
                @test dice_after ≈ 1 - loss_after atol = 1.0e-5
            end

            # patches, inference, stitching, with and without the largest component
            function test_half(c, ts)
                quiet() do
                    x, y, _ = PIPE.fetch_and_preprocess_data([splits["test"][1]], h5, c)
                    logits, _ = PIPE.infer_model(ts, model, x)
                    no_lcc = deepcopy(c)
                    no_lcc["learning"]["largest_connected_component"] = false
                    prob, _, _ = PIPE.evaluate_patches(x, y, ts, model, no_lcc)
                    means, _, metrics = PIPE.evaluate_patches(x, y, ts, model, c)
                    pred, metric = PIPE.process_results_test(means, metrics, Array(y), c)
                    (x=x, logits=logits, prob=prob[1], pred=pred, metric=metric)
                end
            end
            cpu_half = test_half(cfg, tstate)

            @testset "patch inference and largest component on the CPU" begin
                @test cpu_half.x isa Array
                @test size(cpu_half.prob) == (16, 16, 16, 2, 1)
                @test all(p -> 0 <= p <= 1, cpu_half.prob)
                @test size(cpu_half.pred) == (16, 16, 16, 2, 1)
                @test all(v -> v == 0 || v == 1, cpu_half.pred)
                @test sort(collect(keys(cpu_half.metric))) == [0, 1]
                @test all(v -> 0 <= v <= 1, values(cpu_half.metric))
            end

            @testset "inference half on the GPU with CPU-trained parameters" begin
                gpu = PIPE.functional_gpu_device()
                if gpu === nothing
                    @info "No functional GPU package is loaded; GPU pipeline tests skipped"
                    @test_skip "no functional GPU backend"
                else
                    @info "GPU pipeline tests on $(typeof(gpu).name.name)"
                    gcfg = synthetic_config("GPU")
                    gstate = Lux.Training.TrainState(model, gpu(tstate.parameters), gpu(tstate.states), PIPE.get_optimiser("adam"))
                    gpu_half = test_half(gcfg, gstate)
                    @test MLDataDevices.get_device(gpu_half.x) isa typeof(gpu)
                    @test MLDataDevices.get_device(gpu_half.logits) isa typeof(gpu)
                    @test maximum(abs.(Array(gpu_half.logits) .- cpu_half.logits)) <= 1.0f-3
                    @test maximum(abs.(gpu_half.prob .- cpu_half.prob)) <= 1.0f-4
                    # a probability within rounding of 0.5 may land on the other side
                    @test count(gpu_half.pred .!= cpu_half.pred) <= 0.01 * length(cpu_half.pred)
                    @test all(abs(gpu_half.metric[k] - cpu_half.metric[k]) <= 0.01 for k in keys(cpu_half.metric))
                    dice_gpu, loss_gpu = validate(gcfg, gstate)
                    @test abs(dice_gpu - dice_after) <= 1.0e-4
                    @test abs(loss_gpu - loss_after) <= 1.0e-4
                end
            end
        end
    end
end
