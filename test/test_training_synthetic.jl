# test/test_training_synthetic.jl
# main_loop and its options on ten synthetic 16³ volumes: the seed, the number
# of epochs, a custom loss, early stopping in both config forms, cross-validation,
# and saving a model and training on from the saved state. CPU only.
#
# With batch_size 2 and a 6/2/2 split one epoch is 3 training steps, so
# `tstate.step` tells how many batches a run trained on.

@testset "training on synthetic spheres" begin
    mktempdir() do dir
        h5path = write_sphere_hdf5(joinpath(dir, "spheres.h5"))
        train(cfg; seed = 42, loss = nothing) = quiet(() -> main_loop(h5path, write_config(dir, cfg), seed, loss))

        @testset "initialize_train_state" begin
            model = create_segmentation_model(2, 1)
            a = initialize_train_state(Xoshiro(1), model, get_optimiser("adam"))
            b = initialize_train_state(Xoshiro(1), model, get_optimiser("adam"))
            c = initialize_train_state(Xoshiro(2), model, get_optimiser("adam"))
            @test a isa Lux.Training.TrainState
            @test a.step == 0
            @test MLDataDevices.get_device(a.parameters) isa MLDataDevices.CPUDevice
            @test a.parameters == b.parameters
            @test a.parameters != c.parameters
        end

        @testset "the seed fixes the run" begin
            cfg = pipeline_config(learning__shuffle = true)
            a = train(cfg)
            b = train(cfg)
            c = train(cfg; seed = 43)
            @test a.step == 3
            @test a.parameters == b.parameters
            @test a.parameters != c.parameters
            @test all(isfinite, a.parameters.layer_1.weight)
        end

        @testset "number of epochs" begin
            @test train(pipeline_config(model__num_epochs = 2)).step == 6
            @test train(pipeline_config(model__num_epochs = "2")).step == 6     # a string is parsed
            cfg = pipeline_config()
            delete!(cfg["model"], "num_epochs")
            @test train(cfg).step == 30                                         # the default is 10 epochs
        end

        @testset "training lowers the Dice loss" begin
            h5open(h5path, "r") do h5
                cfg = pipeline_config()
                splits = proc_hdf5(h5, cfg, Xoshiro(42))
                model = create_segmentation_model(2, 1)
                loss = get_loss_function("dice")
                tstate = initialize_train_state(Xoshiro(42), model, get_optimiser("adam"))
                x, y, _ = quiet(() -> fetch_and_preprocess_data(splits["train"], h5, cfg))
                before = loss(first(infer_model(tstate, model, x)), y)
                tstate = quiet(() -> epoch_loop(4, splits["train"], splits["validation"], h5, model, tstate, cfg, loss, 2))
                after = loss(first(infer_model(tstate, model, x)), y)
                @test tstate.step == 12
                @test after < before
            end
        end

        @testset "custom loss function" begin
            # pushes every logit to zero; the loss named in the config is not looked up
            flat_loss(y_pred, y) = sum(abs2, y_pred) / length(y_pred)
            cfg = pipeline_config(model__loss_function_name = "no such loss", model__num_epochs = 3)
            @test_throws ErrorException train(cfg)
            custom = train(cfg; loss = flat_loss)
            @test custom.step == 9
            dice = train(pipeline_config(model__num_epochs = 3))
            @test custom.parameters != dice.parameters

            h5open(h5path, "r") do h5
                x, y, _ = quiet(() -> fetch_and_preprocess_data(["0"], h5, cfg))
                model = create_segmentation_model(2, 1)
                untrained = initialize_train_state(Xoshiro(42), model, get_optimiser("adam"))
                @test flat_loss(first(infer_model(custom, model, x)), y) < flat_loss(first(infer_model(untrained, model, x)), y)
            end
        end

        @testset "check_early_stopping" begin
            check(args...) = quiet(() -> check_early_stopping(args...))
            nested = Dict("model" => Dict("early_stopping" => Dict("enabled" => true, "patience" => 2, "min_delta" => 0.1)))
            @test check(0.5, 1.0, nested, 0) == (0.5, 0, false)      # better by more than min_delta: new best, counter reset
            @test check(0.95, 1.0, nested, 0) == (1.0, 1, false)     # better by less than min_delta counts as no improvement
            @test check(0.95, 1.0, nested, 1) == (1.0, 2, true)      # counter reaches patience
            @test check(0.5, Inf, nested, 3) == (0.5, 0, false)      # the first value always becomes the best

            legacy = Dict("model" => Dict("early_stopping" => true, "early_stopping_min_delta" => 0.1, "patience" => 1))
            @test check(0.95, 1.0, legacy, 0) == (1.0, 1, true)

            defaults = Dict("model" => Dict())                       # min_delta 0.001, patience 5
            @test check(0.9995, 1.0, defaults, 3) == (1.0, 4, false)
            @test check(0.9995, 1.0, defaults, 4) == (1.0, 5, true)
            @test check(0.99, 1.0, defaults, 4) == (0.99, 0, false)

            @test check(Float32[], 1.0, nested, 1) == (1.0, 1, false)   # nothing to compare
        end

        @testset "early stopping stops main_loop" begin
            # The check runs after every batch. With min_delta = 10 no batch after the
            # first counts as an improvement, so patience = 1 stops at the second batch.
            flat = pipeline_config(model__num_epochs = 5, model__early_stopping = true,
                model__early_stopping_min_delta = 10.0, model__patience = 1)
            @test train(flat).step == 2

            nested = pipeline_config(model__num_epochs = 5,
                model__early_stopping = Dict("enabled" => true, "patience" => 1, "min_delta" => 10.0))
            @test train(nested).step == 2

            # patience 4: the first batch sets the best value, the next four do not improve on it
            patient = pipeline_config(model__num_epochs = 5,
                model__early_stopping = Dict("enabled" => true, "patience" => 4, "min_delta" => 10.0))
            @test train(patient).step == 5

            off = pipeline_config(model__num_epochs = 2, model__early_stopping = Dict("enabled" => false))
            @test train(off).step == 6
            @test train(pipeline_config(model__num_epochs = 2, model__early_stopping = false)).step == 6

            bad = pipeline_config(model__early_stopping = true, model__early_stopping_metric = "val_dice")
            @test_throws ErrorException train(bad)
        end

        @testset "cross-validation" begin
            # train and validation groups (8) are shuffled and cut into folds; every
            # fold starts from fresh parameters and the state of the last fold is returned
            cfg = pipeline_config(learning__n_cross_val = true, learning__n_folds = 2)
            tstate = train(cfg)
            @test tstate isa Lux.Training.TrainState
            @test tstate.step == 2                           # 4 training groups in the last fold
            @test train(cfg).parameters == tstate.parameters

            cfg4 = pipeline_config(learning__n_cross_val = true, learning__n_folds = 4)
            @test train(cfg4).step == 3                      # 6 training groups in the last fold
        end

        @testset "save_model, load, resume" begin
            cfg = pipeline_config()
            tstate = train(cfg)
            cfg["model"]["save_path"] = joinpath(dir, "checkpoints", "run1")     # directory is created, .jld2 appended
            path = quiet(() -> save_model(tstate, cfg))
            @test path == abspath(joinpath(dir, "checkpoints", "run1.jld2"))
            @test isfile(path)

            saved = JLD2.load(path)
            @test sort(collect(keys(saved))) == ["config", "saved_at", "tstate"]
            @test saved["config"]["model"]["optimizer_name"] == "Adam"
            @test DateTime(saved["saved_at"]) <= now()
            restored = saved["tstate"]
            @test restored isa Lux.Training.TrainState
            @test restored.step == tstate.step == 3
            @test restored.parameters == tstate.parameters
            @test restored.states == tstate.states

            h5open(h5path, "r") do h5
                # the restored state predicts what the original predicts
                x, y, _ = quiet(() -> fetch_and_preprocess_data(["9"], h5, cfg))
                model = create_segmentation_model(2, 1)
                @test first(infer_model(restored, restored.model, x)) == first(infer_model(tstate, model, x))

                # and training continues from it, optimiser state included
                splits = proc_hdf5(h5, cfg, Xoshiro(42))
                loss = get_loss_function("dice")
                resumed = quiet(() -> epoch_loop(1, splits["train"], splits["validation"], h5, restored.model, restored, cfg, loss, 2))
                straight = quiet(() -> epoch_loop(1, splits["train"], splits["validation"], h5, model, tstate, cfg, loss, 2))
                @test resumed.step == 6
                @test resumed.parameters.layer_1.weight ≈ straight.parameters.layer_1.weight
            end

            # a path that already ends in .jld2 is used as it is; without a path the file goes to the working directory
            cfg["model"]["save_path"] = joinpath(dir, "again.jld2")
            @test quiet(() -> save_model(tstate, cfg)) == abspath(joinpath(dir, "again.jld2"))
            cd(dir) do
                @test basename(quiet(() -> save_model(tstate, Dict()))) == "model_checkpoint.jld2"
                @test isfile("model_checkpoint.jld2")
            end
        end

        @testset "single_train_step! accepts only Zygote" begin
            model = create_segmentation_model(2, 1)
            tstate = initialize_train_state(Xoshiro(1), model, get_optimiser("adam"))
            x = rand(Xoshiro(2), Float32, 8, 8, 8, 1, 1)
            y = UInt32.(rand(Xoshiro(3), Bool, 8, 8, 8, 1, 1))
            y_pred, loss, stats, next = single_train_step!(ADTypes.AutoZygote(), dice_loss, (x, y), tstate)
            @test size(y_pred) == (8, 8, 8, 2, 1)
            @test 0 <= loss <= 1
            @test next.step == 1
            @test_throws ErrorException single_train_step!(ADTypes.AutoForwardDiff(), dice_loss, (x, y), tstate)
        end
    end
end
