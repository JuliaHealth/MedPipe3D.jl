# test/test_losses_metrics.jl
# dice_loss, evaluate_metric, calculate_accuracy, get_loss_function and
# get_optimiser, with answers computed by hand. Arrays are (X, Y, Z, C, N).

using Zygote

# Logits that the sigmoid turns into 0 or 1 to seven digits.
hard_logits(mask) = ifelse.(mask, 20.0f0, -20.0f0)

@testset "losses and metrics" begin
    # Two boxes in a 6x6x6 volume: 27 voxels each, 18 shared.
    truth = falses(6, 6, 6)
    truth[1:3, 1:3, 1:3] .= true
    pred = falses(6, 6, 6)
    pred[2:4, 1:3, 1:3] .= true
    dice = 2 * 18 / (27 + 27)                               # 2/3

    as5d(a) = reshape(a, size(a)..., 1, 1)

    @testset "dice_loss, one channel" begin
        @test dice_loss(as5d(hard_logits(pred)), as5d(Float32.(truth))) ≈ 1 - dice atol = 1.0e-5
        @test dice_loss(as5d(hard_logits(truth)), as5d(Float32.(truth))) ≈ 0 atol = 1.0e-5
        @test dice_loss(as5d(hard_logits(.!truth)), as5d(Float32.(truth))) ≈ 1 atol = 1.0e-5
        # logits of 0 are probability 0.5 everywhere: 2 * 13.5 / (108 + 27)
        @test dice_loss(zeros(Float32, 6, 6, 6, 1, 1), as5d(Float32.(truth))) ≈ 1 - 27 / 135 atol = 1.0e-5
        # integer labels, as the HDF5 files hold them, give the same value in the type of the prediction
        loss = dice_loss(as5d(hard_logits(pred)), as5d(UInt32.(truth)))
        @test loss isa Float32
        @test loss ≈ 1 - dice atol = 1.0e-5
        @test_throws ErrorException dice_loss(zeros(Float32, 6, 6, 6, 1, 1), zeros(Float32, 5, 6, 6, 1, 1))
    end

    # two output channels: background and foreground
    logits2 = cat(as5d(hard_logits(.!pred)), as5d(hard_logits(pred)); dims = 4)
    onehot = Float32.(cat(as5d(.!truth), as5d(truth); dims = 4))
    labels = as5d(UInt32.(truth))
    # background: 189 predicted, 189 true, 180 shared
    dice_bg = 2 * 180 / (189 + 189)

    @testset "dice_loss, two channels" begin
        expected = 1 - (dice_bg + dice) / 2
        @test dice_loss(logits2, onehot) ≈ expected atol = 1.0e-5
        # single-channel class indices are compared channel by channel with class c - 1
        @test dice_loss(logits2, labels) ≈ expected atol = 1.0e-5
        @test dice_loss(logits2, Float32.(labels)) ≈ expected atol = 1.0e-5
        @test_throws ErrorException dice_loss(logits2, zeros(Float32, 6, 6, 6, 3, 1))
    end

    @testset "dice_loss has a gradient" begin
        x = randn(Xoshiro(1), Float32, 6, 6, 6, 2, 1)
        g = Zygote.gradient(p -> dice_loss(p, labels), x)[1]
        @test size(g) == size(x)
        @test all(isfinite, g)
        @test any(!iszero, g)
    end

    @testset "evaluate_metric dice" begin
        m = evaluate_metric(logits2, onehot, "dice")
        @test m isa Dict{Int,Float64}
        @test sort(collect(keys(m))) == [0, 1]                # class indices start at 0
        @test m[0] ≈ dice_bg atol = 1.0e-5
        @test m[1] ≈ dice atol = 1.0e-5
        @test evaluate_metric(logits2, labels, "dice") == m
        @test evaluate_metric(logits2, Float32.(labels), "dice") == m
        # the loss is one minus the mean of the per-class values
        @test dice_loss(logits2, labels) ≈ 1 - (m[0] + m[1]) / 2 atol = 1.0e-5
        @test_throws ErrorException evaluate_metric(logits2, zeros(Float32, 6, 6, 6, 3, 1), "dice")
    end

    @testset "evaluate_metric accuracy" begin
        # 18 voxels differ between the two boxes: 216 - 18 are classified the same
        m = evaluate_metric(logits2, onehot, "accuracy")
        @test collect(keys(m)) == [0]
        @test m[0] ≈ (216 - 18) / 216
        @test calculate_accuracy(logits2, onehot) ≈ (216 - 18) / 216
        @test calculate_accuracy(onehot, onehot) == 1.0
    end

    @testset "evaluate_metric rejects an unknown name" begin
        @test_throws ArgumentError evaluate_metric(logits2, onehot, "iou")
    end

    @testset "get_loss_function" begin
        @test get_loss_function("dice") === dice_loss
        @test get_loss_function("Dice") === dice_loss          # the name is lowercased
        a = Float32[1 2; 3 4]
        b = Float32[1 0; 0 0]
        @test get_loss_function("l1")(a, b) ≈ (0 + 2 + 3 + 4) / 4
        @test get_loss_function("mae")(a, b) ≈ (0 + 2 + 3 + 4) / 4
        @test get_loss_function("l2")(a, b) ≈ (0 + 4 + 9 + 16) / 4
        @test get_loss_function("MSE")(a, b) ≈ (0 + 4 + 9 + 16) / 4
        @test get_loss_function("crossentropy") isa Lux.CrossEntropyLoss
        @test_throws ErrorException get_loss_function("focal")
    end

    @testset "get_optimiser" begin
        expected = Dict(
            "descent" => Optimisers.Descent, "momentum" => Optimisers.Momentum,
            "nesterov" => Optimisers.Nesterov, "rprop" => Optimisers.Rprop,
            "rmsprop" => Optimisers.RMSProp, "adam" => Optimisers.Adam,
            "radam" => Optimisers.RAdam, "adamax" => Optimisers.AdaMax,
            "oadam" => Optimisers.OAdam, "adagrad" => Optimisers.AdaGrad,
            "adadelta" => Optimisers.AdaDelta, "amsgrad" => Optimisers.AMSGrad,
            "nadam" => Optimisers.NAdam, "adamw" => Optimisers.AdamW,
            "adabelief" => Optimisers.AdaBelief, "lion" => Optimisers.Lion,
        )
        for (name, T) in expected
            @test get_optimiser(name) isa T
            @test get_optimiser(uppercase(name)) isa T
        end
        # every optimiser comes with the defaults of Optimisers.jl
        @test get_optimiser("adam").eta == Optimisers.Adam().eta
        @test_throws ErrorException get_optimiser("lbfgs")
    end

    @testset "create_segmentation_model" begin
        model = create_segmentation_model(3, 2)
        ps, st = Lux.setup(Xoshiro(1), model)
        x = rand(Xoshiro(2), Float32, 8, 8, 8, 2, 2)
        y, _ = Lux.apply(model, x, ps, st)
        @test size(y) == (8, 8, 8, 3, 2)                       # same grid, one channel per class
        @test eltype(y) == Float32
    end
end
