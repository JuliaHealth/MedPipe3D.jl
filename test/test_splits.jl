# test/test_splits.jl
# Train / validation / test splits: proc_hdf5 and the three sources it tries in
# order (a split JSON, the data_split attribute, ratios), and k_fold_split.

@testset "splits" begin
    mktempdir() do dir
        plain = write_sphere_hdf5(joinpath(dir, "plain.h5"); n = 10, s = 8)
        function learning(; kw...)
            section = Dict{String,Any}("test_train_validation" => [0.6, 0.2, 0.2])
            for (k, v) in kw
                section[string(k)] = v
            end
            return Dict{String,Any}("learning" => section)
        end

        @testset "ratios" begin
            h5open(plain, "r") do h5
                split = proc_hdf5(h5, learning(), Xoshiro(1))
                # groups are sorted by name and cut in the order train, validation, test
                @test split["train"] == ["0", "1", "2", "3", "4", "5"]
                @test split["validation"] == ["6", "7"]
                @test split["test"] == ["8", "9"]

                # ratios that do not sum to 1 are normalised
                split = proc_hdf5(h5, learning(; test_train_validation = [8, 1, 1]), Xoshiro(1))
                @test length.((split["train"], split["validation"], split["test"])) == (8, 1, 1)

                # a string is accepted, as the old configs wrote it
                split = proc_hdf5(h5, learning(; test_train_validation = "(0.5, 0.3, 0.2)"), Xoshiro(1))
                @test length.((split["train"], split["validation"], split["test"])) == (5, 3, 2)

                # shuffle uses the rng: the same seed gives the same split, and every group is used once
                a = proc_hdf5(h5, learning(; shuffle = true), Xoshiro(42))
                b = proc_hdf5(h5, learning(; shuffle = true), Xoshiro(42))
                c = proc_hdf5(h5, learning(; shuffle = true), Xoshiro(43))
                @test a == b
                @test a != c
                @test sort(vcat(a["train"], a["validation"], a["test"])) == string.(0:9)
                @test length.((a["train"], a["validation"], a["test"])) == (6, 2, 2)

                @test_throws ErrorException proc_hdf5(h5, learning(; test_train_validation = [0, 0, 0]), Xoshiro(1))
            end
        end

        @testset "parse_split_ratios" begin
            @test parse_split_ratios((0.6, 0.2, 0.2)) == [0.6, 0.2, 0.2]
            @test parse_split_ratios([6, 2, 2]) == [6.0, 2.0, 2.0]
            @test parse_split_ratios("0.5,0.25,0.25") == [0.5, 0.25, 0.25]
            @test_throws ErrorException parse_split_ratios(0.6)
        end

        @testset "data_split attribute" begin
            assigned = vcat(fill("train", 5), fill("validation", 2), fill("val", 1), fill("test", 1), fill("holdout", 1))
            marked = write_sphere_hdf5(joinpath(dir, "marked.h5"); n = 10, s = 8, data_split = assigned)
            h5open(marked, "r") do h5
                @test read_data_split("0", h5) == "train"
                # the attribute wins over the ratios
                split = proc_hdf5(h5, learning(; test_train_validation = [0.1, 0.1, 0.8]), Xoshiro(1))
                @test split["validation"] == ["5", "6", "7"]     # "val" counts as validation
                @test split["test"] == ["8"]
                @test split["train"] == ["0", "1", "2", "3", "4", "9"]   # an unknown value goes to train
            end
            h5open(plain, "r") do h5
                @test read_data_split("0", h5) === nothing
                @test split_from_metadata(string.(0:9), h5) === nothing
            end
        end

        @testset "split JSON" begin
            json = joinpath(dir, "split.json")
            open(io -> print(io, JSON.json(Dict("train" => ["0", "1"], "val" => ["2"], "test" => "3"))), json, "w")
            h5open(plain, "r") do h5
                split = proc_hdf5(h5, learning(; Train_Val_Test_JSON = json), Xoshiro(1))
                @test split["validation"] == ["2"]
                @test split["test"] == ["3"]
                # a group no pattern matches goes to train
                @test split["train"] == ["0", "1", "4", "5", "6", "7", "8", "9"]
            end
            # a pattern matches the group name or the file_path attribute
            byfile = joinpath(dir, "byfile.h5")
            h5open(byfile, "w") do h5
                for (name, file) in (("a", "/data/site1/p1.nii.gz"), ("b", "/data/site2/p2.nii.gz"))
                    g = create_group(h5, name)
                    meta = create_group(create_group(create_group(g, "images"), "metadata"), "0")
                    write_attribute(meta, "file_path", file)
                end
            end
            h5open(byfile, "r") do h5
                @test read_file_path("a", h5) == "/data/site1/p1.nii.gz"
                split = split_from_json(["a", "b"], h5, Dict("train" => ["site1"], "valid" => ["site2"]))
                @test split == Dict("train" => ["a"], "validation" => ["b"], "test" => String[])
            end
        end

        @testset "an HDF5 file without groups" begin
            empty = joinpath(dir, "empty.h5")
            h5open(f -> (f["scalar"] = 1), empty, "w")
            h5open(empty, "r") do h5
                @test_throws ErrorException proc_hdf5(h5, learning(), Xoshiro(1))
            end
        end
    end

    @testset "k_fold_split" begin
        groups = string.(1:7)
        rng = Xoshiro(1)
        folds = [k_fold_split(groups, 3, fold, rng) for fold in 1:3]
        # the validation parts are disjoint and cover every group; the remainder goes to the first folds
        @test length.(last.(folds)) == [3, 2, 2]
        @test vcat(last.(folds)...) == groups
        for (train, val) in folds
            @test isempty(intersect(train, val))
            @test sort(vcat(train, val)) == sort(groups)
        end
        # one fold or no data: everything is training data
        @test k_fold_split(groups, 1, 1, rng) == (groups, String[])
        @test k_fold_split(String[], 3, 1, rng) == (String[], String[])
        # a fold index outside 1:n_folds is clamped
        @test k_fold_split(groups, 3, 9, rng) == folds[3]
    end
end
