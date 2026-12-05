# test/test_spatial_metadata.jl
# Spacing, origin and direction on the way through MedPipe3D:
#
#   NIfTI files (MedImages) -> batch_main -> HDF5 attributes -> load_images_from_hdf5
#     -> convert_hdf5_to_medimages -> NIfTI files -> MedImages.load_image
#   and  HDF5 -> evaluate_test_set_test -> prediction saved as a MedImage in the HDF5 file.
#
# Each volume carries one marker voxel. Its world coordinate,
# origin + direction * (spacing .* (index - 1)), must be the same at every stage,
# whatever cropping or padding did to the index and the origin.
#
# The directions used here are axis-aligned without a permutation (identity and
# a flip of x and y). MedImages.crop_mi and MedImages.pad_mi move the origin
# with the diagonal of the direction matrix only, so a rotated or oblique image
# gets a wrong origin from them; that belongs to MedImages and is not tested here.

const MARKER = (4, 7, 9)

"Write `n` patients of one 16x14x12 image and mask each, with a marker voxel of 100 at MARKER."
function write_marker_dataset(root; n = 3, spacing, origin, direction)
    for p in 1:n
        voxels = 0.01f0 .* rand(Xoshiro(p), Float32, 16, 14, 12)
        voxels[MARKER...] = 100
        mask = zeros(Float32, 16, 14, 12)
        mask[MARKER...] = 1
        for (folder, data) in (("Images", voxels), ("Masks", mask))
            dir = mkpath(joinpath(root, "patient_0$p", folder))
            mi = medimage_from_array(data; spacing = spacing, origin = (origin[1] + 10p, origin[2], origin[3]), direction = direction)
            quiet(() -> create_nii_from_medimage(mi, joinpath(dir, "scan.nii.gz")))
        end
    end
    return root
end

marker_world(p, spacing, origin, direction) =
    world_coordinate(MARKER, (origin[1] + 10p, origin[2], origin[3]), spacing, direction)

@testset "spatial metadata" begin
    spacing = (0.75, 1.25, 2.5)                 # exact in Float32: a NIfTI header stores pixdim as Float32
    origin = (-12.5, 30.25, 100.0)
    directions = [
        "identity" => (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        "x and y flipped" => (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0),
    ]

    @testset "direction: $label" for (label, direction) in directions
        mktempdir() do dir
            root = write_marker_dataset(joinpath(dir, "patients"); spacing, origin, direction)

            @testset "target size $target" for target in ("avg", [12, 12, 12], [20, 20, 20])
                cfg = pipeline_config()
                cfg["data"]["resampling"]["target_size"] = target
                h5path = joinpath(dir, "data_$(join(target)).h5")
                quiet(() -> batch_main(root, h5path, write_config(dir, cfg)))
                final_size = target == "avg" ? (16, 14, 12) : Tuple(target)

                # --- attributes in the HDF5 file
                h5open(h5path, "r") do h5
                    @test sort(collect(keys(h5))) == ["patient_01", "patient_02", "patient_03"]
                    for p in 1:3, kind in ("images", "masks")
                        data = read(h5["patient_0$p/$kind/data"])
                        meta = read_metadata(h5["patient_0$p/$kind/metadata/patient_0$(p)_1"])
                        @test size(data) == (final_size..., 1)

                        # what the source file had
                        @test meta["spacing_org"] == collect(spacing)
                        @test meta["origin_org"] == [origin[1] + 10p, origin[2], origin[3]]
                        @test meta["direction_org"] == collect(direction)
                        @test meta["shape_org"] == [16, 14, 12]
                        @test meta["type_org"] == "CT_type"
                        @test endswith(meta["file_path"], joinpath("patient_0$p", kind == "images" ? "Images" : "Masks", "scan.nii.gz"))

                        # what the stored array has
                        @test meta["spacing_final"] == collect(spacing)
                        @test meta["direction_final"] == collect(direction)
                        @test meta["shape_final"] == collect(final_size)
                        idx = Tuple(argmax(data[:, :, :, 1]))
                        @test world_coordinate(idx, meta["origin_final"], meta["spacing_final"], meta["direction_final"]) ≈
                              marker_world(p, spacing, origin, direction)
                        if target == "avg"
                            @test idx == MARKER
                            @test meta["origin_final"] == meta["origin_org"]
                        else
                            @test idx != MARKER
                            @test meta["origin_final"] != meta["origin_org"]
                        end
                    end
                end

                # --- the reader returns the same metadata next to each channel
                images, image_meta, masks, mask_meta = load_images_from_hdf5(h5path)
                @test length(images) == 3
                @test length(masks) == 3
                @test size(images[1][1][1]) == final_size
                @test image_meta[2][1][1]["spacing_final"] == collect(spacing)
                @test image_meta[2][1][1]["name"] == "patient_02_1"
                @test mask_meta[3][1][1]["direction_final"] == collect(direction)

                # --- NIfTI export
                out = mkpath(joinpath(dir, "export_$(join(target))"))
                quiet(() -> convert_hdf5_to_medimages(h5path, out))
                @test sort(readdir(out)) == sort(["patient_0$(p)_1_$(kind)_after.nii.gz" for p in 1:3 for kind in ("image", "mask")])
                for p in 1:3
                    stored = h5open(f -> read(f["patient_0$p/images/data"]), h5path, "r")
                    exported = MedImages.load_image(joinpath(out, "patient_0$(p)_1_image_after.nii.gz"))
                    @test exported.voxel_data == stored[:, :, :, 1]
                    @test collect(exported.spacing) == collect(spacing)
                    @test all(isapprox.(exported.direction, direction; atol = 1.0e-6))
                    idx = Tuple(argmax(exported.voxel_data))
                    @test world_coordinate(idx, exported.origin, exported.spacing, exported.direction) ≈
                          marker_world(p, spacing, origin, direction)

                    mask = MedImages.load_image(joinpath(out, "patient_0$(p)_1_mask_after.nii.gz"))
                    @test sum(mask.voxel_data) == 1
                    @test Tuple(argmax(mask.voxel_data)) == idx
                    @test mask.origin == exported.origin
                end
            end

            @testset "resampling to a set spacing" begin
                cfg = pipeline_config()
                cfg["data"]["resampling"]["strategy"] = "set"
                cfg["data"]["resampling"]["target_spacing"] = [1.5, 2.5, 2.5]
                h5path = joinpath(dir, "resampled.h5")
                quiet(() -> batch_main(root, h5path, write_config(dir, cfg)))
                h5open(h5path, "r") do h5
                    meta = read_metadata(h5["patient_01/images/metadata/patient_01_1"])
                    @test meta["spacing_org"] == collect(spacing)
                    @test meta["spacing_final"] == [1.5, 2.5, 2.5]
                    @test meta["origin_final"] == meta["origin_org"]         # resampling keeps the first voxel in place
                    @test meta["direction_final"] == collect(direction)
                    @test meta["shape_final"] == [8, 7, 12]                  # physical extent / new spacing
                    @test size(h5["patient_01/images/data"]) == (8, 7, 12, 1)
                end
            end

            @testset "average and median spacing of equal images change nothing" begin
                for strategy in ("avg", "median")
                    cfg = pipeline_config()
                    cfg["data"]["resampling"]["strategy"] = strategy
                    h5path = joinpath(dir, "$strategy.h5")
                    quiet(() -> batch_main(root, h5path, write_config(dir, cfg)))
                    h5open(h5path, "r") do h5
                        meta = read_metadata(h5["patient_03/images/metadata/patient_03_1"])
                        @test meta["spacing_final"] == collect(spacing)
                        @test meta["shape_final"] == [16, 14, 12]
                        @test meta["origin_final"] == meta["origin_org"]
                    end
                end
            end

            @testset "prediction saved by evaluate_test_set_test" begin
                cfg = pipeline_config()
                cfg["data"]["resampling"]["target_size"] = [12, 12, 12]
                h5path = joinpath(dir, "predict.h5")
                quiet(() -> batch_main(root, h5path, write_config(dir, cfg)))

                model = create_segmentation_model(2, 1)
                tstate = initialize_train_state(Xoshiro(1), model, get_optimiser("adam"))
                h5open(h5path, "r+") do h5
                    metrics, stds = quiet(() -> evaluate_test_set_test(["patient_02"], h5, model, tstate, cfg))
                    @test length(metrics) == 1
                    @test sort(collect(keys(metrics[1]))) == [0, 1]
                    @test all(v -> 0 <= v <= 1, values(metrics[1]))
                    @test size(stds[1]) == (12, 12, 12, 2, 1)

                    @test haskey(h5, "test_predictions")
                    name = only(keys(h5["test_predictions"]))
                    prediction = MedImages.load_med_image(h5, "test_predictions", name)
                    source = read_metadata(h5["patient_02/images/metadata/patient_02_1"])
                    # the prediction lies on the grid of the stored (cropped) array, not of the source file
                    @test size(prediction.voxel_data) == (12, 12, 12, 2, 1)
                    @test collect(prediction.spacing) == source["spacing_final"]
                    @test collect(prediction.origin) == source["origin_final"]
                    @test collect(prediction.direction) == source["direction_final"]
                    @test collect(prediction.origin) != source["origin_org"]
                    @test prediction.image_type == MedImages.CT_type
                end
            end
        end
    end

    @testset "final_spatial_metadata falls back to the source image" begin
        source = medimage_from_array(zeros(Float32, 4, 4, 4); spacing = (2.0, 2.0, 3.0), origin = (1.0, 2.0, 3.0))
        @test final_spatial_metadata(Dict(), source) == (source.origin, source.spacing, source.direction)
        meta = Dict("origin_final" => [5.0, 6.0, 7.0], "spacing_final" => [1.0, 1.0, 1.5])
        @test final_spatial_metadata(meta, source) == ((5.0, 6.0, 7.0), (1.0, 1.0, 1.5), source.direction)
    end

    @testset "save_to_hdf5 checks its arguments" begin
        mktempdir() do dir
            x = zeros(Float32, 4, 4, 4, 1, 2)
            meta = [Dict{String,Any}("name" => "a_1"), Dict{String,Any}("name" => "b_1")]
            path = joinpath(dir, "x.h5")
            @test_throws ErrorException save_to_hdf5(x, meta, x, meta, path, ["a"])                 # one name for two volumes
            @test_throws ErrorException save_to_hdf5(x, meta, x, meta, path, ["a", "a"])            # duplicate names
            @test_throws ErrorException save_to_hdf5(x, meta, x[:, :, :, :, 1:1], meta, path, ["a", "b"])
            @test save_to_hdf5(x, meta, x, meta, path, ["a", "b"]) == path
            h5open(path, "r") do h5
                @test sort(collect(keys(h5))) == ["a", "b"]
                @test read_metadata(h5["b/masks/metadata/b_1"]) == Dict("name" => "b_1")
            end
        end
    end

    @testset "print_hdf5_contents lists groups, datasets and attributes" begin
        mktempdir() do dir
            path = write_sphere_hdf5(joinpath(dir, "tree.h5"); n = 2, s = 4, data_split = ["train", "test"])
            text = mktemp() do tmp, io
                redirect_stdout(() -> print_hdf5_contents(path), io)
                close(io)
                read(tmp, String)
            end
            @test occursin("- Group: /", text)
            @test occursin("- Group: 1", text)
            @test occursin("- Dataset: data", text)
            @test occursin("Shape: (4, 4, 4, 1)", text)
            @test occursin("Attribute: data_split = test", text)
        end
    end
end
