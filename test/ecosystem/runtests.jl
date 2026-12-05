# test/ecosystem/runtests.jl
# One synthetic dataset through the four Med*3D packages, on the CPU and without a window:
#
#   MedImages   builds image and mask, writes NIfTI, reads it back, reorients, resamples, crops
#   MedPipe3D   builds the HDF5 dataset, trains, predicts the test patient, stores the prediction
#   MedEval3D   scores the predicted mask against the reference mask
#   MedEye3d    loads the image and the predicted mask into its display state
#
# At every hand-off the test compares array size, spacing, origin and direction with the
# values in `source_grid` and `training_grid` below. Those are written out by hand from the
# formulas of the synthetic data; nothing a package returns is used as the expected value.
#
# This file has its own environment (test/ecosystem/Project.toml) and is not part of
# MedPipe3D's Pkg.test(), which would otherwise need MedEye3d's OpenGL dependencies. Run it
# from the repository root, with the sister packages developed into the environment:
#
#     julia --project=test/ecosystem -e 'using Pkg; Pkg.develop([
#         PackageSpec(path = pwd()),
#         PackageSpec(url = "https://github.com/JuliaHealth/MedImages.jl"),
#         PackageSpec(url = "https://github.com/JuliaHealth/MedEval3D.jl"),
#         PackageSpec(url = "https://github.com/JuliaHealth/MedEye3d.jl")]); Pkg.instantiate()'
#     julia --project=test/ecosystem test/ecosystem/runtests.jl
#
# Python: MedImages and MedEye3d use PyCall, Wandb (a MedPipe3D dependency) uses PythonCall.
# Point both at one interpreter (PYTHON, JULIA_PYTHONCALL_EXE, JULIA_CONDAPKG_BACKEND=Null).

const STARTED = time()

using Test

# MedPipe3D first: it loads Wandb (PythonCall) before MedImages (PyCall). The other order
# segfaults when both use one libpython.
using MedPipe3D
using MedImages
using MedEval3D, MedEval3D.BasicStructs, MedEval3D.MainAbstractions
import MedEye3d
import MedEye3d.SegmentationDisplay: loadRegisteredImages
import MedEye3d.StructsManag: getThreeDims
import MedEye3d.DataStructs: DataToScrollDims, FullScrollableDat
import MedEye3d.ForDisplayStructs: StateDataFields, ForWordsDispStruct, CustomDisplayedVoxels,
    DisplayedVoxels, MainMedEye3d
import MedEye3d.DisplayDataManag: depositVoxelArray, retrieveVoxelArray
import MedEye3d.ShadersAndVerticiesForLine: realSpacePoint
import NIfTI
using HDF5, JSON, Random

# The pipeline prints every batch and MedImages prints every file it writes.
quiet(f) = redirect_stdout(f, devnull)

# ───────────────────────────── the synthetic data, by formula ─────────────────────────────

const N_PATIENTS = 5                 # 3 for training, 1 for validation, 1 for testing
const TEST_PATIENT = 5
# No test below depends on how good the model is. Two epochs are 6 optimiser steps; on the
# machine this was written on they give a predicted mask of 432 voxels for a box of 288.
const EPOCHS = 2

# A grid is what the test expects of an array in space. Direction is the 9-tuple MedImages
# stores: the direction matrix row by row, in ITK's LPS world.
grid(size, spacing, origin, direction) = (; size, spacing, origin, direction)

# The source grid: anisotropic spacing (every value exact in Float32, the precision of a
# NIfTI header), an origin away from zero that differs per patient, and y and z running
# against the world axes.
source_grid(p) = grid((32, 20, 12), (0.75, 1.25, 2.5), (-12.5 + 2p, 30.25, 100.0),
    (1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0))

# The three MedImages transforms, with the grid each one must produce:
#
# 1. change_orientation(image, ORIENTATION_RAS) turns the direction into diag(-1, -1, 1). x and
#    z change sign, so both axes are reversed and the origin moves to the far end of both:
#    x: (-12.5 + 2p) + 0.75 * (32 - 1) = 10.75 + 2p,   z: 100 - 2.5 * (12 - 1) = 72.5.
oriented_grid(p) = grid((32, 20, 12), (0.75, 1.25, 2.5), (10.75 + 2p, 30.25, 72.5),
    (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0))
# 2. resample_to_spacing(image, (1.5, 1.25, 2.5), ...) doubles the spacing along x: 32 voxels
#    become 16. The first voxel stays where it is, so origin and direction do not change.
resampled_grid(p) = grid((16, 20, 12), (1.5, 1.25, 2.5), (10.75 + 2p, 30.25, 72.5),
    (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0))
# 3. crop_mi(image, (0, 2, 2), (16, 16, 8), ...) drops 2 voxels at the start of y and of z.
#    The origin moves 2 voxels along both, with the sign of the direction:
#    y: 30.25 - 2 * 1.25 = 27.75,   z: 72.5 + 2 * 2.5 = 77.5.
# This is the grid MedPipe3D trains on and every later step must report.
training_grid(p) = grid((16, 16, 8), (1.5, 1.25, 2.5), (10.75 + 2p, 27.75, 77.5),
    (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0))

const TARGET_SPACING = (1.5, 1.25, 2.5)
const CROP_START = (0, 2, 2)         # 0-based: voxels to skip
const CROP_SIZE = (16, 16, 8)

# Voxel (i, j, k) of the training grid is voxel (34 - 2i, j + 2, 11 - k) of the source grid:
# step 1 maps i to 33 - i and k to 13 - k, step 2 keeps every second voxel along x starting
# with the first, step 3 adds the crop start to j and k.
to_training_grid(source) = [source[34 - 2i, j + 2, 11 - k] for i in 1:16, j in 1:16, k in 1:8]

# The mask is a box whose position depends on the patient. In the training grid the box of
# the test patient (p = 5: source x 13:24, y 10:17, z 5:10) covers x 5:10, y 8:15, z 1:6.
box(p) = ((8 + p):(19 + p), (5 + p):(12 + p), (3 + p % 3):(8 + p % 3))
function source_mask(p)
    bx, by, bz = box(p)
    return Float32[(i in bx) && (j in by) && (k in bz) for i in 1:32, j in 1:20, k in 1:12]
end

# One voxel of every image carries a value no other voxel has. Its position in millimetres
# must not change, whatever a step does to the array and to the metadata.
const MARKER_SOURCE = (20, 9, 6)
const MARKER_TRAINING = (7, 7, 5)    # (34 - 20) / 2, 9 - 2, 11 - 6
const MARKER_VALUE = 5.0f0
# source origin + direction * (spacing .* (index - 1)):
# x: -12.5 + 2p + 0.75 * 19,   y: 30.25 - 1.25 * 8,   z: 100 - 2.5 * 5
marker_world(p) = [1.75 + 2p, 20.25, 87.5]

# The image is the mask plus a smooth pattern of amplitude 0.1, and the marker.
function source_image(p)
    image = source_mask(p) .+
            Float32[0.1f0 * sin(0.9f0 * i + 1.7f0 * j + 2.3f0 * k + p) for i in 1:32, j in 1:20, k in 1:12]
    image[MARKER_SOURCE...] = MARKER_VALUE
    return image
end

# ───────────────────────────── checks the test owns ─────────────────────────────

direction_matrix(direction) = permutedims(reshape(collect(Float64, direction), 3, 3))

"Position in millimetres of the voxel with 1-based index `index` on grid `g`."
world(index, g) = collect(Float64, g.origin) .+
                  direction_matrix(g.direction) * (collect(Float64, g.spacing) .* (collect(index) .- 1))

close_to(a, b; atol = 1.0e-9) = length(a) == length(b) &&
                                all(isapprox.(collect(Float64, a), collect(Float64, b); atol = atol))

"Two arrays of one size whose voxels differ by at most `atol`."
voxels_close(a, b; atol = 1.0e-4) = size(a) == size(b) && maximum(abs.(a .- b)) <= atol

"Four tests: array size, spacing, origin and direction against the grid `expected`."
function check_grid(label, expected; size, spacing, origin, direction, atol = 1.0e-9)
    @testset "$label" begin
        @test Tuple(size) == expected.size
        @test close_to(spacing, expected.spacing; atol)
        @test close_to(origin, expected.origin; atol)
        @test close_to(direction, expected.direction; atol)
    end
end
check_grid(label, expected, image::MedImage; kwargs...) = check_grid(label, expected;
    size = size(image.voxel_data)[1:3], spacing = image.spacing, origin = image.origin,
    direction = image.direction, kwargs...)

"The check MedEval3D does not make: do two images lie on one grid?"
same_grid(a::MedImage, b::MedImage) = size(a.voxel_data) == size(b.voxel_data) &&
                                      close_to(a.spacing, b.spacing) && close_to(a.origin, b.origin) &&
                                      close_to(a.direction, b.direction)

medimage(voxels, g) = MedImage(voxel_data = voxels, origin = g.origin, spacing = g.spacing,
    direction = g.direction, image_type = MedImages.CT_type, image_subtype = MedImages.CT_subtype,
    patient_id = "synthetic")

patient_name(p) = "patient_" * lpad(p, 2, '0')

stage_seconds = Pair{String, Float64}[]
macro stage(name, body)
    quote
        local t0 = time()
        local result = $(esc(body))
        push!(stage_seconds, $(esc(name)) => time() - t0)
        result
    end
end

@testset verbose = true "ecosystem: MedImages -> MedPipe3D -> MedEval3D -> MedEye3d" begin
    workdir = mktempdir()
    source_dir = mkpath(joinpath(workdir, "source"))
    dataset_dir = joinpath(workdir, "patients")
    image_path(p) = joinpath(dataset_dir, patient_name(p), "Images", "image.nii.gz")
    mask_path(p) = joinpath(dataset_dir, patient_name(p), "Masks", "mask.nii.gz")

    # ───────────────────────────── MedImages ─────────────────────────────

    @stage "MedImages" @testset "MedImages" begin
        for p in 1:N_PATIENTS
            g = source_grid(p)
            volumes = (image = source_image(p), mask = source_mask(p))

            @testset "$(patient_name(p)) $kind" for kind in (:image, :mask)
                voxels = volumes[kind]

                # --- write NIfTI, read it back
                path = joinpath(source_dir, "$(patient_name(p))_$kind.nii.gz")
                quiet(() -> create_nii_from_medimage(medimage(voxels, g), path))
                loaded = quiet(() -> load_image(path, "CT"))
                check_grid("NIfTI file read back by MedImages", g, loaded)
                @test loaded.voxel_data == voxels

                # The same file read without MedImages. A NIfTI header is in RAS, so the x and
                # y rows of the LPS matrix direction * spacing change sign, and so do the x and
                # y of the origin.
                header = NIfTI.niread(path).header
                @testset "NIfTI header read by NIfTI.jl" begin
                    @test Tuple(header.dim[2:4]) == (32, 20, 12)
                    @test Tuple(header.pixdim[2:4]) == (0.75f0, 1.25f0, 2.5f0)
                    @test header.srow_x == (-0.75f0, 0.0f0, 0.0f0, Float32(12.5 - 2p))
                    @test header.srow_y == (0.0f0, 1.25f0, 0.0f0, -30.25f0)
                    @test header.srow_z == (0.0f0, 0.0f0, -2.5f0, 100.0f0)
                end

                # --- three transforms
                interpolator = kind == :image ? Linear_en : Nearest_neighbour_en
                oriented = change_orientation(loaded, ORIENTATION_RAS)
                check_grid("change_orientation", oriented_grid(p), oriented)
                @test oriented.voxel_data == reverse(voxels; dims = (1, 3))

                resampled = resample_to_spacing(oriented, TARGET_SPACING, interpolator)
                check_grid("resample_to_spacing", resampled_grid(p), resampled)
                # every output voxel lies on a source voxel, so both interpolators return it
                @test voxels_close(resampled.voxel_data, oriented.voxel_data[1:2:end, :, :])

                cropped = crop_mi(resampled, CROP_START, CROP_SIZE, interpolator)
                check_grid("crop_mi", training_grid(p), cropped)
                @test voxels_close(cropped.voxel_data, to_training_grid(voxels))
                kind == :mask && @test cropped.voxel_data == to_training_grid(voxels)

                if kind == :image
                    @testset "the marker voxel stays where it is in millimetres" begin
                        @test world(MARKER_SOURCE, g) ≈ marker_world(p)
                        for (image, expected) in ((loaded, g), (oriented, oriented_grid(p)),
                            (resampled, resampled_grid(p)), (cropped, training_grid(p)))
                            index = Tuple(argmax(image.voxel_data))
                            @test image.voxel_data[index...] ≈ MARKER_VALUE atol = 1.0e-4
                            @test world(index, expected) ≈ marker_world(p)
                        end
                        @test Tuple(argmax(cropped.voxel_data)) == MARKER_TRAINING
                    end
                end

                # --- the file MedPipe3D reads
                out = kind == :image ? image_path(p) : mask_path(p)
                mkpath(dirname(out))
                quiet(() -> create_nii_from_medimage(cropped, out))
                check_grid("transformed NIfTI file read back", training_grid(p), quiet(() -> load_image(out, "CT")))
            end
        end
    end

    # ───────────────────────────── MedPipe3D ─────────────────────────────

    config = Dict{String, Any}(
        "data" => Dict{String, Any}(
            "batch_size" => 1,
            "has_mask" => true,
            "channel_size_imgs" => 1,
            "channel_size_masks" => 1,
            "resample_to_target" => false,
            "resampling" => Dict{String, Any}("strategy" => "none", "target_spacing" => nothing, "target_size" => "avg"),
            "normalisation" => Dict{String, Any}("standardize" => false, "normalize" => false),
        ),
        "augmentation" => Dict{String, Any}("processing_unit" => "CPU", "order" => [], "augmentations" => []),
        "learning" => Dict{String, Any}(
            "split" => Dict{String, Any}("json_path" => nothing),
            "class_json_path" => nothing,
            "test_train_validation" => [0.6, 0.2, 0.2],
            "shuffle" => false,
            "patch_size" => collect(CROP_SIZE),      # one patch covers the volume
            "metric" => "dice",
        ),
        "model" => Dict{String, Any}(
            "optimizer_name" => "AdaGrad",
            "loss_function_name" => "dice",
            "num_epochs" => EPOCHS,
            "save_path" => joinpath(workdir, "model"),
        ),
    )
    config_path = joinpath(workdir, "config.json")
    write(config_path, JSON.json(config, 4))
    h5_path = joinpath(workdir, "dataset.h5")
    test_group = patient_name(TEST_PATIENT)
    prediction_path = joinpath(workdir, "$(test_group)_prediction.nii.gz")

    @stage "MedPipe3D dataset" @testset "MedPipe3D: HDF5 dataset" begin
        @test quiet(() -> batch_main(dataset_dir, h5_path, config_path)) == h5_path

        h5open(h5_path, "r") do h5
            @test sort(collect(keys(h5))) == patient_name.(1:N_PATIENTS)
            for p in 1:N_PATIENTS, kind in ("images", "masks")
                name = patient_name(p)
                meta = MedPipe3D.read_metadata(h5["$name/$kind/metadata/$(name)_1"])
                data = read(h5["$name/$kind/data"])
                @testset "$name $kind" begin
                    # the file as MedPipe3D read it, and the array it stored: one grid, because
                    # the config neither resamples nor resizes
                    check_grid("attributes of the source file", training_grid(p); size = meta["shape_org"],
                        spacing = meta["spacing_org"], origin = meta["origin_org"], direction = meta["direction_org"])
                    check_grid("attributes of the stored array", training_grid(p); size = meta["shape_final"],
                        spacing = meta["spacing_final"], origin = meta["origin_final"], direction = meta["direction_final"])
                    @test size(data) == (16, 16, 8, 1)
                    expected = to_training_grid(kind == "images" ? source_image(p) : source_mask(p))
                    @test voxels_close(data[:, :, :, 1], expected)
                end
            end
            index = Tuple(argmax(read(h5["$test_group/images/data"])[:, :, :, 1]))
            @test index == MARKER_TRAINING
            @test world(index, training_grid(TEST_PATIENT)) ≈ marker_world(TEST_PATIENT)
        end
    end

    @stage "MedPipe3D training and prediction" @testset "MedPipe3D: training and prediction" begin
        tstate = quiet(() -> main_loop(h5_path, config_path, 42))
        @test tstate.step == 3 * EPOCHS                       # 3 training patients, batch size 1

        h5open(h5_path, "r+") do h5
            @test MedPipe3D.proc_hdf5(h5, config, Xoshiro(42))["test"] == [test_group]

            # MedPipe3D predicts the test patient and stores the class probabilities as a
            # MedImage in the group "test_predictions"
            quiet(() -> MedPipe3D.evaluate_test_set_test([test_group], h5, tstate.model, tstate, config))
            stored = MedImages.load_med_image(h5, "test_predictions", only(keys(h5["test_predictions"])))
            check_grid("prediction stored by MedPipe3D", training_grid(TEST_PATIENT), stored)
            @test size(stored.voxel_data) == (16, 16, 8, 2, 1)    # x, y, z, class, 1
            @test all(p -> 0 <= p <= 1, stored.voxel_data)

            # class 2 is the box; the thresholded mask leaves as a NIfTI file
            predicted_box = Float32.(stored.voxel_data[:, :, :, 2, 1] .>= 0.5)
            quiet(() -> create_nii_from_medimage(MedImages.update_voxel_data(stored, predicted_box), prediction_path))
            exported = quiet(() -> load_image(prediction_path, "CT"))
            check_grid("predicted mask as a NIfTI file", training_grid(TEST_PATIENT), exported)
            @test exported.voxel_data == predicted_box
            @info "predicted mask of $test_group" voxels = count(==(1), predicted_box) of = length(predicted_box) reference = count(==(1), to_training_grid(source_mask(TEST_PATIENT)))
        end
    end

    # ───────────────────────────── MedEval3D ─────────────────────────────

    @stage "MedEval3D" @testset "MedEval3D" begin
        reference = quiet(() -> load_image(mask_path(TEST_PATIENT), "CT"))
        prediction = quiet(() -> load_image(prediction_path, "CT"))
        conf = ConfigurtationStruct(dice = true, jaccard = true)
        score(gold, segm) = calcMetricGlobal(prepareMetrics(conf), conf, gold, segm, 1)
        labels(image) = UInt8.(image.voxel_data .== 1)

        # MedEval3D takes two arrays and compares their sizes, nothing else. The grids are
        # compared here, each against the hand-written grid and against the other.
        check_grid("reference mask", training_grid(TEST_PATIENT), reference)
        check_grid("predicted mask", training_grid(TEST_PATIENT), prediction)
        @test same_grid(reference, prediction)
        @test labels(reference) == UInt8.(to_training_grid(source_mask(TEST_PATIENT)))

        @testset "Dice and Jaccard of the prediction equal the values counted here" begin
            gold, segm = labels(reference) .== 1, labels(prediction) .== 1
            tp, fp, fn = count(gold .& segm), count(.!gold .& segm), count(gold .& .!segm)
            result = score(labels(reference), labels(prediction))
            @test result.dice ≈ 2tp / (2tp + fp + fn) rtol = 1.0e-12
            @test result.jaccard ≈ tp / (tp + fp + fn) rtol = 1.0e-12
            @info "MedEval3D on the predicted mask" dice = result.dice jaccard = result.jaccard tp fp fn
        end

        @testset "a mask with a known overlap" begin
            # The reference box moved 2 voxels along x. The box is 6 x 8 x 6 voxels, so
            # 4 x 8 x 6 = 192 voxels overlap and 2 x 8 x 6 = 96 lie outside on each side:
            # Dice = 2 * 192 / (2 * 192 + 96 + 96) = 2/3, Jaccard = 192 / (192 + 96 + 96) = 1/2.
            @test count(==(1), labels(reference)) == 6 * 8 * 6
            moved = circshift(labels(reference), (2, 0, 0))
            result = score(labels(reference), moved)
            @test result.dice ≈ 2 / 3 rtol = 1.0e-12
            @test result.jaccard ≈ 1 / 2 rtol = 1.0e-12
        end

        @testset "a prediction on a shifted grid: caught here, not by MedEval3D" begin
            # translate_mi moves the origin by one voxel along x and leaves the array alone
            shifted = translate_mi(prediction, 1, 1, Nearest_neighbour_en)
            @test size(shifted.voxel_data) == size(reference.voxel_data)
            @test close_to(shifted.origin, training_grid(TEST_PATIENT).origin .+ (1.5, 0.0, 0.0))
            @test !same_grid(reference, shifted)
            # MedEval3D returns the score of the unshifted prediction, with no error
            on_grid, off_grid = score(labels(reference), labels(prediction)), score(labels(reference), labels(shifted))
            @test off_grid.dice === on_grid.dice
            @test off_grid.jaccard === on_grid.jaccard
            # the one check MedEval3D makes
            @test_throws DimensionMismatch score(labels(reference), labels(prediction)[1:15, :, :])
        end
    end

    # ───────────────────────────── MedEye3d ─────────────────────────────

    @stage "MedEye3d" @testset "MedEye3d: display state without a window" begin
        g = training_grid(TEST_PATIENT)
        image = quiet(() -> load_image(image_path(TEST_PATIENT), "CT"))
        prediction = quiet(() -> load_image(prediction_path, "CT"))

        # the loader displayImage calls
        shown = only(quiet(() -> loadRegisteredImages((image_path(TEST_PATIENT), "CT"))))
        shown_mask = only(quiet(() -> loadRegisteredImages((prediction_path, "CT"))))

        @testset "the loader reverses dimension 2, converts to Float32, keeps the metadata" begin
            for (loaded, original) in ((shown, image), (shown_mask, prediction))
                @test loaded.voxel_data isa Array{Float32, 3}
                @test loaded.voxel_data == reverse(original.voxel_data; dims = 2)
                # size, spacing, origin and direction are those of the file, although the
                # array no longer starts at the origin along y
                check_grid("MedImage returned by loadRegisteredImages", g, loaded)
            end
            @test Tuple(argmax(shown.voxel_data)) == (MARKER_TRAINING[1], 16 + 1 - MARKER_TRAINING[2], MARKER_TRAINING[3])
        end

        # the state displayImage builds from the loaded image, with the predicted mask in the
        # texture a user paints on
        scroll = FullScrollableDat(
            dataToScrollDims = DataToScrollDims(imageSize = size(shown.voxel_data), voxelSize = shown.spacing, dimensionToScroll = 3),
            dimensionToScroll = 3,
            dataToScroll = getThreeDims([("CTIm", shown.voxel_data), ("manualModif", zeros(Float32, size(shown.voxel_data)))]))
        state = StateDataFields(onScrollData = scroll, spacingsValue = shown.spacing, originValue = shown.origin,
            textDispObj = ForWordsDispStruct(fontFace = nothing))
        depositVoxelArray(CustomDisplayedVoxels(voxelData = [shown.voxel_data, shown_mask.voxel_data]), [state])
        back = DisplayedVoxels(activeNumb = Int32[1, 2], voxelData = [fill(-1.0f0, g.size), fill(-1.0f0, g.size)])
        retrieveVoxelArray(back, [state])

        @testset "the state holds size, spacing and origin" begin
            @test state.onScrollData.dataToScrollDims.imageSize == g.size
            @test close_to(state.onScrollData.dataToScrollDims.voxelSize, g.spacing)
            @test close_to(state.spacingsValue, g.spacing)
            @test close_to(state.originValue, g.origin)
        end

        @testset "the state has no field for direction" begin
            for T in (StateDataFields, DataToScrollDims, FullScrollableDat, MainMedEye3d)
                @test !any(name -> occursin("direction", lowercase(string(name))), fieldnames(T))
            end
        end

        @testset "image and mask come back from the state as they went in" begin
            @test back.voxelData[1] == reverse(image.voxel_data; dims = 2)
            @test back.voxelData[2] == reverse(prediction.voxel_data; dims = 2)
            @test count(==(1), back.voxelData[2]) == count(==(1), prediction.voxel_data)
            # reversing dimension 2 again gives the arrays on the training grid
            @test reverse(back.voxelData[1]; dims = 2) == image.voxel_data
            @test reverse(back.voxelData[2]; dims = 2) == prediction.voxel_data
        end
    end

    # ───────────────────────── direction matrices that are not diagonal ─────────────────────────

    # The grids above have a diagonal direction matrix, which equals its transpose. These two
    # do not: a quarter turn about z (every entry exact) and a turn of 30 degrees about z.
    # A package that stored the matrix column by column would pass every check above and
    # fail here.
    quarter_turn = (0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    oblique = (cosd(30), -sind(30), 0.0, sind(30), cosd(30), 0.0, 0.0, 0.0, 1.0)
    rotated_grid(direction, p) = grid((20, 16, 12), (0.75, 1.25, 2.5), (-12.5 + 2p, 30.25, 100.0), direction)
    rotated_image(p) = Float32[i + 100j + 10000k + p for i in 1:20, j in 1:16, k in 1:12]
    rotated_config(dir, target_size) = begin
        cfg = deepcopy(config)
        cfg["data"]["resampling"]["target_size"] = target_size
        path = joinpath(dir, "config_$(join(target_size)).json")
        write(path, JSON.json(cfg, 4))
        path
    end

    @stage "non-diagonal directions" @testset "direction matrices that are not diagonal: $label" for (label, direction, atol) in
                                                                   (("quarter turn", quarter_turn, 1.0e-9), ("30 degrees", oblique, 1.0e-6))
        dir = mkpath(joinpath(workdir, replace(label, " " => "_")))
        root = joinpath(dir, "patients")
        for p in 1:2, folder in ("Images", "Masks")
            path = joinpath(mkpath(joinpath(root, patient_name(p), folder)), "scan.nii.gz")
            quiet(() -> create_nii_from_medimage(medimage(rotated_image(p), rotated_grid(direction, p)), path))
        end
        path = joinpath(root, patient_name(1), "Images", "scan.nii.gz")
        g = rotated_grid(direction, 1)

        # MedImages: the NIfTI header stores Float32, hence the tolerance for 30 degrees
        loaded = quiet(() -> load_image(path, "CT"))
        check_grid("NIfTI file read back by MedImages", g, loaded; atol)
        @test loaded.voxel_data == rotated_image(1)
        if label == "quarter turn"
            # voxel axis 1 runs along world y and voxel axis 2 against world x (LPS); in the
            # RAS rows of the header both signs flip
            header = NIfTI.niread(path).header
            @test header.srow_x == (0.0f0, 1.25f0, 0.0f0, 10.5f0)
            @test header.srow_y == (-0.75f0, 0.0f0, 0.0f0, -30.25f0)
            @test header.srow_z == (0.0f0, 0.0f0, 2.5f0, 100.0f0)
        end

        # MedPipe3D: the HDF5 attributes
        h5_rotated = quiet(() -> batch_main(root, joinpath(dir, "dataset.h5"), rotated_config(dir, "avg")))
        h5open(h5_rotated, "r") do h5
            for p in 1:2
                meta = MedPipe3D.read_metadata(h5["$(patient_name(p))/images/metadata/$(patient_name(p))_1"])
                check_grid("attributes of the stored array, $(patient_name(p))", rotated_grid(direction, p); size = meta["shape_final"],
                    spacing = meta["spacing_final"], origin = meta["origin_final"], direction = meta["direction_final"], atol)
            end
        end

        # MedEye3d: the loader
        shown = only(quiet(() -> loadRegisteredImages((path, "CT"))))
        check_grid("MedImage returned by loadRegisteredImages", g, shown; atol)
        @test shown.voxel_data == reverse(rotated_image(1); dims = 2)
    end

    # ───────────────────────── metadata defects, pinned as they are today ─────────────────────────

    # Each testset below asserts what the code does now, next to the value that would be
    # right. When one of them fails, the defect it describes has probably been fixed: replace
    # the testset with a check of the right value.

    @stage "pinned: MedPipe3D crop" @testset "current behaviour: MedPipe3D crops a quarter-turned image and stores the origin of the uncropped one" begin
        # batch_main crops through MedImages.crop_mi, which moves the origin by
        # spacing * start * (diagonal of the direction matrix). The diagonal of a quarter turn
        # about z is (0, 0, 1), so a crop along voxel axis 1 leaves the origin where it was.
        dir = joinpath(workdir, "quarter_turn")
        h5_cropped = quiet(() -> batch_main(joinpath(dir, "patients"), joinpath(dir, "cropped.h5"), rotated_config(dir, [16, 16, 12])))
        meta = h5open(h5 -> MedPipe3D.read_metadata(h5["patient_01/images/metadata/patient_01_1"]), h5_cropped, "r")
        stored = h5open(h5 -> read(h5["patient_01/images/data"])[:, :, :, 1], h5_cropped, "r")
        @test meta["shape_final"] == [16, 16, 12]
        @test stored == rotated_image(1)[3:18, :, :]             # 2 voxels dropped at each end of axis 1
        # right: voxel axis 1 runs along world y, so the first stored voxel lies 2 * 0.75 mm further along y
        right_origin = [-10.5, 30.25 + 1.5, 100.0]
        @test world((3, 1, 1), rotated_grid(quarter_turn, 1)) ≈ right_origin
        # today: the origin of the source file
        @test meta["origin_final"] == [-10.5, 30.25, 100.0]
        @test !close_to(meta["origin_final"], right_origin)
    end

    @stage "pinned: MedEye3d coordinates" @testset "current behaviour: MedEye3d reverses dimension 2 and leaves origin and direction as they were" begin
        g = training_grid(TEST_PATIENT)
        shown = only(quiet(() -> loadRegisteredImages((image_path(TEST_PATIENT), "CT"))))
        displayed = Tuple(argmax(shown.voxel_data))              # the marker in the displayed array
        @test displayed == (7, 10, 5)                            # y index 7 of 16 becomes 16 + 1 - 7
        # right: the marker has not moved
        @test marker_world(TEST_PATIENT) ≈ [11.75, 20.25, 87.5]
        # today: the metadata of the returned MedImage puts it 3.75 mm away along y
        # (27.75 - 1.25 * 9 = 16.5, and 20.25 - 16.5 is 3 voxels of 1.25 mm)
        @test world(displayed, g) ≈ [11.75, 16.5, 87.5]

        # The viewer turns a voxel into millimetres in one place, realSpacePoint, to move the
        # crosshair between two images shown side by side. It computes index * spacing + origin:
        # no direction matrix, and index 1 lies one voxel past the origin.
        point = realSpacePoint(Float64(displayed[1]), Float64(displayed[2]), displayed[3], 3, [shown.spacing], [shown.origin])
        @test point ≈ collect(g.origin) .+ collect(g.spacing) .* collect(displayed)
        @test point ≈ [20.75 + 7 * 1.5, 27.75 + 10 * 1.25, 77.5 + 5 * 2.5]
        @test !isapprox(point, marker_world(TEST_PATIENT); atol = 1.0)
    end
end

for (name, seconds) in stage_seconds
    @info "stage" name seconds = round(seconds; digits = 1)
end
@info "ecosystem test: wall time from the first `using` to here" seconds = round(time() - STARTED; digits = 1)
