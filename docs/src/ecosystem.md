# Worked example: one dataset through MedImages, MedPipe3D, MedEval3D and MedEye3d

Four JuliaHealth packages cover the path from an image file to a scored and
displayed segmentation:

| Package | Step on this page |
|:--------|:------------------|
| [MedImages.jl](https://github.com/JuliaHealth/MedImages.jl) | writes and reads NIfTI files, reorients, resamples and crops |
| MedPipe3D.jl | builds the HDF5 dataset, trains a model, predicts a mask |
| [MedEval3D.jl](https://github.com/JuliaHealth/MedEval3D.jl) | scores the predicted mask against the reference mask |
| [MedEye3d.jl](https://github.com/JuliaHealth/MedEye3d.jl) | displays the image with the predicted mask |

This page takes five synthetic patients through all four and prints the array
size, spacing, origin and direction at every hand-off. The packages treat this
spatial metadata differently, and two facts decide whether a result can be
trusted:

- MedEval3D takes two arrays and compares their sizes. It never sees spacing,
  origin or direction, so two masks on different grids get a score without a
  warning. Compare the grids yourself before you score (step 6).
- MedEye3d reverses every array along dimension 2 when it loads a file, and
  its display state holds spacing and origin and has no field for direction
  (step 7).

The code blocks of steps 1 to 6 ran when this documentation was built, and the
text under a block is the output of that run. Step 7 is not run during the
build, because the documentation environment does not install MedEye3d; its
output is pasted from a run of the same code. The test
`test/ecosystem/runtests.jl` in the MedPipe3D repository runs all seven steps
in CI and compares the size, spacing, origin and direction at every hand-off
with values written out by hand.

## 1. Load the packages

```@example ecosystem
using MedPipe3D            # before MedImages, see Installation on the home page
using MedImages
using MedEval3D, MedEval3D.BasicStructs, MedEval3D.MainAbstractions
using HDF5, JSON, Logging, Random

# MedImages and MedPipe3D print and log their progress; this page discards both
quiet(f) = with_logger(() -> redirect_stdout(f, devnull), NullLogger())
nothing # hide
```

`MedEval3D.BasicStructs` holds the struct that selects the metrics and
`MedEval3D.MainAbstractions` the functions that compute them.

## 2. Write image and mask as NIfTI files and read them back

Each patient gets an image of 32 × 20 × 12 voxels and a mask of the same size.
The spacing is 0.75 × 1.25 × 2.5 mm and the origin differs per patient. The
direction is the 9-tuple MedImages stores, the direction matrix row by row in
the LPS world of ITK: here diag(1, -1, -1), so voxel axes 2 and 3 run against
the world axes.

The mask is a box. The image is the box plus a smooth pattern of amplitude 0.1,
and one marker voxel with the value 5 at index (20, 9, 6). The marker shows
where a known point of the image ends up after every step.

```@example ecosystem
box(p) = ((8 + p):(19 + p), (5 + p):(12 + p), (3 + p % 3):(8 + p % 3))

function source_mask(p)
    bx, by, bz = box(p)
    return Float32[(i in bx) && (j in by) && (k in bz) for i in 1:32, j in 1:20, k in 1:12]
end

function source_image(p)
    pattern = Float32[0.1f0 * sin(0.9f0 * i + 1.7f0 * j + 2.3f0 * k + p) for i in 1:32, j in 1:20, k in 1:12]
    image = source_mask(p) .+ pattern
    image[20, 9, 6] = 5
    return image
end

source_medimage(voxels, p) = MedImage(
    voxel_data = voxels,
    spacing = (0.75, 1.25, 2.5),
    origin = (-12.5 + 2p, 30.25, 100.0),
    direction = (1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0),
    image_type = MedImages.CT_type,
    image_subtype = MedImages.CT_subtype,
    patient_id = "patient_0$p",
)

workdir = mktempdir()
source_dir = mkpath(joinpath(workdir, "source"))
for p in 1:5
    quiet() do
        create_nii_from_medimage(source_medimage(source_image(p), p), joinpath(source_dir, "patient_0$(p)_image.nii.gz"))
        create_nii_from_medimage(source_medimage(source_mask(p), p), joinpath(source_dir, "patient_0$(p)_mask.nii.gz"))
    end
end
readdir(source_dir)
```

`load_image` returns a `MedImage`. Two helpers print what this page follows:
the grid of an image, and the position of a voxel in millimetres, which is
origin + direction matrix × (spacing × (index − 1)).

```@example ecosystem
function show_grid(label, image)
    println(rpad(label, 22), "size ", size(image.voxel_data)[1:3], "  spacing ", image.spacing, "  origin ", image.origin)
    println(" "^22, "direction ", Tuple(d + 0.0 for d in image.direction))   # + 0.0 prints -0.0 as 0.0
end

function world(index, image)
    direction = permutedims(reshape(collect(image.direction), 3, 3))
    return collect(image.origin) .+ direction * (collect(image.spacing) .* (collect(index) .- 1))
end

loaded = quiet(() -> load_image(joinpath(source_dir, "patient_05_image.nii.gz"), "CT"))
show_grid("read back", loaded)
println("voxels equal to the array written: ", loaded.voxel_data == source_image(5))
println("marker at index ", Tuple(argmax(loaded.voxel_data)), ", position ", world(Tuple(argmax(loaded.voxel_data)), loaded), " mm")
```

A NIfTI header stores spacing and origin as `Float32`. The values on this page
are exact in `Float32`, so they come back unchanged; a spacing such as 0.7 mm
comes back as 0.699999988079071.

## 3. Reorient, resample and crop with MedImages

Three transforms bring every file onto the grid the model is trained on. Each
one changes the metadata by a rule that can be checked by hand; the numbers
below are those of patient 5, whose source origin is (-2.5, 30.25, 100.0).

1. `change_orientation(image, ORIENTATION_RAS)` turns the direction into
   diag(-1, -1, 1). The x and z axes change sign, so the array is reversed
   along dimensions 1 and 3 and the origin moves to the other end of both:
   x becomes -2.5 + 0.75 × 31 = 20.75 and z becomes 100 − 2.5 × 11 = 72.5.
2. `resample_to_spacing(image, (1.5, 1.25, 2.5), interpolator)` doubles the
   spacing along x, and 32 voxels become 16. The first voxel stays in place,
   so the origin does not change.
3. `crop_mi(image, (0, 2, 2), (16, 16, 8), interpolator)` skips 2 voxels at
   the start of y and of z and keeps 16 × 16 × 8. The origin moves by 2 voxels
   along both, with the sign of the direction: y becomes 30.25 − 2 × 1.25 =
   27.75 and z becomes 72.5 + 2 × 2.5 = 77.5.

Images are interpolated linearly and masks with the nearest neighbour, so that
a mask keeps its labels.

```@example ecosystem
function to_training_grid(image, interpolator; report = false)
    oriented = change_orientation(image, ORIENTATION_RAS)
    resampled = resample_to_spacing(oriented, (1.5, 1.25, 2.5), interpolator)
    cropped = crop_mi(resampled, (0, 2, 2), (16, 16, 8), interpolator)
    if report
        for (label, step) in (("change_orientation", oriented), ("resample_to_spacing", resampled), ("crop_mi", cropped))
            show_grid(label, step)
            marker = Tuple(argmax(step.voxel_data))
            println(" "^22, "marker at index ", marker, ", position ", world(marker, step), " mm")
        end
    end
    return cropped
end

to_training_grid(loaded, Linear_en; report = true)
nothing # hide
```

The index of the marker changes with every step and its position in
millimetres does not: voxels and metadata moved together.

`batch_main` expects one folder per patient, with the images in a folder whose
name contains `image` and the masks in a folder whose name contains `mask`:

```@example ecosystem
root = joinpath(workdir, "patients")
for p in 1:5, (kind, folder, interpolator) in (("image", "Images", Linear_en), ("mask", "Masks", Nearest_neighbour_en))
    source = quiet(() -> load_image(joinpath(source_dir, "patient_0$(p)_$kind.nii.gz"), "CT"))
    dir = mkpath(joinpath(root, "patient_0$p", folder))
    quiet(() -> create_nii_from_medimage(to_training_grid(source, interpolator), joinpath(dir, "$kind.nii.gz")))
end
readdir(root)
```

`change_orientation` knows the eight orientations whose direction matrix is
diagonal (`ORIENTATION_LPS`, `ORIENTATION_RAS` and the other six sign
combinations). `crop_mi` and `pad_mi` move the origin with the diagonal of the
direction matrix only. For an image whose direction matrix has off-diagonal
entries, such as an oblique acquisition, `change_orientation` throws a
`KeyError` and the origin after `crop_mi` or `pad_mi` is wrong. `batch_main`
crops and pads with these two functions when `data.resampling.target_size`
differs from the size of a volume.

## 4. Build the HDF5 dataset with MedPipe3D

The config is the one of the [tutorial](tutorials/first_segmentation.md) with
a batch size of 1, a patch of 16 × 16 × 8 voxels and 10 epochs. It asks for no
resampling, and the target size `"avg"` is the size every volume already has,
so `batch_main` stores the arrays as they are.

```@example ecosystem
config = Dict(
    "data" => Dict(
        "batch_size" => 1,
        "has_mask" => true,
        "channel_size_imgs" => 1,
        "channel_size_masks" => 1,
        "resample_to_target" => false,
        "resampling" => Dict("strategy" => "none", "target_spacing" => nothing, "target_size" => "avg"),
        "normalisation" => Dict("standardize" => false, "normalize" => false),
    ),
    "augmentation" => Dict("processing_unit" => "CPU", "order" => [], "augmentations" => []),
    "learning" => Dict(
        "split" => Dict("json_path" => nothing),
        "class_json_path" => nothing,
        "test_train_validation" => [0.6, 0.2, 0.2],
        "shuffle" => false,
        "patch_size" => [16, 16, 8],
        "metric" => "dice",
    ),
    "model" => Dict(
        "optimizer_name" => "AdaGrad",
        "loss_function_name" => "dice",
        "num_epochs" => 10,
        "save_path" => joinpath(workdir, "model"),
    ),
)
config_path = joinpath(workdir, "config.json")
write(config_path, JSON.json(config, 4))

h5_path = quiet(() -> batch_main(root, joinpath(workdir, "dataset.h5"), config_path))
basename(h5_path)
```

`batch_main` writes the metadata of every channel as HDF5 attributes: the
`_org` attributes describe the file it read and the `_final` attributes the
array it stored. Both must show the grid of step 3:

```@example ecosystem
h5open(h5_path, "r") do h5
    println("groups   ", keys(h5))
    println("array    ", size(h5["patient_05/images/data"]))
    metadata = MedPipe3D.read_metadata(h5["patient_05/images/metadata/patient_05_1"])
    for key in ("shape_org", "spacing_org", "origin_org", "direction_org", "shape_final", "spacing_final", "origin_final", "direction_final")
        println(rpad(key, 17), metadata[key])
    end
end
```

## 5. Train and predict with MedPipe3D

`main_loop` sorts the patients by name and uses the first three for training,
the fourth for validation and the fifth for testing. Ten epochs are 30
optimiser steps.

```@example ecosystem
tstate = quiet(() -> main_loop(h5_path, config_path, 42))
tstate.step
```

`MedPipe3D.evaluate_test_set_test` predicts the test patient and stores the
class probabilities in the HDF5 file, in the group `test_predictions`, as a
`MedImage` with the `_final` metadata of that patient. The file has to be open
for writing.

```@example ecosystem
stored = h5open(h5_path, "r+") do h5
    test_groups = MedPipe3D.proc_hdf5(h5, config, Xoshiro(42))["test"]
    println("test split: ", test_groups)
    quiet(() -> MedPipe3D.evaluate_test_set_test(test_groups, h5, tstate.model, tstate, config))
    MedImages.load_med_image(h5, "test_predictions", only(keys(h5["test_predictions"])))
end
show_grid("stored prediction", stored)
println("array size ", size(stored.voxel_data), ": x, y, z, class, 1")
```

The second class is the box. A probability of 0.5 or more marks a voxel of the
predicted mask, and MedImages writes the mask with the metadata of the stored
prediction:

```@example ecosystem
predicted_box = Float32.(stored.voxel_data[:, :, :, 2, 1] .>= 0.5)
prediction_path = joinpath(workdir, "patient_05_prediction.nii.gz")
quiet(() -> create_nii_from_medimage(MedImages.update_voxel_data(stored, predicted_box), prediction_path))

prediction = quiet(() -> load_image(prediction_path, "CT"))
show_grid("predicted mask", prediction)
println("voxels in the predicted mask: ", count(==(1), prediction.voxel_data))
```

## 6. Score the mask with MedEval3D

`calcMetricGlobal` takes the reference array, the predicted array and the
label to score. It throws a `DimensionMismatch` when the two sizes differ and
makes no other check of the geometry. This function is the check it leaves to
the caller:

```@example ecosystem
function same_grid(a, b; atol = 1.0e-6)
    return size(a.voxel_data) == size(b.voxel_data) &&
           all(isapprox.(a.spacing, b.spacing; atol)) &&
           all(isapprox.(a.origin, b.origin; atol)) &&
           all(isapprox.(a.direction, b.direction; atol))
end

reference = quiet(() -> load_image(joinpath(root, "patient_05", "Masks", "mask.nii.gz"), "CT"))
show_grid("reference mask", reference)
same_grid(reference, prediction)
```

The grids agree, so the voxels can be compared one by one. `load_image`
returns `Float32` voxels; this page passes the masks to MedEval3D as `UInt8`
arrays.

```@example ecosystem
labels(image) = UInt8.(image.voxel_data .== 1)

conf = ConfigurtationStruct(dice = true, jaccard = true)
result = calcMetricGlobal(prepareMetrics(conf), conf, labels(reference), labels(prediction), 1)
println("Dice ", round(result.dice; digits = 4), "  Jaccard ", round(result.jaccard; digits = 4))

gold, segm = labels(reference) .== 1, labels(prediction) .== 1
tp, fp, fn = count(gold .& segm), count(.!gold .& segm), count(gold .& .!segm)
println("counted here: tp ", tp, ", fp ", fp, ", fn ", fn,
    "  Dice ", round(2tp / (2tp + fp + fn); digits = 4), "  Jaccard ", round(tp / (tp + fp + fn); digits = 4))
```

`ConfigurtationStruct` is the spelling in MedEval3D. The scores depend on the
training run and can differ between machines and package versions; the two
lines agree on every machine.

A prediction on another grid gets the same score. `translate_mi` moves the
origin of the predicted mask by one voxel along x and leaves the array as it
is. The mask now lies 1.5 mm away from where the model put it:

```@example ecosystem
shifted = translate_mi(prediction, 1, 1, Nearest_neighbour_en)
println("origin ", prediction.origin, " -> ", shifted.origin)
println("same grid: ", same_grid(reference, shifted))
off_grid = calcMetricGlobal(prepareMetrics(conf), conf, labels(reference), labels(shifted), 1)
println("Dice from MedEval3D: ", round(off_grid.dice; digits = 4))
```

When `same_grid` returns `false`, resample the prediction onto the grid of
the reference with `resample_to_image(fixed, moving, interpolator)` from
MedImages and score the result. The score then counts the shift:

```@example ecosystem
realigned = resample_to_image(reference, shifted, Nearest_neighbour_en)
println("same grid: ", same_grid(reference, realigned))
on_grid = calcMetricGlobal(prepareMetrics(conf), conf, labels(reference), labels(realigned), 1)
println("Dice from MedEval3D: ", round(on_grid.dice; digits = 4))
```

## 7. Display image and mask with MedEye3d

`MedEye3d.SegmentationDisplay.displayImage((path, "CT"))` opens the viewer on a
file. It needs a display and a Julia session started with one interactive
thread (`julia -t 4,1`). The block below runs the part of it that needs no
window: the loader `displayImage` calls, and the display state built from the
loaded image, with the predicted mask in the texture a user paints on
(`manualModif`).

This block is not run when the documentation is built. Its output was produced
by running it after the blocks above, in the environment of
`test/ecosystem`, on macOS with Julia 1.11. The number of mask voxels is the
one of that run; it equals the number printed in step 5 only when the training
of both runs gave the same model.

```julia
import MedEye3d
import MedEye3d.SegmentationDisplay: loadRegisteredImages
import MedEye3d.StructsManag: getThreeDims
import MedEye3d.DataStructs: DataToScrollDims, FullScrollableDat
import MedEye3d.ForDisplayStructs: StateDataFields, ForWordsDispStruct, CustomDisplayedVoxels, DisplayedVoxels
import MedEye3d.DisplayDataManag: depositVoxelArray, retrieveVoxelArray

image_path = joinpath(root, "patient_05", "Images", "image.nii.gz")
image = quiet(() -> load_image(image_path, "CT"))

# the loader: a MedImage per file, in display orientation
shown = only(quiet(() -> loadRegisteredImages((image_path, "CT"))))
shown_mask = only(quiet(() -> loadRegisteredImages((prediction_path, "CT"))))
show_grid("loaded by MedEye3d", shown)
println("element type ", eltype(shown.voxel_data))
println("image reversed along dimension 2: ", shown.voxel_data == reverse(image.voxel_data; dims = 2))
println("mask reversed along dimension 2:  ", shown_mask.voxel_data == reverse(prediction.voxel_data; dims = 2))
println("marker at index ", Tuple(argmax(image.voxel_data)), " in the file, ", Tuple(argmax(shown.voxel_data)), " in the viewer")

# the display state: image in texture 1, predicted mask in texture 2
scroll = FullScrollableDat(
    dataToScrollDims = DataToScrollDims(imageSize = size(shown.voxel_data), voxelSize = shown.spacing, dimensionToScroll = 3),
    dimensionToScroll = 3,
    dataToScroll = getThreeDims([("CTIm", shown.voxel_data), ("manualModif", zeros(Float32, size(shown.voxel_data)))]),
)
state = StateDataFields(onScrollData = scroll, spacingsValue = shown.spacing, originValue = shown.origin,
    textDispObj = ForWordsDispStruct(fontFace = nothing))
depositVoxelArray(CustomDisplayedVoxels(voxelData = [shown.voxel_data, shown_mask.voxel_data]), [state])

println("state: size ", state.onScrollData.dataToScrollDims.imageSize, "  voxel size ", state.onScrollData.dataToScrollDims.voxelSize)
println("state: spacing ", state.spacingsValue, "  origin ", state.originValue)
println("fields of the state that name a direction: ",
    filter(name -> occursin("direction", lowercase(string(name))), collect(fieldnames(StateDataFields))))

# read both textures back from the state
back = DisplayedVoxels(activeNumb = Int32[1, 2], voxelData = [zeros(Float32, 16, 16, 8), zeros(Float32, 16, 16, 8)])
retrieveVoxelArray(back, [state])
println("mask voxels in the state: ", count(==(1), back.voxelData[2]))
println("mask from the state, reversed along dimension 2, equals the predicted mask: ",
    reverse(back.voxelData[2]; dims = 2) == prediction.voxel_data)
```

```
loaded by MedEye3d    size (16, 16, 8)  spacing (1.5, 1.25, 2.5)  origin (20.75, 27.75, 77.5)
                      direction (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0)
element type Float32
image reversed along dimension 2: true
mask reversed along dimension 2:  true
marker at index (7, 7, 5) in the file, (7, 10, 5) in the viewer
state: size (16, 16, 8)  voxel size (1.5, 1.25, 2.5)
state: spacing (1.5, 1.25, 2.5)  origin (20.75, 27.75, 77.5)
fields of the state that name a direction: Symbol[]
mask voxels in the state: 293
mask from the state, reversed along dimension 2, equals the predicted mask: true
```

Three things follow from this output:

- The viewer shows index `j` of dimension 2 at `17 - j` for this array of 16
  voxels. A mask you pass to the viewer yourself has to be reversed the same
  way, and a mask read back from it has to be reversed again before it is
  saved with the metadata of the image.
- The `MedImage` the loader returns keeps the origin and direction of the
  file while its array is reversed. Its metadata no longer gives the position
  of its voxels along dimension 2: use the image from `load_image` for
  anything but display.
- The state has no direction. The one place where the viewer turns an index
  into millimetres, the crosshair between two images shown side by side,
  computes index × spacing + origin. Two images with different direction
  matrices are not aligned by it.

## Run this path as a test

`test/ecosystem/runtests.jl` runs the seven steps with two training epochs and
asserts size, spacing, origin and direction at every hand-off. It has its own
environment, which adds MedEval3D and MedEye3d:

```bash
julia --project=test/ecosystem -e 'using Pkg; Pkg.develop([
    PackageSpec(path = pwd()),
    PackageSpec(url = "https://github.com/JuliaHealth/MedImages.jl"),
    PackageSpec(url = "https://github.com/JuliaHealth/MedEval3D.jl"),
    PackageSpec(url = "https://github.com/JuliaHealth/MedEye3d.jl")]); Pkg.instantiate()'
julia --project=test/ecosystem test/ecosystem/runtests.jl
```
