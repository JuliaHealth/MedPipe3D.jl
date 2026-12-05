# Train a toy segmentation model

This tutorial writes ten synthetic volumes as NIfTI files, converts them to an
HDF5 dataset, trains a small 3D network on the CPU, and scores the predicted
masks of two held-out patients. It downloads nothing and needs no GPU.

Every code block on this page ran when this documentation was built. The text
under a block is the output of that run.

## 1. Load the packages

```@example tutorial
using MedPipe3D            # before MedImages, see Installation on the home page
using MedImages
using HDF5, JSON, JLD2, Random

using MedPipe3D: medimage_from_array, save_model, proc_hdf5, read_metadata,
    fetch_and_preprocess_data, evaluate_patches, process_results_test

quiet(f) = redirect_stdout(f, devnull)
nothing # hide
```

MedImages prints a line for every file it writes and MedPipe3D prints a line
for every batch. `quiet` discards that output on this page. Leave it out to
watch the progress.

## 2. Write ten patients as NIfTI files

Each volume has 16 × 16 × 16 voxels: Gaussian noise with one bright box, and
the box as its mask. The files get a spacing of 0.75 × 1.25 × 2.5 mm and an
origin that differs per patient, so that there is spatial metadata to follow
through the pipeline.

[`batch_main`](@ref) expects one folder per patient. Inside it, a folder whose
name contains `image` holds the image files and a folder whose name contains
`mask` holds the mask files; upper and lower case do not matter.

```@example tutorial
workdir = mktempdir()
root = joinpath(workdir, "patients")
rng = Xoshiro(2026)

for p in 1:10
    lo = rand(rng, 3:5, 3)
    hi = lo .+ rand(rng, 5:7, 3)
    mask = zeros(Float32, 16, 16, 16)
    mask[lo[1]:hi[1], lo[2]:hi[2], lo[3]:hi[3]] .= 1
    image = mask .+ 0.1f0 .* randn(rng, Float32, 16, 16, 16)

    for (folder, voxels) in (("Images", image), ("Masks", mask))
        dir = mkpath(joinpath(root, "patient_" * lpad(p, 2, '0'), folder))
        volume = medimage_from_array(
            voxels;
            spacing = (0.75, 1.25, 2.5),
            origin = (-12.5 + p, 30.25, 100.0),
        )
        quiet(() -> create_nii_from_medimage(volume, joinpath(dir, "scan.nii.gz")))
    end
end

readdir(root)
```

```@example tutorial
readdir(joinpath(root, "patient_01"))
```

## 3. Write the config

The config is a JSON file with four sections. `batch_main` reads the keys
about the files and the preprocessing: one image file and one mask file per
patient, no resampling, no normalisation. `main_loop` reads the keys about
the split, the device and the training: 60 % of the patients for training,
20 % for validation and 20 % for testing, the CPU, no augmentations, the
AdaGrad optimiser, the Dice loss and 20 epochs. The
[config reference](../reference/config.md) lists every key.

```@example tutorial
config = Dict(
    "data" => Dict(
        "batch_size" => 2,
        "has_mask" => true,
        # read by batch_main
        "channel_size_imgs" => 1,
        "channel_size_masks" => 1,
        "resample_to_target" => false,
        "resampling" => Dict(
            "strategy" => "none",
            "target_spacing" => nothing,
            "target_size" => "avg",
        ),
        "normalisation" => Dict("standardize" => false, "normalize" => false),
    ),
    "augmentation" => Dict(
        "processing_unit" => "CPU",
        "order" => [],
        "augmentations" => [],
    ),
    "learning" => Dict(
        # read by batch_main
        "split" => Dict("json_path" => nothing),
        "class_json_path" => nothing,
        # read by main_loop and the evaluation functions
        "test_train_validation" => [0.6, 0.2, 0.2],
        "shuffle" => false,
        "patch_size" => [16, 16, 16],
        "metric" => "dice",
    ),
    "model" => Dict(
        "optimizer_name" => "AdaGrad",
        "loss_function_name" => "dice",
        "num_epochs" => 20,
        "save_path" => joinpath(workdir, "model"),
    ),
)

config_path = joinpath(workdir, "config.json")
write(config_path, JSON.json(config, 4))
nothing # hide
```

## 4. Build the HDF5 dataset

```@example tutorial
h5_path = quiet(() -> batch_main(root, joinpath(workdir, "dataset.h5"), config_path))
basename(h5_path)
```

The file has one group per patient folder. The image array has the size
(x, y, z, channels), and one metadata group per channel records where the
voxels came from and where they lie in space:

```@example tutorial
h5open(h5_path, "r") do h5
    println(keys(h5))
    println(size(h5["patient_01/images/data"]))
    metadata = read_metadata(h5["patient_01/images/metadata/patient_01_1"])
    for key in ("shape_org", "spacing_org", "origin_org", "shape_final", "spacing_final", "origin_final")
        println(rpad(key, 15), metadata[key])
    end
end
```

The `_org` attributes describe the source file and the `_final` attributes
describe the stored array. They are equal here: the config does not resample,
and the target size `"avg"` is the mean size of the dataset, which every
volume already has.

## 5. Train

[`main_loop`](@ref) reads the config, sorts the patient groups by name, and
assigns the first 60 % to training, the next 20 % to validation and the last
20 % to testing. It builds a network of two 3 × 3 × 3 convolutions and a
1 × 1 × 1 convolution with one output channel per class
(`MedPipe3D.create_segmentation_model`), and trains it with AdaGrad on the
Dice loss. The third argument seeds the random number generator.

```@example tutorial
tstate = quiet(() -> main_loop(h5_path, config_path, 42))
tstate.step
```

Six training patients in batches of two give three optimiser steps per epoch,
and 20 epochs give 60 steps.

## 6. Save the model

```@example tutorial
checkpoint = quiet(() -> save_model(tstate, config))
basename(checkpoint)
```

`save_model` writes the training state, the config and a timestamp with JLD2.
Loading the file returns the state with the same parameters:

```@example tutorial
trained = JLD2.load(checkpoint, "tstate")
trained.parameters == tstate.parameters
```

## 7. Predict the test patients

`proc_hdf5` is the function `main_loop` splits the patients with. Its test
split holds the two patients that were not used in training. The generator
only matters when `learning.shuffle` is set:

```@example tutorial
h5 = h5open(h5_path, "r")
test_groups = proc_hdf5(h5, config, Xoshiro(42))["test"]
```

For each of them, `fetch_and_preprocess_data` reads the image and the mask as
(x, y, z, channels, batch) arrays. `evaluate_patches` cuts the image into
patches of `learning.patch_size`, runs the model on each, and puts the class
probabilities back together. With a patch size of 16 × 16 × 16 one patch
covers the volume. `process_results_test` averages the predictions of the
test-time augmentations; this config uses none, so there is one prediction.
The first output channel is the background and the second the box, and a
probability of 0.5 or more in the second channel marks a voxel of the box.

```@example tutorial
dice(a, b) = 2 * count(a .& b) / (count(a) + count(b))

predictions = Dict{String, Array{Float32, 5}}()
for group in test_groups
    image, mask, _ = quiet(() -> fetch_and_preprocess_data([group], h5, config))
    means, _, metrics = quiet(() -> evaluate_patches(image, mask, trained, trained.model, config))
    probabilities, _ = quiet(() -> process_results_test(means, metrics, mask, config))
    predictions[group] = probabilities

    predicted_box = probabilities[:, :, :, 2, 1] .>= 0.5
    true_box = mask[:, :, :, 1, 1] .== 1
    println(group, "  size ", size(probabilities), "  Dice of the box ",
        round(dice(predicted_box, true_box); digits = 3))
end
```

`process_results_test` also returns a Dice score per class. That score is
too low: the function that computes it expects the raw model output and
applies a sigmoid, and here it is given probabilities. This page therefore
computes the Dice of the thresholded mask itself.

## 8. Write a predicted mask as a NIfTI file

The thresholded mask becomes a `MedImage` with the spacing, origin and
direction that `batch_main` stored for this patient, and MedImages writes it
to disk:

```@example tutorial
group = test_groups[1]
predicted_mask = Float32.(predictions[group][:, :, :, 2, 1] .>= 0.5)

metadata = read_metadata(h5["$group/images/metadata/$(group)_1"])
prediction = medimage_from_array(
    predicted_mask;
    origin = Tuple(Float64.(metadata["origin_final"])),
    spacing = Tuple(Float64.(metadata["spacing_final"])),
    direction = Tuple(Float64.(metadata["direction_final"])),
)
close(h5)

prediction_path = joinpath(workdir, "$(group)_prediction.nii.gz")
quiet(() -> create_nii_from_medimage(prediction, prediction_path))
nothing # hide
```

Read back, the prediction lies on the same grid as the mask file the patient
came with, and the two overlap:

```@example tutorial
predicted = MedImages.load_image(prediction_path)
reference = MedImages.load_image(joinpath(root, group, "Masks", "scan.nii.gz"))

println("spacing  ", predicted.spacing, "  ", reference.spacing)
println("origin   ", predicted.origin, "  ", reference.origin)

println("Dice     ", round(dice(predicted.voxel_data .== 1, reference.voxel_data .== 1); digits = 3))
```

## 9. Let MedPipe3D store the predictions

`MedPipe3D.evaluate_test_set_test` runs step 7 for a list of patients and
stores each prediction in the HDF5 file, in the group `test_predictions`, as
a `MedImage` with the geometry of its patient. The file has to be open for
writing. The stored array holds the class probabilities, (x, y, z, class, 1):

```@example tutorial
h5open(h5_path, "r+") do h5
    quiet(() -> MedPipe3D.evaluate_test_set_test(test_groups, h5, trained.model, trained, config))
    for name in keys(h5["test_predictions"])
        stored = MedImages.load_med_image(h5, "test_predictions", name)
        println(size(stored.voxel_data), "  ", stored.spacing, "  ", stored.origin)
    end
end
```

## Next steps

- [Build the HDF5 dataset](../howto/build_the_hdf5_dataset.md) from your own
  files, with resampling and cropping.
- [Choose CPU or GPU](../howto/choose_cpu_or_gpu.md).
- [Save and resume a model](../howto/save_and_resume_a_model.md).
