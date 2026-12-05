# Build the HDF5 dataset

[`batch_main`](@ref) reads a folder of patients and writes one HDF5 file that
[`main_loop`](@ref) trains on.

```@setup dataset
using MedPipe3D, MedImages, HDF5, JSON
include(joinpath(pkgdir(MedPipe3D), "docs", "synthetic_dataset.jl"))
workdir = mktempdir()
root = write_synthetic_patients(joinpath(workdir, "patients"); n = 4, channels = 2)
```

## Lay out the files

Give every patient one folder. Inside it, put the image files in a folder
whose name contains `image` and the mask files in a folder whose name contains
`mask`. Upper and lower case do not matter. The files can be in any format
`MedImages.load_image` reads, NIfTI among them.

The examples on this page use four synthetic patients with two image files and
two mask files each. `root` is the folder that holds them, `workdir` a
temporary folder for the output, and `quiet(f)` runs `f` with its printed
output discarded.

```@example dataset
for (dir, _, files) in walkdir(joinpath(root, "patient_01"))
    isempty(files) || println(relpath(dir, root), ": ", files)
end
```

`batch_main` sorts the files of a folder by name and stacks the first
`data.channel_size_imgs` image files and the first `data.channel_size_masks`
mask files as channels. A folder with fewer files stops the run with an error
that names the folder.

## Set the preprocessing

These keys of the `data` section decide what `batch_main` does to the volumes,
in this order:

1. `resample_to_target: true` resamples every file of an `image` or `mask`
   folder onto the grid of the first file in that folder.
2. `resampling.strategy` brings all files to one spacing: `"set"` uses
   `resampling.target_spacing`, `"avg"` and `"median"` use the mean or median
   spacing of the dataset, `"none"` leaves the spacing alone.
3. `normalisation.normalize: true` scales each image to the range 0 to 1, and
   `normalisation.standardize: true` shifts and scales it to mean 0 and
   standard deviation 1. Masks are left as they are.
4. `resampling.target_size` crops or pads every volume around its centre to
   one size: `"avg"` uses the mean size of the dataset, a list such as
   `[128, 128, 64]` sets it.

Images are interpolated linearly and masks with the nearest neighbour.

This config reads two channels, resamples to a spacing of 1.5 × 2.5 × 2.5 mm
and sets the size to 8 × 12 × 8 voxels:

```@example dataset
config = tutorial_config()
config["data"]["channel_size_imgs"] = 2
config["data"]["channel_size_masks"] = 2
config["data"]["resampling"] = Dict(
    "strategy" => "set",
    "target_spacing" => [1.5, 2.5, 2.5],
    "target_size" => [8, 12, 8],
)
config_path = write_config(workdir, config)
nothing # hide
```

`tutorial_config` returns the config of the
[tutorial](../tutorials/first_segmentation.md) as a `Dict`, and `write_config`
writes it as JSON. Both are defined in `docs/synthetic_dataset.jl`.

## Run `batch_main`

```@example dataset
h5_path = quiet(() -> batch_main(root, joinpath(workdir, "dataset.h5"), config_path))
basename(h5_path)
```

The arguments are the folder of patients, the HDF5 file to write and the
config file. `batch_main` returns the path of the HDF5 file. Always pass the
config path. Without it `batch_main` tries to create a config at the prompt
and fails.

`batch_main` holds every volume of the dataset in memory at once.

## Check the result

[`print_hdf5_contents`](@ref) prints every group, dataset and attribute. For
one patient of this dataset, the arrays and one of the metadata groups are:

```@example dataset
h5open(h5_path, "r") do h5
    println("groups        ", keys(h5))
    println("images/data   ", size(h5["patient_01/images/data"]))
    println("masks/data    ", size(h5["patient_01/masks/data"]))
    println("metadata      ", keys(h5["patient_01/images/metadata"]))
    metadata = MedPipe3D.read_metadata(h5["patient_01/images/metadata/patient_01_2"])
    for key in ("shape_org", "spacing_org", "origin_org", "shape_final", "spacing_final", "origin_final")
        println(rpad(key, 14), metadata[key])
    end
end
```

The source files have 16 × 16 × 16 voxels at 0.75 × 1.25 × 2.5 mm. Resampling
to 1.5 × 2.5 × 2.5 mm gives 8 × 8 × 16 voxels. The target size then pads the
second axis from 8 to 12 voxels with zeros and cuts the third from 16 to 8.
`origin_final` is the position of the first voxel of the stored array, so it
moves with the padding and the cut.

## Read the arrays back

`MedPipe3D.load_images_from_hdf5` returns the volumes and their metadata.
Each of the four results takes three indices: the patient, an index that is
always 1, and the channel:

```@example dataset
images, image_metadata, masks, mask_metadata = MedPipe3D.load_images_from_hdf5(h5_path)
length(images), size(images[1][1][2]), image_metadata[1][1][2]["name"]
```

## Export the dataset as NIfTI files

`MedPipe3D.convert_hdf5_to_medimages` writes every stored channel as a NIfTI
file with the `_final` geometry. The names end in `_image_after` and
`_mask_after`, for "after preprocessing":

```@example dataset
export_dir = mkpath(joinpath(workdir, "export"))
quiet(() -> MedPipe3D.convert_hdf5_to_medimages(h5_path, export_dir))
readdir(export_dir)[1:4]
```

```@example dataset
exported = MedImages.load_image(joinpath(export_dir, "patient_01_2_image_after.nii.gz"))
size(exported.voxel_data), exported.spacing, exported.origin
```

The export loads each source file again for the fields the HDF5 file does not
hold, such as the image type. It fails when the files have moved since
`batch_main` ran.

## Assign the splits when building

`learning.split.json_path` names a JSON file that maps `train`, `validation`
and `test` to lists of text fragments. A patient whose folder path contains a
fragment gets that split as the `data_split` attribute of its metadata, and
`main_loop` then uses the attribute and ignores
`learning.test_train_validation`:

```@example dataset
split_path = joinpath(workdir, "split.json")
write(split_path, JSON.json(Dict(
    "train" => ["patient_01", "patient_02"],
    "validation" => ["patient_03"],
    "test" => ["patient_04"],
)))

config["learning"]["split"] = Dict("json_path" => split_path)
split_config_path = write_config(workdir, config; name = "split_config.json")
split_h5_path = quiet(() -> batch_main(root, joinpath(workdir, "split_dataset.h5"), split_config_path))

using Random
h5open(split_h5_path, "r") do h5
    MedPipe3D.proc_hdf5(h5, config, Xoshiro(1))
end
```

## Limits

`batch_main` moves the origin of a cropped or padded volume with
`MedImages.crop_mi` and `MedImages.pad_mi`. For a direction matrix that
rotates or shears the axes these return a wrong origin; see
[Spatial metadata](../explanation/pipeline.md#Spatial-metadata). Images with
a diagonal direction matrix are not affected.
