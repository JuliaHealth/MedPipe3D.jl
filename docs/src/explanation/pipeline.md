# Pipeline stages and data layout

`batch_main` writes one HDF5 file from a folder of image files, once.
`main_loop` and the evaluation functions read that file as often as needed.
This page describes what each stage does, the layout of the file and the
arrays, and where the spatial metadata is kept.

## The stages

```
patient folders          batch_main            HDF5 file           main_loop            TrainState
(NIfTI, via MedImages) ─────────────────────▶ (arrays, metadata) ───────────────────▶ (model, parameters)
                                                    │                                      │
                                                    │        evaluate_test_set_test        │
                                                    └──────────────────┬───────────────────┘
                                                                       ▼
                                                     predictions as MedImage, with metadata
```

### 1. Dataset creation: `batch_main`

`batch_main(main_folder, save_path, config_path)` runs the same four steps for
the image files and for the mask files:

1. `load_channel_data` loads every file with `MedImages.load_image` and
   records its path, size, spacing, origin and direction.
2. `preprocess_channel_data` resamples to a common spacing, normalises the
   intensities of images, and crops or pads to a common size. It uses the
   MedImages functions `resample_to_image`, `resample_to_spacing`, `crop_mi`
   and `pad_mi`, which update origin and spacing together with the voxels.
   Images are interpolated linearly, masks with the nearest neighbour.
3. `assemble_tensor` records the size, spacing, origin and direction of each
   processed volume and stacks the volumes into one array.
4. `save_to_hdf5` writes one group per patient.

All volumes of the dataset are in memory at once during this stage.

### 2. Splitting: `proc_hdf5`

`main_loop` starts by assigning the patient groups to training, validation and
test sets. `proc_hdf5` uses the first of three sources that applies: the JSON
file named by `learning.Train_Val_Test_JSON`, a `data_split` attribute in the
metadata of the groups, or the ratios in `learning.test_train_validation`.
For the ratios it sorts the groups by name, shuffles them when
`learning.shuffle` is set, and cuts the list in the order training,
validation, test.

### 3. Training: `main_loop`, `epoch_loop`, `train_epoch`

`main_loop(hdf5_path, config_path, rng_seed)` builds the model with
`create_segmentation_model`: two 3 × 3 × 3 convolutions, each followed by
instance normalisation and ReLU, and a 1 × 1 × 1 convolution. It has one
input channel per image channel and one output channel per class. Without a
class file there are two classes, background and foreground. `main_loop` has
no option for another model.

`epoch_loop` runs `train_epoch` and then `evaluate_validation` for every
epoch. `train_epoch` reads `data.batch_size` patients per step with
`fetch_and_preprocess_data`, either as whole volumes or, with
`learning.patch_probabilistic_oversampling`, as one patch per patient. Each
step differentiates the loss with Zygote and updates the parameters through
`Lux.Training.single_train_step!`.

`main_loop` returns the `Lux.Training.TrainState`. It does not save it and
does not evaluate the test set.

### 4. Evaluation: `evaluate_test_set_test`

`evaluate_test_set_test(test_groups, h5, model, tstate, config)` handles one
test patient at a time:

1. `fetch_and_preprocess_data` reads the image and the mask.
2. `evaluate_patches` pads the image to a multiple of the patch size, cuts it
   into non-overlapping patches, runs `infer_model_tta` on each patch and puts
   the class probabilities back together. With
   `learning.invertible_augmentations`, `infer_model_tta` predicts
   `learning.n_invertible` flipped copies of the patch, flips the predictions
   back and returns their mean and standard deviation.
3. `process_results_test` averages the predictions when there are several
   and, when configured, keeps the largest connected components.
4. `save_results_test` calls `process_and_save_medimage_test`, which stores
   the prediction in the HDF5 file as a `MedImage`, in the group
   `test_predictions`. The file has to be open for writing
   (`h5open(path, "r+")`). `MedImages.load_med_image(h5, "test_predictions",
   name)` reads a prediction back; step 9 of the
   [tutorial](../tutorials/first_segmentation.md) does both.

`infer_model_tta` applies a sigmoid to each output channel on its own, so the
class probabilities of a voxel do not sum to 1. A voxel belongs to a class
when the probability of that channel is 0.5 or more.

## Array layout

Every array in the pipeline has the spatial axes first:

| Where | Axes |
|:------|:-----|
| `MedImage.voxel_data` of one file | (x, y, z) |
| `images/data` and `masks/data` in the HDF5 file | (x, y, z, channel) |
| batches, model input and model output | (x, y, z, channel, batch) |

The channel axis of a model input holds the image files of a patient (the
modalities). The channel axis of a model output holds the classes, with the
background first. With one mask channel, the Dice loss and the Dice metric
read it as class indices: 0 for the background, 1 for the foreground. With
as many mask channels as classes they read the channels as one mask per
class.

## HDF5 layout

`batch_main` writes one group per patient folder, named after the folder:

```
/patient_01
    /images
        data                      Float32 (x, y, z, channel)
        /metadata
            /patient_01_1         attributes of channel 1
            /patient_01_2         attributes of channel 2
    /masks
        data                      (x, y, z, channel)
        /metadata
            /patient_01_1
/patient_02
    ...
/test_predictions                 written by evaluate_test_set_test
    <one MedImage per prediction>
```

Each metadata group holds these attributes. An attribute without a value,
such as `class` in a dataset without a class file, is not written.

| Attribute | Content |
|:----------|:--------|
| `file_path` | path of the source file |
| `name` | `<patient folder>_<channel index>` |
| `shape_org`, `spacing_org`, `origin_org`, `direction_org` | geometry of the source file |
| `type_org` | image type MedImages assigned to the source file |
| `patient_uid_org` | patient id MedImages read from the source file |
| `shape_final`, `spacing_final`, `origin_final`, `direction_final` | geometry of the stored array |
| `data_split` | split name from `learning.split.json_path`, when one matched |
| `class` | class name from `learning.class_json_path`, when one matched |

## Spatial metadata

A stored array differs from its source file whenever `batch_main` resampled,
cropped or padded it. The `_final` attributes describe the stored array:
`spacing_final` after resampling, `origin_final` as the position of the first
stored voxel, `direction_final` as the 9 direction cosines in row-major order.
With them, the world coordinate of a stored voxel with 1-based index `i` is

```
origin_final + D * (spacing_final .* (i .- 1))
```

where `D` is `direction_final` as a 3 × 3 matrix.

The training arrays carry no metadata. The functions that write images read
it back from the HDF5 file:

- `process_and_save_medimage_test`, called by `evaluate_test_set_test`, gives
  the prediction the `_final` origin, spacing and direction of the first image
  channel of its patient.
- `convert_hdf5_to_medimages` writes every stored channel as a NIfTI file with
  its `_final` geometry.

Both go through `final_spatial_metadata(meta, source_image)`. For an HDF5
file that was not written by `batch_main` and has no `_final` attributes, it
returns the geometry of the source file. Both also load the source file named
in `file_path`, for the image type and the patient fields, so the source
files have to stay where they were.

`test/test_spatial_metadata.jl` checks this chain with one marker voxel per
volume, whose world coordinate has to be the same at every stage.

`batch_main` moves the origin with `MedImages.crop_mi` and `MedImages.pad_mi`.
For a direction matrix that rotates or shears the axes, these two functions
use the diagonal of the matrix only and return a wrong origin. Images whose
direction matrix is diagonal are not affected.

## Two config schemas

`create_config` and `main_loop` name some settings differently:
`learning.split.ratios` against `learning.test_train_validation`,
`model.optimizer` against `model.optimizer_name`. `batch_main` reads its keys
under the names `create_config` writes. A config file for the whole pipeline
therefore carries the `batch_main` keys and the `main_loop` names, and the
[config reference](../reference/config.md) maps each name to its counterpart.

## Python

MedPipe3D has two Python bridges in one process. MedImages depends on PyCall
and calls SimpleITK through it in its orientation functions. Wandb.jl, a
dependency of MedPipe3D, uses PythonCall and imports the `wandb` module;
MedPipe3D loads it and does not log to it, so no account is needed. Both
bridges have to load the same `libpython`, which is why the installation sets
`PYTHON`, `JULIA_PYTHONCALL_EXE` and `JULIA_CONDAPKG_BACKEND=Null`, and why
MedPipe3D has to be loaded before MedImages.
