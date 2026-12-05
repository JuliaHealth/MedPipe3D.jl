# Config keys

The config is a JSON file with four sections: `data`, `augmentation`,
`learning` and `model`. This page lists every key the code reads, taken from
the source. A key with the default "required" is read without a fallback, and
the function that reads it throws a `KeyError` when the key is missing.

`batch_main` and `main_loop` use different names for some settings.
`create_config` writes the names `batch_main` reads. The last section of this
page maps one set of names to the other.

## `data`

| Key | Type | Default | Read by | Meaning |
|:----|:-----|:--------|:--------|:--------|
| `channel_size_imgs` | integer | required | `batch_main` | number of image files read per patient folder, in name order |
| `channel_size_masks` | integer | required | `batch_main` | number of mask files read per patient folder |
| `resample_to_target` | boolean | required | `batch_main` | resample every file of a folder onto the grid of the folder's first file |
| `resampling.strategy` | `"set"`, `"avg"`, `"median"`, `"none"` | required | `batch_main` | how the common spacing is chosen; `null` and `false` act like `"none"`, any other value logs a warning and skips resampling |
| `resampling.target_spacing` | list of 3 numbers, or `null` | required | `batch_main` | spacing in mm for the strategy `"set"` |
| `resampling.target_size` | `"avg"` or list of 3 integers | required | `batch_main` | size every volume is cropped or padded to; `"avg"` is the rounded mean size of the dataset |
| `normalisation.normalize` | boolean | required | `batch_main` | scale each image to the range 0 to 1 |
| `normalisation.standardize` | boolean | required | `batch_main` | shift and scale each image to mean 0 and standard deviation 1 |
| `batch_size` | integer | required | `main_loop` | patients per training batch |
| `has_mask` | boolean | `false` | `main_loop` | read `masks/data` as labels; training needs `true` |

## `augmentation`

| Key | Type | Default | Read by | Meaning |
|:----|:-----|:--------|:--------|:--------|
| `processing_unit` | `"CPU"` or `"GPU"` | required by `main_loop`; `"CPU"` in `fetch_and_preprocess_data` | `main_loop` | device for loading, training and inference; `"AMD"` is accepted and means the CPU |
| `order` | list of strings | required | `apply_augmentations` | names of the augmentations to apply, in order |
| `augmentations` | list of objects | required | `apply_augmentations` | one object per augmentation: `name`, `p_rand` (probability, default `1.0`) and `params` |

`main_loop` does not call `apply_augmentations`, so `order` and
`augmentations` have no effect on training.

The `params` of each augmentation, with the defaults `create_config` offers:

| `name` | `params` |
|:-------|:---------|
| `Brightness transform` | `value` (0.2), `mode` (`"additive"` or `"multiplicative"`) |
| `Contrast augmentation transform` | `factor` (1.5) |
| `Gamma transform` | `gamma` (2.0) |
| `Gaussian noise transform` | `variance` (0.01) |
| `Rician noise transform` | `variance` (0.01) |
| `Mirror transform` | `axes` (`[1, 2, 3]`) |
| `Scale transform` | `scale_factor` (1.0), `interpolator_enum` (`"Linear_en"`) |
| `Gaussian blur transform` | `sigma` (1.0), `kernel_size` (5), `shape` (`"2D"` or `"3D"`), `processing_unit` (`"GPU"`) |
| `Simulate low-resolution transform` | `blur_sigma` (1.0), `kernel_size` (5), `downsample_scale` (2.0) |
| `Elastic deformation transform` | `strength` (1.0), `interpolator_enum` (`"Linear_en"`) |

## `learning`

| Key | Type | Default | Read by | Meaning |
|:----|:-----|:--------|:--------|:--------|
| `split.json_path` | string or `null` | required | `batch_main` | JSON file that maps `train`, `validation` and `test` to lists of text fragments; a patient whose image or mask folder path contains a fragment gets that name as its `data_split` attribute |
| `class_json_path` | string or `null` | required | `batch_main` | JSON file that maps class names to lists of text fragments, matched the same way; the name is stored as the `class` attribute |
| `Train_Val_Test_JSON` | string | `false` | `main_loop` | JSON file with the keys `train`, `validation` (or `val`, `valid`) and `test`, each a list of fragments matched against the group name and the stored file path; unmatched groups go to training |
| `test_train_validation` | list of 3 numbers, or a string such as `"(0.6, 0.2, 0.2)"` | required when the split comes from neither `Train_Val_Test_JSON` nor a `data_split` attribute | `main_loop` | shares of training, validation and test data, in that order; normalised when they do not sum to 1 |
| `shuffle` | boolean | `false` | `main_loop` | shuffle the groups with the seeded generator before the ratio split |
| `n_cross_val` | boolean | `false` | `main_loop` | train `n_folds` folds on the training and validation groups and return the state of the last fold |
| `n_folds` | integer | `false` | `main_loop` | number of folds; without it cross-validation trains nothing |
| `patch_probabilistic_oversampling` | boolean | `false` | `main_loop` | train on one patch of `patch_size` per patient instead of the whole volume |
| `patch_size` | list of 3 integers | required for patch training and for `evaluate_patches` | `main_loop`, `evaluate_patches` | patch size in voxels |
| `patch.size` | list of 3 integers | none | `evaluate_patches` | when present it replaces `patch_size` at inference |
| `oversampling_probability` | number from 0 to 1 | required for patch training | `main_loop` | probability that a training patch is centred on a labelled voxel |
| `class_JSON_path` | any | `false` | `main_loop` | any value other than `false` makes `fetch_and_preprocess_data` read the `class` attribute, which must have the form `<index>_<name>`, and multiply the mask by the index |
| `metric` | `"dice"`, `"accuracy"`, `"hausdorff"` | required for validation and test evaluation | `main_loop`, `evaluate_patches` | metric computed per class; `"hausdorff"` throws a `MethodError` on the 5-D arrays of the pipeline and cannot be used |
| `largest_connected_component` | boolean | `false` | `evaluate_patches`, `process_results_test` | keep the `n_lcc` largest connected components of each predicted class |
| `n_lcc` | integer | `1` | `evaluate_patches`, `process_results_test` | number of components kept |
| `invertible_augmentations` | boolean | `false` | `infer_model_tta` | average the prediction over flipped copies of the input |
| `n_invertible` | integer | `1` | `infer_model_tta`, `evaluate_patches` | number of flips, taken in a fixed order from the 8 axis flips |

## `model`

| Key | Type | Default | Read by | Meaning |
|:----|:-----|:--------|:--------|:--------|
| `optimizer_name` | string | required | `main_loop` | one of `Descent`, `Momentum`, `Nesterov`, `Rprop`, `RMSProp`, `Adam`, `RAdam`, `AdaMax`, `OAdam`, `AdaGrad`, `AdaDelta`, `AMSGrad`, `NAdam`, `AdamW`, `AdaBelief`, `Lion`, in any case; each runs with the defaults of Optimisers.jl |
| `loss_function_name` | string | required unless a loss function is passed as the fourth argument of `main_loop` | `main_loop` | `dice`, `l1` (or `mae`), `l2` (or `mse`), `crossentropy`; only `dice` works with the masks `batch_main` writes, the others throw a `DimensionMismatch` |
| `num_epochs` | integer or string | `10` | `main_loop` | number of epochs |
| `early_stopping` | boolean, or object with `enabled`, `patience`, `min_delta` | `false` | `main_loop` | stop when the monitored value has not improved by `min_delta` for `patience` checks; the check runs after every batch |
| `early_stopping_metric` | `"val_loss"` or `"metric"` | `"val_loss"` | `main_loop` | value monitored: the mean validation loss or the mean validation metric |
| `patience` | integer | `5` | `main_loop` | used when `early_stopping` is a boolean |
| `early_stopping_min_delta` | number | `0.001` | `main_loop` | used when `early_stopping` is a boolean |
| `save_path` | string | `"model_checkpoint.jld2"` | `save_model` | checkpoint file; `.jld2` is appended when missing |

Early stopping counts a lower value as an improvement. That is right for
`"val_loss"`. With `"metric"` and a Dice score, a rising score counts as no
improvement and uses up the patience.

## Key names of `create_config` and of `main_loop`

| Setting | Written by `create_config` | Read by `main_loop` |
|:--------|:---------------------------|:--------------------|
| split ratios | `learning.split.ratios` | `learning.test_train_validation` |
| split file | `learning.split.json_path` | `learning.Train_Val_Test_JSON` |
| class file | `learning.class_json_path` | `learning.class_JSON_path` |
| cross-validation | `learning.cross_val.enabled`, `learning.cross_val.n_folds` | `learning.n_cross_val`, `learning.n_folds` |
| patch training | `learning.patch.enabled`, `learning.patch.size`, `learning.patch.oversampling_probability` | `learning.patch_probabilistic_oversampling`, `learning.patch_size`, `learning.oversampling_probability` |
| optimiser | `model.optimizer` | `model.optimizer_name` |
| loss | `model.loss` | `model.loss_function_name` |
| early stopping | `model.early_stopping.enabled`, `.patience`, `.min_delta` | the same keys |
| monitored value | `model.early_stopping.monitor` | `model.early_stopping_metric` |

Of the names in the middle column, `batch_main` reads
`learning.split.json_path` and `learning.class_json_path`. No function reads
the others, nor `model.optimizer_args` and `learning.additional_json_paths`,
which `create_config` also writes.

The defaults `create_config` offers at its prompts are: 4 image channels,
4 mask channels, batch size 4, no resampling to the first image, spacing
strategy `"avg"`, target size `"avg"`, no standardisation or normalisation,
split ratios 0.6, 0.2, 0.2, no cross-validation, no patch oversampling, no
invertible augmentations, no shuffling, metric `"dice"`, no largest connected
component, optimiser `"Adam"` with `lr=0.001`, 50 epochs, loss `"dice"`, no
early stopping, and processing unit `"GPU"`.
