# Write a config

The config is one JSON file with the sections `data`, `augmentation`,
`learning` and `model`. `batch_main` and `main_loop` each take the path of
that file. The two functions read different key names for some of the same
settings, so a config that drives both carries both names. The
[config reference](../reference/config.md) has the full list.

```@setup config
using MedPipe3D, MedImages, JSON
include(joinpath(pkgdir(MedPipe3D), "docs", "synthetic_dataset.jl"))
workdir = mktempdir()
# the dataset of the tutorial, for the main_loop call further down
h5_path = let root = write_synthetic_patients(joinpath(workdir, "patients"))
    quiet(() -> batch_main(root, joinpath(workdir, "dataset.h5"),
        write_config(workdir, tutorial_config(); name = "tutorial.json")))
end
```

## Write the file by hand

This config builds a dataset with `batch_main` and trains on it with
`main_loop`. It is the config of the
[tutorial](../tutorials/first_segmentation.md), where both calls run.

```json
{
    "data": {
        "batch_size": 2,
        "has_mask": true,
        "channel_size_imgs": 1,
        "channel_size_masks": 1,
        "resample_to_target": false,
        "resampling": {
            "strategy": "none",
            "target_spacing": null,
            "target_size": "avg"
        },
        "normalisation": {"standardize": false, "normalize": false}
    },
    "augmentation": {
        "processing_unit": "CPU",
        "order": [],
        "augmentations": []
    },
    "learning": {
        "split": {"json_path": null},
        "class_json_path": null,
        "test_train_validation": [0.6, 0.2, 0.2],
        "shuffle": false,
        "patch_size": [16, 16, 16],
        "metric": "dice"
    },
    "model": {
        "optimizer_name": "AdaGrad",
        "loss_function_name": "dice",
        "num_epochs": 20,
        "save_path": "model"
    }
}
```

`batch_main` reads `channel_size_imgs`, `channel_size_masks`,
`resample_to_target`, `resampling`, `normalisation`, `split` and
`class_json_path`. `main_loop` and the functions for evaluation and saving
read the other keys. `test_train_validation` holds the shares of training,
validation and test data, in that order.

In the examples below, `workdir` is a temporary folder and `quiet(f)` runs
`f` with its printed output discarded.

## Answer the prompts of `create_config`

`MedPipe3D.create_config(folder, file_name)` asks for each setting on the
terminal, writes the file into `folder` and returns its path. An empty answer
takes the default shown in the prompt.

To accept every default without typing, feed it empty lines. With the
defaults `create_config` asks 24 questions:

```@example config
answers = joinpath(workdir, "answers.txt")
write(answers, "\n"^24)

config_path = open(answers) do io
    redirect_stdin(io) do
        quiet(() -> MedPipe3D.create_config(workdir, "config.json"))
    end
end

config = JSON.parsefile(config_path)
config["model"]
```

## Make a `create_config` file run `main_loop`

`create_config` writes the key names `batch_main` reads. `main_loop` stops on
such a file with `KeyError: key "test_train_validation" not found`. Add the
names `main_loop` reads with `MedPipe3D.modify_config`:

```@example config
using MedPipe3D: modify_config

add(path, value) = quiet(() -> modify_config(config, :add, path, value))

add(["learning", "test_train_validation"], config["learning"]["split"]["ratios"])
add(["model", "optimizer_name"], config["model"]["optimizer"])
add(["model", "loss_function_name"], config["model"]["loss"])

change(path, value) = quiet(() -> modify_config(config, :modify, path, value))

change(["learning", "patch", "size"], [16, 16, 16])       # null by default; evaluate_patches needs a size
change(["augmentation", "processing_unit"], "CPU")        # "GPU" by default
change(["model", "num_epochs"], 1)                        # 50 by default

write(config_path, JSON.json(config, 4))
sort(collect(keys(config["model"])))
```

With these keys the file trains. `h5_path` is the dataset of the tutorial, ten
patients of which six are training data. With the default batch size of 4 one
epoch is two optimiser steps. The default of 4 image and 4 mask channels does
not matter here, because only `batch_main` reads the channel counts:

```@example config
tstate = quiet(() -> main_loop(h5_path, config_path, 42))
tstate.step
```

`modify_config(config, action, path, value)` takes `:add`, `:modify` or
`:remove`. It warns and leaves the config unchanged when `:add` meets an
existing key or `:modify` a missing one.

`main_loop` ignores `model.optimizer_args`: the optimiser runs with the
default learning rate of Optimisers.jl, and no config key changes it. It also
ignores
`model.early_stopping.monitor`; set `model.early_stopping_metric` to
`"val_loss"` or `"metric"` instead.

## Add augmentations

`MedPipe3D.apply_augmentations(batch, config_path)` applies the entries of
`augmentation.augmentations` in the order given by `augmentation.order`. Each
entry has a `name`, a probability `p_rand` and its `params`. This config
mirrors every volume along the first axis. The
[config reference](../reference/config.md#augmentation) lists the ten names
and their parameters:

```@example config
using Random

augmentation = Dict(
    "augmentation" => Dict(
        "order" => ["Mirror transform"],
        "augmentations" => [
            Dict("name" => "Mirror transform", "p_rand" => 1.0, "params" => Dict("axes" => [1])),
        ],
    ),
)
augmentation_path = joinpath(workdir, "augmentation.json")
write(augmentation_path, JSON.json(augmentation, 4))

batch = rand(Xoshiro(1), Float32, 8, 8, 8, 1, 2)      # (x, y, z, channels, batch)
augmented = quiet(() -> MedPipe3D.apply_augmentations(copy(batch), augmentation_path))
augmented == reverse(batch; dims = 1)
```

`main_loop` does not call `apply_augmentations`. To train on augmented
batches, apply it in your own training loop.
