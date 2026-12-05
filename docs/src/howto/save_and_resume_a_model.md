# Save and resume a model

[`main_loop`](@ref) returns a `Lux.Training.TrainState`. It holds the model,
its parameters and states, the optimiser state and the number of optimiser
steps taken. `main_loop` does not write it to disk.

```@setup resume
using MedPipe3D, MedImages, HDF5, JSON
include(joinpath(pkgdir(MedPipe3D), "docs", "synthetic_dataset.jl"))
workdir = mktempdir()
config = tutorial_config(; epochs = 2, save_path = joinpath(workdir, "checkpoints", "run1"))
config_path = write_config(workdir, config)
h5_path = let root = write_synthetic_patients(joinpath(workdir, "patients"))
    quiet(() -> batch_main(root, joinpath(workdir, "dataset.h5"), config_path))
end
```

The examples on this page train on the dataset of the
[tutorial](../tutorials/first_segmentation.md) for two epochs. `h5_path` and
`config_path` point to that dataset and its config, `config` is the parsed
config, and `quiet` discards the progress output.

```@example resume
tstate = quiet(() -> main_loop(h5_path, config_path, 42))
tstate.step
```

## Save

Set `model.save_path` in the config and pass the state and the parsed config
to `MedPipe3D.save_model`:

```@example resume
using MedPipe3D: save_model

config["model"]["save_path"] = joinpath(workdir, "checkpoints", "run1")
checkpoint = quiet(() -> save_model(tstate, config))
relpath(checkpoint, workdir)
```

`save_model` creates the folder, appends `.jld2` when the path does not end
in it, and returns the absolute path. Without `model.save_path` it writes
`model_checkpoint.jld2` into the working directory.

The file holds three entries:

```@example resume
using JLD2

saved = JLD2.load(checkpoint)
sort(collect(keys(saved)))
```

`config` is the config passed to `save_model` and `saved_at` the time of the
call as a string.

## Load

```@example resume
restored = JLD2.load(checkpoint, "tstate")
restored.step, restored.parameters == tstate.parameters
```

Load the file in a session that has MedPipe3D loaded. In a session with JLD2
alone, JLD2 warns that the types do not exist and returns placeholder objects
(`JLD2.ReconstructedStatic`) in place of the state and its model.

## Predict with the loaded state

The state carries its model. `MedPipe3D.infer_model` runs it in test mode on
an (x, y, z, channels, batch) array and returns the raw output, one channel
per class. A sigmoid turns it into probabilities, and a probability of 0.5 or
more in the second channel marks the foreground. `patient_10` is one of the
two test patients:

```@example resume
using MedPipe3D: infer_model, fetch_and_preprocess_data

image, mask = h5open(h5_path, "r") do h5
    quiet(() -> fetch_and_preprocess_data(["patient_10"], h5, config))
end
logits, _ = infer_model(restored, restored.model, image)
foreground = 1 ./ (1 .+ exp.(-logits[:, :, :, 2, 1])) .>= 0.5
size(logits), count(foreground)
```

## Resume training

`main_loop` always starts from new parameters. To continue from a loaded
state, call `MedPipe3D.epoch_loop` with it. `epoch_loop` takes the number of
epochs, the training and validation groups, the open HDF5 file, the model, the
state, the config, the loss function and the number of classes, here 2 for
background and foreground. `MedPipe3D.proc_hdf5` returns the same split
`main_loop` used:

```@example resume
using Random
using MedPipe3D: epoch_loop, proc_hdf5, get_loss_function

resumed = h5open(h5_path, "r") do h5
    groups = proc_hdf5(h5, config, Xoshiro(42))
    loss = get_loss_function(config["model"]["loss_function_name"])
    quiet(() -> epoch_loop(3, groups["train"], groups["validation"], h5,
        restored.model, restored, config, loss, 2))
end
resumed.step
```

Two epochs before the checkpoint and three after it make five epochs of three
steps. The optimiser state comes from the checkpoint, so AdaGrad continues
with the sums of squared gradients it had when the state was saved.
