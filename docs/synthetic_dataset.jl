# docs/synthetic_dataset.jl
# The synthetic patients of the tutorial, for the how-to guides: their hidden
# setup blocks include this file. Needs MedPipe3D, MedImages and JSON loaded.

using Random

quiet(f) = redirect_stdout(f, devnull)

"""
Write `n` patients under `root`, each with `channels` 16×16×16 image files in
`Images/` and as many mask files in `Masks/`: Gaussian noise with one bright
box, and the box as the mask.
"""
function write_synthetic_patients(root; n = 10, channels = 1, sz = (16, 16, 16),
    spacing = (0.75, 1.25, 2.5), rng = Xoshiro(2026))
    for p in 1:n
        lo = rand(rng, 3:5, 3)
        hi = lo .+ rand(rng, 5:7, 3)
        mask = zeros(Float32, sz)
        mask[lo[1]:hi[1], lo[2]:hi[2], lo[3]:hi[3]] .= 1
        for c in 1:channels
            image = mask .+ 0.1f0 .* randn(rng, Float32, sz)
            for (folder, voxels) in (("Images", image), ("Masks", mask))
                dir = mkpath(joinpath(root, "patient_" * lpad(p, 2, '0'), folder))
                volume = MedPipe3D.medimage_from_array(voxels; spacing = spacing,
                    origin = (-12.5 + p, 30.25, 100.0))
                quiet(() -> MedImages.create_nii_from_medimage(volume, joinpath(dir, "scan_$c.nii.gz")))
            end
        end
    end
    return root
end

"The config of the tutorial as a Dict; `epochs` and `save_path` go into the model section."
function tutorial_config(; epochs = 20, save_path = "model")
    return Dict{String, Any}(
        "data" => Dict{String, Any}(
            "batch_size" => 2,
            "has_mask" => true,
            "channel_size_imgs" => 1,
            "channel_size_masks" => 1,
            "resample_to_target" => false,
            "resampling" => Dict{String, Any}(
                "strategy" => "none", "target_spacing" => nothing, "target_size" => "avg"),
            "normalisation" => Dict{String, Any}("standardize" => false, "normalize" => false),
        ),
        "augmentation" => Dict{String, Any}(
            "processing_unit" => "CPU", "order" => [], "augmentations" => []),
        "learning" => Dict{String, Any}(
            "split" => Dict{String, Any}("json_path" => nothing),
            "class_json_path" => nothing,
            "test_train_validation" => [0.6, 0.2, 0.2],
            "shuffle" => false,
            "patch_size" => [16, 16, 16],
            "metric" => "dice",
        ),
        "model" => Dict{String, Any}(
            "optimizer_name" => "AdaGrad",
            "loss_function_name" => "dice",
            "num_epochs" => epochs,
            "save_path" => save_path,
        ),
    )
end

"Write `config` as JSON into `dir` and return the path."
function write_config(dir, config; name = "config.json")
    path = joinpath(dir, name)
    write(path, JSON.json(config, 4))
    return path
end
