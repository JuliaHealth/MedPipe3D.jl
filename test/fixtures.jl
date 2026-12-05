# test/fixtures.jl
# Synthetic data for the tests: NIfTI files written with MedImages, the config
# both halves of the pipeline read, and a silencer. Nothing is downloaded.

"""
    quiet(f)

Run `f` with standard output discarded. The pipeline prints every batch and
every patch, and MedImages prints every file it writes.
"""
quiet(f) = redirect_stdout(f, devnull)

# World coordinate of the voxel with 1-based index `idx`: origin + D * (spacing .* (idx - 1)).
# `direction` is the 9-tuple MedImages stores, row-major.
function world_coordinate(idx, origin, spacing, direction)
    D = permutedims(reshape(collect(Float64, direction), 3, 3))
    return collect(Float64, origin) .+ D * (collect(Float64, spacing) .* (collect(idx) .- 1))
end

const FIXTURE_SPACING = (0.75, 1.25, 2.5)        # exact in Float32, the precision of a NIfTI header
const FIXTURE_ORIGIN = (-12.5, 30.25, 100.0)
const FIXTURE_DIRECTION = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

"""
    write_nifti_dataset(root; n, sz, spacing, origin, direction, channels, rng) -> root

Write the folder tree `batch_main` reads:

    root/patient_01/Images/ch_1.nii.gz ...   `channels` image files
    root/patient_01/Masks/ch_1.nii.gz  ...   `channels` mask files

Each volume holds one box of intensity 1 on Gaussian noise (σ = 0.1) and the
box as its mask. Patient `p` has its origin shifted by `p` mm along x, so that
the patients differ in spatial metadata.
"""
function write_nifti_dataset(
    root::String;
    n::Int = 5,
    sz::NTuple{3,Int} = (16, 16, 16),
    spacing = FIXTURE_SPACING,
    origin = FIXTURE_ORIGIN,
    direction = FIXTURE_DIRECTION,
    channels::Int = 1,
    rng = Xoshiro(2026),
)
    for p in 1:n
        lo = rand(rng, 3:5, 3)
        hi = lo .+ rand(rng, 5:7, 3)
        mask = zeros(Float32, sz)
        mask[lo[1]:hi[1], lo[2]:hi[2], lo[3]:hi[3]] .= 1
        patient = joinpath(root, "patient_" * lpad(p, 2, '0'))
        for c in 1:channels
            image = mask .+ 0.1f0 .* randn(rng, Float32, sz)
            for (folder, voxels) in (("Images", image), ("Masks", mask))
                dir = mkpath(joinpath(patient, folder))
                mi = medimage_from_array(
                    voxels;
                    spacing = spacing,
                    origin = (origin[1] + p, origin[2], origin[3]),
                    direction = direction,
                )
                quiet(() -> create_nii_from_medimage(mi, joinpath(dir, "ch_$c.nii.gz")))
            end
        end
    end
    return root
end

"""
    pipeline_config(; kwargs...) -> Dict{String, Any}

One config with the keys `batch_main` reads and the keys `main_loop` reads. The
two halves of the package use different names for the same setting (see
test_known_issues.jl), so a config that drives both carries both sets.

Keyword arguments override single entries as `section__key = value`, for
example `model__num_epochs = 3`.
"""
function pipeline_config(; kwargs...)
    cfg = Dict{String,Any}(
        "data" => Dict{String,Any}(
            "batch_size" => 2,
            "has_mask" => true,
            # read by batch_main
            "channel_size_imgs" => 1,
            "channel_size_masks" => 1,
            "resample_to_target" => false,
            "resampling" => Dict{String,Any}(
                "strategy" => "none",
                "target_spacing" => nothing,
                "target_size" => "avg",
            ),
            "normalisation" => Dict{String,Any}("standardize" => false, "normalize" => false),
        ),
        "augmentation" => Dict{String,Any}(
            "processing_unit" => "CPU",
            "order" => Any[],
            "augmentations" => Any[],
        ),
        "learning" => Dict{String,Any}(
            # read by batch_main
            "split" => Dict{String,Any}("json_path" => nothing, "ratios" => [0.6, 0.2, 0.2]),
            "class_json_path" => nothing,
            # read by main_loop and the functions it calls
            "test_train_validation" => [0.6, 0.2, 0.2],
            "shuffle" => false,
            "patch_size" => [8, 8, 8],
            "patch_probabilistic_oversampling" => false,
            "oversampling_probability" => 0.5,
            "metric" => "dice",
            "largest_connected_component" => false,
            "n_lcc" => 1,
        ),
        "model" => Dict{String,Any}(
            "optimizer_name" => "Adam",
            "loss_function_name" => "dice",
            "num_epochs" => 1,
        ),
    )
    for (k, v) in kwargs
        section, key = split(string(k), "__")
        cfg[section][key] = v
    end
    return cfg
end

"Write `cfg` as JSON to a new file in `dir` and return the path."
function write_config(dir::String, cfg::Dict; name::String = "config_$(rand(UInt32)).json")
    path = joinpath(dir, name)
    open(io -> print(io, JSON.json(cfg, 4)), path, "w")
    return path
end

"""
    write_sphere_hdf5(path; n, s, rng, data_split) -> path

Write `n` volumes of `s`³ voxels straight to an HDF5 file in the layout
`main_loop` reads, without going through NIfTI: groups "0" to "n-1", each with
`images/data` (Float32) and `masks/data` (UInt32) of size (s, s, s, 1). Each
volume holds one sphere of intensity 1 on Gaussian noise. `data_split`, a vector
of "train", "validation" or "test" per volume, is written as the `data_split`
attribute when given.
"""
function write_sphere_hdf5(path::String; n::Int = 10, s::Int = 16, rng = Xoshiro(2026), data_split = nothing)
    h5open(path, "w") do fid
        for i in 1:n
            c = rand(rng, 6:11, 3)
            r = rand(rng, 3:5)
            label = [(x - c[1])^2 + (y - c[2])^2 + (z - c[3])^2 <= r^2 for x in 1:s, y in 1:s, z in 1:s]
            image = Float32.(label) .+ 0.1f0 .* randn(rng, Float32, s, s, s)
            grp = create_group(fid, string(i - 1))
            for (kind, data) in (("images", image), ("masks", UInt32.(label)))
                g = create_group(grp, kind)
                g["data"] = reshape(data, s, s, s, 1)
                meta = create_group(create_group(g, "metadata"), "0")
                data_split === nothing || write_attribute(meta, "data_split", data_split[i])
            end
        end
    end
    return path
end
