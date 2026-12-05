# Build the documentation:
#
#     julia --project=docs -e 'using Pkg; Pkg.develop([PackageSpec(path="."), PackageSpec(url="https://github.com/JuliaHealth/MedImages.jl"), PackageSpec(url="https://github.com/JuliaHealth/MedEval3D.jl")]); Pkg.instantiate()'
#     julia --project=docs docs/make.jl
#
# The tutorial, the ecosystem example and the how-to guides run their code during
# the build, on the CPU and on synthetic data; a failing block fails the build.
# The ecosystem example scores a mask with MedEval3D. Its MedEye3d step is a
# plain code block with pasted output, so the build needs neither MedEye3d nor a
# window.

# MedPipe3D first: it loads Wandb (PythonCall) before MedImages (PyCall).
using MedPipe3D
using Documenter, DocumenterVitepress

makedocs(;
    modules = [MedPipe3D],
    sitename = "MedPipe3D.jl",
    authors = "Jakub Mitura and contributors",
    repo = Documenter.Remotes.GitHub("JuliaHealth", "MedPipe3D.jl"),
    format = DocumenterVitepress.MarkdownVitepress(;
        repo = "github.com/JuliaHealth/MedPipe3D.jl",
        devbranch = "master",
        devurl = "dev",
    ),
    pages = [
        "Home" => "index.md",
        "Tutorial" => "tutorials/first_segmentation.md",
        "Ecosystem: one worked example" => "ecosystem.md",
        "How-to guides" => [
            "Write a config" => "howto/write_a_config.md",
            "Build the HDF5 dataset" => "howto/build_the_hdf5_dataset.md",
            "Choose CPU or GPU" => "howto/choose_cpu_or_gpu.md",
            "Save and resume a model" => "howto/save_and_resume_a_model.md",
        ],
        "Reference" => [
            "Config keys" => "reference/config.md",
            "API" => "reference/api.md",
        ],
        "Explanation" => [
            "Pipeline stages and data layout" => "explanation/pipeline.md",
        ],
    ],
    # the API page lists every docstring; names without one are not an error
    checkdocs = :none,
)

DocumenterVitepress.deploydocs(;
    repo = "github.com/JuliaHealth/MedPipe3D.jl",
    devbranch = "master",
    push_preview = true,
)
