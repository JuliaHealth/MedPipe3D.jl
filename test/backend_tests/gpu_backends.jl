# test/backend_tests/gpu_backends.jl
# Loads the GPU package that can run on this machine, so that MedPipe3D's
# device selection (MLDataDevices) can see it.
#
# MEDPIPE3D_TEST_BACKENDS selects it:
#   "auto" (default)  Metal on Apple Silicon, CUDA when an NVIDIA driver is present
#   "none"            CPU only
#   "metal", "cuda", or "metal,cuda"
#
# Metal.jl and CUDA.jl are weak dependencies of MedPipe3D, so the selected one
# has to be in the environment before the tests start:
#
#     julia --project -e 'using Pkg; Pkg.add("Metal"); Pkg.test()'
#
# This file does not add it. Adding Metal.jl once the sources are loaded
# downgrades GPUCompiler and LLVM under packages that already use them, and
# Metal.jl then fails to precompile.
#
# A selected package that is not installed, or that loads but reports
# `functional() == false` (for example Metal on a hosted macOS runner without a
# usable GPU), is left unused: the GPU tests log a skip and the CPU tests still
# run.
#
# Include this file at top level: it loads packages with `@eval`, and their
# names only become callable in statements that start after it returns.

function load_gpu_test_package(pkg::String)
    if Base.find_package(pkg) === nothing
        @info "$pkg tests selected but $pkg.jl is not in the test environment; add it before Pkg.test() to run them"
        return
    end
    try
        @eval Main using $(Symbol(pkg))
        mod = Base.invokelatest(getfield, Main, Symbol(pkg))
        if !Base.invokelatest(mod.functional)
            @info "$pkg.jl loaded but $pkg.functional() is false; GPU tests will not use it"
        end
    catch e
        @warn "$pkg tests selected but $pkg.jl could not be loaded" exception = (e, catch_backtrace())
    end
    return
end

let requested = lowercase(strip(get(ENV, "MEDPIPE3D_TEST_BACKENDS", "auto")))
    names = requested == "auto" ? String[] : String.(strip.(split(requested, ",")))
    want_metal = requested == "auto" ? (Sys.isapple() && Sys.ARCH === :aarch64) : ("metal" in names)
    want_cuda = requested == "auto" ? (Sys.which("nvidia-smi") !== nothing) : ("cuda" in names)
    want_cuda && load_gpu_test_package("CUDA")
    want_metal && load_gpu_test_package("Metal")
end
