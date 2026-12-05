# test/test_package.jl
# MedPipe3D as a user gets it: a fresh Julia process that loads the package and
# nothing else first. The test process itself has already loaded more.

@testset "package load in a fresh process" begin
    script = """
        using MedPipe3D
        loaded = Set(string(k.name) for k in keys(Base.loaded_modules))
        println("gpu_packages=", sort(collect(intersect(loaded, Set(["CUDA", "LuxCUDA", "Metal"])))))
        println("exports=", sort(names(MedPipe3D)))
        println("dates_jld2=", isdefined(MedPipe3D, :Dates) && isdefined(MedPipe3D, :JLD2))
        using MedImages
        println("resample_owner=", parentmodule(resample_to_spacing))
        println("device=", typeof(MedPipe3D.processing_device("CPU")).name.name)
        """
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`
    out = read(pipeline(cmd; stderr = devnull), String)

    # using MedPipe3D loads no GPU package: CUDA, LuxCUDA and Metal are weak dependencies
    @test occursin("gpu_packages=String[]", out)
    @test occursin("exports=[:MedPipe3D, :batch_main, :main_loop, :print_hdf5_contents]", out)
    # save_model needs both; they were in [deps] but not imported
    @test occursin("dates_jld2=true", out)
    # MedPipe3D used to export a placeholder resample_to_spacing, which made the
    # name ambiguous after `using MedPipe3D, MedImages`
    @test occursin("resample_owner=MedImages", out)
    @test occursin("device=CPUDevice", out)
end

@testset "device selection on the CPU" begin
    @test processing_device("CPU") isa MLDataDevices.CPUDevice
    @test processing_device("AMD") isa MLDataDevices.CPUDevice
    @test select_device(false) isa MLDataDevices.CPUDevice
    @test_throws ErrorException processing_device("TPU")
    x = rand(Float32, 3, 3, 3)
    @test backend_check("CPU", x) === x
end
