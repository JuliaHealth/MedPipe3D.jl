
include("./Utils.jl")
include("./Spatial_metadata_change.jl")
include("./Resample_to_target.jl")
using Random, Statistics, KernelAbstractions, Distributions, Interpolations





0
"""
`augment_brightness(image::Union{MedImage,Array{Float32, 3}}, value::Float64, mode::String)::Union{MedImage,Array{Float32, 3}}`

Adjust the brightness of an image either additively or multiplicatively.
Supports `MedImage` or 3D `Float32` arrays.

# Arguments
- `image`: The input image.
- `value`: The value to adjust the brightness by.
- `mode`: Adjustment mode, either "additive" which adds `value` to each voxel
  or "multiplicative" which multiplies each voxel by `value`.

# Returns
- `MedImage` or `Array`: The brightness-adjusted image, with the same type as the input.

# Errors
Throws an error if the mode is neither "additive" nor "multiplicative".
"""
function augment_brightness(
    image::Union{MedImage,Array{Float32, 3}},
    value::Float64,
    mode::String,
)::Union{MedImage,Array{Float32, 3}}
    im = union_check_input(image)
    original_min = minimum(im)

    if mode == "additive"
        im[im .!= original_min] .+= value
    elseif mode == "multiplicative"
        im[im .!= original_min] .*= value
    else
        error("Invalid mode. Choose 'additive' or 'multiplicative'.")
    end

    return union_check_output(image, im)
end



"""
`augment_contrast(image::Union{MedImage,Array{Float32, 3}}, factor::Float64)::Union{MedImage,Array{Float32, 3}}`

Adjust the contrast of an image by scaling its pixel values around the mean.
\nSupports `MedImage` or 3D `Float32` arrays.

# Arguments
- `image`: The input image.
- `factor`: The scaling factor for contrast adjustment.

# Returns
- `MedImage` or `Array`: The contrast-adjusted image, with the same type as the input.
"""
function augment_contrast(image::Union{MedImage,Array{Float32, 3}}, factor::Float64)::Union{MedImage,Array{Float32, 3}}
    im = union_check_input(image)
    mn = mean(im)                       # Calculate the mean of the image.
    im .= (im .- mn) .* factor .+ mn    # Scale voxel values around the mean by factor.
    return union_check_output(image, im)# Return the contrast-corrected image with the same type as the input.
end

"""
`augment_gamma(image::Union{MedImage,Array{Float32, 3}}, gamma::Float64)::Union{MedImage,Array{Float32, 3}}`

Apply gamma correction to an image.
Gamma correction adjusts image luminance by applying a non-linear operation to voxel values.
It enhances shadow details with gamma < 1 and highlight details with gamma > 1, aligning image brightness with human visual perception.
\nSupports `MedImage` or 3D `Float32` arrays.

# Arguments
- `image`: The input image.
- `gamma`: The gamma correction factor.

# Returns
- `MedImage` or `Array`: Gamma-corrected image, with the same type as the input.
"""
function augment_gamma(image::Union{MedImage,Array{Float32, 3}}, gamma::Float64)::Union{MedImage,Array{Float32, 3}}
    im = union_check_input(image)

    min_val, max_val = extrema(im)                              # Get the minimum and maximum voxel values.
    normalized_data = (im .- min_val) ./ (max_val - min_val)    # Normalize voxel values.
    transformed_data = normalized_data .^ gamma                 # Apply gamma correction.
    im .= (transformed_data .* (max_val - min_val)) .+ min_val  # Denormalize voxel values.
    return union_check_output(image, im)                        # Return the gamma-corrected image with the same type as the input.
end


"""
`augment_gaussian_noise(image::Union{MedImage,Array{Float32, 3}}, variance::Float64)::Union{MedImage,Array{Float32, 3}}`

Add Gaussian noise to an image.
\nSupports `MedImage` or 3D `Float32` arrays.

# Arguments
- `image`: The input image.
- `variance`: The variance of the Gaussian noise to add.

# Returns
- `Array{Float32, 3}`: Noise-augmented image, with the same type as the input.
"""
function augment_gaussian_noise(image::Union{MedImage,Array{Float32, 3}}, variance::Float64)::Union{MedImage,Array{Float32, 3}}
    im = union_check_input(image)
    noise = rand(Normal(0.0, variance), size(im))               # Generate Gaussian noise.
    im .+= noise                                                # Add noise to the image.                       
    return union_check_output(image, im)                        # Return the noisy image with the same type as the input.
end

"""
`augment_rician_noise(image::Union{MedImage,Array{Float32, 3}}, variance::Float64)::Union{MedImage,Array{Float32, 3}}`

Add Rician noise to an image.
\nSupports `MedImage` or 3D `Float32` arrays.

# Arguments
- `image`: The input image.
- `variance`: The variance of the Rician noise.

# Returns
- `Array{Float32, 3}`: Noise-augmented image.
"""
function augment_rician_noise(image::Union{MedImage,Array{Float32, 3}}, variance::Float64)::Union{MedImage,Array{Float32, 3}}
    im = union_check_input(image)

    noise1 = rand(Normal(0.0, variance), size(im))            # Generate Gaussian noise.
    noise2 = rand(Normal(0.0, variance), size(im))            # Generate another Gaussian noise.
    im .= sqrt.((im .+ noise1).^2 + noise2.^2) .* sign.(im)   # Add Rician noise to the image.

    # Return the noisy image with the same type as the input.
    return union_check_output(image, im)
end


"""
`augment_mirror(image::Union{MedImage,Array{Float32, 3}}, axes=(1, 2, 3))::Union{MedImage,Array{Float32, 3}}`

Mirror an image along specified axes.
\nSupports `MedImage` or 3D `Float32` arrays.

# Arguments
- `image`: The input image.
- `axes`: A tuple indicating which axes to mirror (1, and/or 2, and/or 3).

# Returns
- `Array{Float32, 3}`: Mirrored image.
"""
function augment_mirror(image::Union{MedImage,Array{Float32, 3}}, axes=(1, 2, 3)::Tuple{Int, Int, Int})::Union{MedImage,Array{Float32, 3}}
    im = union_check_input(image)
    
    if 1 in axes
        im = im[end:-1:1, :, :]    # Mirror along the x-axis.
    end
    if 2 in axes
        im = im[:, end:-1:1, :]    # Mirror along the y-axis.
    end
    if 3 in axes
        im = im[:, :, end:-1:1]    # Mirror along the z-axis.
    end

    # Return the mirrored image with the same type as the input.
    return union_check_output(image, im)
end




function augment_scaling(
    image::Union{MedImage,Array{Float32, 3}},
    scale_factor::Float64,
    interpolator_enum,
)::Union{MedImage,Array{Float32, 3}}
    im = union_check_input(image)
    original_size = size(im)

    spacing     = get_spacing(image)
    new_spacing = spacing .* (1 / scale_factor)
    image_scaled = resample_to_spacing(image, new_spacing, interpolator_enum)
    im_scaled    = union_check_input(image_scaled)
    new_size     = size(im_scaled)

    if any(new_size .< original_size)
        pad_beg = Tuple(div.((original_size .- new_size), 2))
        pad_end = Tuple(original_size .- new_size .- pad_beg)
        new_image = pad_mi(image_scaled, pad_beg, pad_end, extrapolate_corner_median(im))
    elseif any(new_size .> original_size)
        crop_beg  = Tuple(div.((new_size .- original_size), 2))
        crop_size = original_size
        new_image = crop_mi(image_scaled, crop_beg, crop_size, interpolator_enum)
    else
        new_image = image_scaled
    end

    return union_check_output(image, union_check_input(new_image))
end


"""
`elastic_deformation3d(image, strength, interpolator_enum; processing_unit = "CPU", displacement = nothing)`

Move every voxel by a random displacement drawn from `strength * N(0, 1)` per
axis and resample the image there. Samples that land outside the image are 0.

# Arguments
- `image`: A `MedImage` or a 3D `Float32` array.
- `strength`: Standard deviation of the displacement, in voxels.
- `interpolator_enum`: `:Nearest_neighbour_en`, `:Linear_en` or `:B_spline_en`.
- `processing_unit`: `"CPU"` or `"GPU"`. Nearest-neighbour and linear sampling
  run in a KernelAbstractions kernel on either. `:B_spline_en` uses
  Interpolations.jl and runs on the CPU only.
- `displacement`: Optional `(dx, dy, dz)` arrays of the image size, to make the
  deformation reproducible. Drawn with `randn` when omitted.
"""
function elastic_deformation3d(
    image::Union{MedImage,Array{Float32, 3}},
    strength::Real,
    interpolator_enum;
    processing_unit::String = "CPU",
    displacement = nothing,
)
    img = union_check_input(image)

    # Displacement vectors for each image point, in the element type of the
    # image: Float64 fields would not run on Metal.
    T = eltype(img)
    dx, dy, dz = if displacement === nothing
        ntuple(_ -> randn(T, size(img)...) .* T(strength), 3)
    else
        map(d -> convert(Array{T, 3}, d), displacement)
    end

    if interpolator_enum == :B_spline_en
        processing_unit == "CPU" || error("elastic_deformation3d: :B_spline_en runs on the CPU only; use :Linear_en or :Nearest_neighbour_en with processing_unit = \"$processing_unit\".")
        return union_check_output(image, elastic_deformation_bspline(img, dx, dy, dz))
    elseif interpolator_enum == :Nearest_neighbour_en
        is_nearest = true
    elseif interpolator_enum == :Linear_en
        is_nearest = false
    else
        error("Unknown interpolator type!")
    end

    img_dev = backend_check(processing_unit, img)
    dev = KernelAbstractions.get_backend(img_dev)
    deformed_img = similar(img_dev)
    elastic_deformation_kernel(dev)(
        deformed_img,
        img_dev,
        backend_check(processing_unit, dx),
        backend_check(processing_unit, dy),
        backend_check(processing_unit, dz),
        is_nearest;
        ndrange = size(img),
    )
    KernelAbstractions.synchronize(dev)

    return union_check_output(image, Array(deformed_img))
end

# Cubic B-spline sampling through Interpolations.jl. The interpolation object
# is not a bits type, so this path cannot be a GPU kernel.
function elastic_deformation_bspline(img::Array{T, 3}, dx, dy, dz) where {T}
    itp = interpolate(img, BSpline(Cubic(Line(OnGrid()))))
    deformed_img = similar(img)
    size_x, size_y, size_z = size(img)
    for I in CartesianIndices(img)
        new_x = I[1] + dx[I]
        new_y = I[2] + dy[I]
        new_z = I[3] + dz[I]
        if 1 <= new_x <= size_x && 1 <= new_y <= size_y && 1 <= new_z <= size_z
            deformed_img[I] = itp(new_x, new_y, new_z)
        else
            deformed_img[I] = zero(T)
        end
    end
    return deformed_img
end

@kernel function elastic_deformation_kernel(
    deformed_img,
    @Const(img),
    @Const(displacement_x),
    @Const(displacement_y),
    @Const(displacement_z),
    is_nearest,
)
    I = @index(Global, Cartesian)
    size_x, size_y, size_z = size(img)

    new_x = I[1] + displacement_x[I]
    new_y = I[2] + displacement_y[I]
    new_z = I[3] + displacement_z[I]

    if 1 <= new_x <= size_x && 1 <= new_y <= size_y && 1 <= new_z <= size_z
        if is_nearest
            @inbounds deformed_img[I] = img[round(Int, new_x), round(Int, new_y), round(Int, new_z)]
        else
            x0 = floor(Int, new_x)
            y0 = floor(Int, new_y)
            z0 = floor(Int, new_z)
            x1 = min(x0 + 1, size_x)
            y1 = min(y0 + 1, size_y)
            z1 = min(z0 + 1, size_z)
            xd = new_x - x0
            yd = new_y - y0
            zd = new_z - z0
            @inbounds deformed_img[I] =
                (1 - zd) * (
                    (1 - yd) * (img[x0, y0, z0] * (1 - xd) + img[x1, y0, z0] * xd) +
                    yd * (img[x0, y1, z0] * (1 - xd) + img[x1, y1, z0] * xd)
                ) +
                zd * (
                    (1 - yd) * (img[x0, y0, z1] * (1 - xd) + img[x1, y0, z1] * xd) +
                    yd * (img[x0, y1, z1] * (1 - xd) + img[x1, y1, z1] * xd)
                )
        end
    else
        @inbounds deformed_img[I] = 0
    end
end

"""
`augment_gaussian_blur(image::Union{MedImage,Array{Float32, 3}}, sigma::Float64, shape::String, kernel_size::Int, processing_unit::String)::Union{MedImage,Array{Float32, 3}}`

Apply a Gaussian blur to an image using a specified sigma, kernel size, and kernel shape.
\nSupports `MedImage` or 3D `Float32` arrays.
\nSupports processing on different units (CPU, GPU, AMD).

# Arguments
- `image`: The input image, either a `MedImage` or a 3D `Float32` array.
- `sigma`: The standard deviation of the Gaussian kernel.
- `shape`: The dimensionality of the kernel ("2D" or "3D").
- `kernel_size`: The size of the kernel.
- `processing_unit`: The processing unit to use ("CPU", "GPU", or "AMD").

# Returns
- `Union{MedImage,Array{Float32, 3}}`: The blurred image.

# Errors
- Throws an error if an invalid processing unit is specified.
"""
function augment_gaussian_blur(image, sigma, shape, kernel_size, processing_unit)
    im = union_check_input(image)                                  
    kernel = create_gaussian_kernel(sigma, kernel_size, shape) # Create the Gaussian kernel.

    if shape == "2D"
        pad_x, pad_y = size(kernel) .÷ 2
        pad_z = pad_x
    elseif shape == "3D"
        pad_x, pad_y, pad_z = size(kernel) .÷ 2
    else
        error("shape must be \"2D\" or \"3D\"")
    end

    stretch = (pad_x, pad_x, pad_x)
    kernel = backend_check(processing_unit, kernel)          # Check and convert kernel for the specified backend.
    padded_im = pad_mi_stretch(im, stretch)                  # Apply padding to the image with values from the edges.
    padded_im = backend_check(processing_unit, padded_im)    # Check and convert padded image for the specified backend.
    img_x, img_y, img_z = size(padded_im)
    ndrange = (img_x, img_y, img_z)                          # Define the range of the image for kernel function.
    result = similar(padded_im)                              # Create a storage for the result.
    result = backend_check(processing_unit, result)          # Check and convert result storage for the specified backend.
    

    # backend_check has moved the arrays (and rejected an unknown processing
    # unit), so the backend is wherever they are now.
    dev = KernelAbstractions.get_backend(padded_im)

    # Apply the convolution using the appropriate backend and shape of the kernel.
    if shape == "2D"
        kernel_event = padded_convolution_kernel(dev)(
    result, padded_im, kernel, pad_x, pad_y;
    ndrange = ndrange
)
    elseif shape == "3D"
        kernel_event = padded_convolution_kernel_3D(dev)(
    result, padded_im, kernel, pad_x, pad_y, pad_z;
    ndrange = ndrange
)
    end    
    KernelAbstractions.synchronize(dev)
    result = Array(result)  # Convert the result to an array if needed.

    # Remove the padding from the result.
    if shape == "2D"
        final_result = result[1:end-(pad_x*2), 1:end-(pad_x*2), 1:end-(pad_x*2)]
    elseif shape == "3D"
        final_result = result[1:end-(pad_x*2), 1:end-(pad_x*2), 1:end-(pad_x*2)]
    end
    # Return the blurred image with the same type as the input.
    return union_check_output(image, final_result)
end

"""
`create_gaussian_kernel(sigma, kernel_size, shape="3D")`

Generate a Gaussian kernel with a given sigma and size, either in 2D or 3D.
Supporting function for `augment_gaussian_blur`.

# Arguments
- `sigma`: Standard deviation of the Gaussian kernel.
- `kernel_size`: Size of the kernel.
- `shape`: The dimensionality of the kernel ("2D" or "3D").

# Returns
- `Array`: The Gaussian kernel.
"""
function create_gaussian_kernel(sigma, kernel_size, shape="3D")
    if shape == "2D"    
        kernel_range = floor(Int, kernel_size / 2)  # Calculate the range of the kernel.
        kernel = [exp(-((x^2 + y^2) / (2 * sigma^2))) for x in -kernel_range:kernel_range, y in -kernel_range:kernel_range] # Create the kernel.
        kernel ./= sum(kernel) # Normalize the kernel.
        return kernel
    elseif shape == "3D"
        kernel_range = floor(Int, kernel_size / 2)  # Calculate the range of the kernel.
        kernel = [exp(-((x^2 + y^2 + z^2) / (2 * sigma^2))) for x in -kernel_range:kernel_range, y in -kernel_range:kernel_range, z in -kernel_range:kernel_range] # Create the kernel.
        kernel ./= sum(kernel) # Normalize the kernel.
        return kernel
    end
end

"""
Kernel function for `augment_gaussian_blur`.
"""
@kernel function padded_convolution_kernel(result, im, kernel, pad_x, pad_y)
    pad_z = pad_x
    idx = @index(Global, Cartesian)
    img_x, img_y, img_z = size(im)
    kernel_x, kernel_y = size(kernel)

    x, y, z = idx[1], idx[2], idx[3]

    ix_start = max(pad_x, x - pad_x)
    ix_end = min(img_x, x + pad_x)
    iy_start = max(pad_y, y - pad_y)
    iy_end = min(img_y, y + pad_y)
    iz_start = max(pad_z, z - pad_z)
    iz_end = min(img_z, z + pad_z)

    # accumulate in the element type of the inputs: Metal has no Float64
    value = zero(promote_type(eltype(im), eltype(kernel)))
    for ix = ix_start:ix_end
        for iy = iy_start:iy_end
            for iz = iz_start:iz_end
                m = ix - x + pad_x + 1
                n = iy - y + pad_y + 1
                p = iz - z + pad_z + 1 
                if m > 0 && m <= kernel_x && n > 0 && n <= kernel_y && p > 0
                    value += im[ix, iy, iz] * kernel[m, n]
                end
            end
        end
    end
    if x >= pad_x + 1 && x <= img_x - pad_x && y >= pad_y + 1 && y <= img_y - pad_y && z >= pad_z + 1 && z <= img_z - pad_z
        result[x - pad_x, y - pad_y, z - pad_z] = value
    end
end

"""
Kernel function for `augment_gaussian_blur`.
"""
@kernel function padded_convolution_kernel_3D(result, im, kernel, pad_x, pad_y, pad_z)
    idx = @index(Global, Cartesian)
    img_x, img_y, img_z = size(im)
    kernel_x, kernel_y, kernel_z = size(kernel)

    x, y, z = idx[1], idx[2], idx[3]


    # Extended index range to include padding

    # Rozszerzony zakres indeksów, aby uwzględnić padding

    ix_start = max(pad_x, x - pad_x)
    ix_end = min(img_x, x + pad_x)
    iy_start = max(pad_y, y - pad_y)
    iy_end = min(img_y, y + pad_y)
    iz_start = max(pad_z, z - pad_z)
    iz_end = min(img_z, z + pad_z)

    # accumulate in the element type of the inputs: Metal has no Float64
    value = zero(promote_type(eltype(im), eltype(kernel)))
    for ix = ix_start:ix_end
        for iy = iy_start:iy_end
            for iz = iz_start:iz_end
                m = ix - x + pad_x + 1
                n = iy - y + pad_y + 1
                p = iz - z + pad_z + 1 
                if m > 0 && m <= kernel_x && n > 0 && n <= kernel_y && p > 0 && p <= kernel_z
                    value += im[ix, iy, iz] * kernel[m, n, p]
                end
            end
        end
    end
    if x >= pad_x + 1 && x <= img_x - pad_x && y >= pad_y + 1 && y <= img_y - pad_y && z >= pad_z + 1 && z <= img_z - pad_z
        result[x - pad_x, y - pad_y, z - pad_z] = value
    end
end



function augment_simulate_low_resolution(image::Union{MedImage,Array{Float32, 3}}, blur_sigma::Float64, kernel_size::Int, downsample_scale::Float64)
    # Apply Gaussian blur
    blurred = augment_gaussian_blur(image, blur_sigma, "3D", kernel_size, "CPU")
    # Downsample
    downsampled = augment_scaling(blurred, downsample_scale, :Linear_en)
    # Upsample back
    upsampled = augment_scaling(downsampled, 1/downsample_scale, :Linear_en)

    return upsampled
end

# work in progress, this feature do not work in pipline
# function augment_simulate_low_resolution(image::Union{MedImage,Array{Float32, 3}}, blur_sigma::Float64, kernel_size::Int, downsample_scale::Float64)
#     #im = union_check(image)
#     blurred_voxel_data = augment_gaussian_blur(image, blur_sigma, kernel_size)
#     image_downsampled = augment_scaling(blurred_voxel_data, downsample_scale)
#     image_upsampled = augment_scaling(image_downsampled, 1/downsample_scale)

#     return image_upsampled
# end