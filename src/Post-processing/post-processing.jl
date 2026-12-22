"""
    largest_connected_components(mask::AbstractArray{<:Real, 3}, n_lcc::Int; use_gpu::Bool = CUDA.functional())

Extract the `n_lcc` largest 26-connected foreground components from a 3-D binary
`mask` (non-zero entries are treated as foreground).

Returns a `Vector{BitArray{3}}` sorted in descending order of component voxel
count, containing at most `n_lcc` masks (or an empty vector if there are no
foreground voxels or `n_lcc == 0`).

When `use_gpu` is `true` and `CUDA.functional()` is `true`, label propagation
runs on the GPU; otherwise an exact CPU breadth-first search is used.
"""
function largest_connected_components(
	mask::AbstractArray{<:Real, 3},
	n_lcc::Int;
	use_gpu::Bool = CUDA.functional(),
)
	n_lcc < 0 && throw(ArgumentError("n_lcc must be non-negative, got $n_lcc"))
	n_lcc == 0 && return BitArray{3}[]

	labels_cpu = if use_gpu && CUDA.functional()
		_lcc_labels_gpu(Array{Int32}(mask .!= 0))
	else
		_lcc_labels_cpu(mask)
	end

	return _top_n_component_masks(labels_cpu, n_lcc)
end

function _top_n_component_masks(labels::Array{Int32, 3}, n_lcc::Int)
	counts = Dict{Int32, Int}()
	@inbounds for l in labels
		if l != 0
			counts[l] = get(counts, l, 0) + 1
		end
	end

	isempty(counts) && return BitArray{3}[]

	sorted_labels = sort!(collect(counts); by = p -> p.second, rev = true)
	top_n = min(n_lcc, length(sorted_labels))
	return [BitArray(labels .== sorted_labels[i].first) for i in 1:top_n]
end

function _lcc_labels_cpu(mask::AbstractArray{<:Real, 3})
	W, H, D = size(mask)
	labels = zeros(Int32, W, H, D)
	next_label = Int32(0)
	queue = CartesianIndex{3}[]

	@inbounds for k in 1:D, j in 1:H, i in 1:W
		if mask[i, j, k] != 0 && labels[i, j, k] == 0
			next_label += Int32(1)
			labels[i, j, k] = next_label
			push!(queue, CartesianIndex(i, j, k))

			while !isempty(queue)
				curr = pop!(queue)
				cx, cy, cz = Tuple(curr)
				for dz in -1:1, dy in -1:1, dx in -1:1
					(dx == 0 && dy == 0 && dz == 0) && continue
					nx, ny, nz = cx + dx, cy + dy, cz + dz
					if 1 <= nx <= W && 1 <= ny <= H && 1 <= nz <= D
						if mask[nx, ny, nz] != 0 && labels[nx, ny, nz] == 0
							labels[nx, ny, nz] = next_label
							push!(queue, CartesianIndex(nx, ny, nz))
						end
					end
				end
			end
		end
	end

	return labels
end

function _lcc_labels_gpu(mask::Array{Int32, 3})
	mask_gpu = CuArray(mask)
	labels_gpu = CUDA.fill(zero(Int32), size(mask))
	labels_next_gpu = CUDA.fill(zero(Int32), size(mask))

	dev = get_backend(labels_gpu)
	ndrange = size(mask)

	event = initialize_labels_kernel(dev)(mask_gpu, labels_gpu; ndrange = ndrange)
	!isnothing(event) && wait(event)

	for _ in 1:maximum(ndrange)
		event = propagate_labels_kernel(dev)(mask_gpu, labels_gpu, labels_next_gpu; ndrange = ndrange)
		!isnothing(event) && wait(event)
		labels_gpu, labels_next_gpu = labels_next_gpu, labels_gpu
	end

	return Array(labels_gpu)
end

@kernel function initialize_labels_kernel(mask, labels)
	idx = @index(Global, Linear)

	if mask[idx] != 0
		labels[idx] = Int32(idx)
	else
		labels[idx] = zero(Int32)
	end
end

@kernel function propagate_labels_kernel(mask, labels, labels_next)
	idx = @index(Global, Cartesian)
	if idx in CartesianIndices(mask)
		if mask[idx] != 0
			min_label = labels[idx]

			# Check 26-connectivity (3x3x3 neighborhood)
			for i in -1:1, j in -1:1, k in -1:1
				(i == 0 && j == 0 && k == 0) && continue

				neighbor = idx + CartesianIndex(i, j, k)

				if neighbor in CartesianIndices(mask) && mask[neighbor] != 0
					if labels[neighbor] < min_label
						min_label = labels[neighbor]
					end
				end
			end
			labels_next[idx] = min_label
		else
			labels_next[idx] = zero(Int32)
		end
	end
end

"""
    apply_largest_connected_components(y_pred, thresholds, n_lcc; use_gpu=CUDA.functional())

Binarize a model prediction volume using `thresholds` and retain only the `n_lcc`
largest 26-connected components per channel (and per batch element, if batched).

Supported shapes for `y_pred`:
- 3-D `(W, H, D)` with a scalar `threshold::Real`
- 4-D `(W, H, D, C)` with a scalar `Real` or a length-`C` vector of per-channel thresholds
- 5-D `(W, H, D, C, B)` with a scalar `Real` or a length-`C` vector of per-channel thresholds

Returns a `Float32` array of the same shape as `y_pred` containing `1.0f0` for
retained foreground voxels and `0.0f0` elsewhere.
"""
function apply_largest_connected_components(
	y_pred::AbstractArray{<:Real, 3},
	threshold::Real,
	n_lcc::Int;
	use_gpu::Bool = CUDA.functional(),
)
	n_lcc < 0 && throw(ArgumentError("n_lcc must be non-negative, got $n_lcc"))
	out = zeros(Float32, size(y_pred))
	n_lcc == 0 && return out

	binary_mask = Array(y_pred) .>= threshold
	components = largest_connected_components(binary_mask, n_lcc; use_gpu = use_gpu)
	if !isempty(components)
		combined = reduce((a, b) -> a .| b, components)
		out .= Float32.(combined)
	end
	return out
end

function apply_largest_connected_components(
	y_pred::AbstractArray{<:Real, 4},
	thresholds::Union{Real, AbstractVector{<:Real}},
	n_lcc::Int;
	use_gpu::Bool = CUDA.functional(),
)
	n_channels = size(y_pred, 4)
	thresh_vec = _resolve_channel_thresholds(thresholds, n_channels)
	out = zeros(Float32, size(y_pred))
	n_lcc == 0 && return out

	for c in 1:n_channels
		out[:, :, :, c] = apply_largest_connected_components(
			view(y_pred, :, :, :, c),
			thresh_vec[c],
			n_lcc;
			use_gpu = use_gpu,
		)
	end
	return out
end

function apply_largest_connected_components(
	y_pred::AbstractArray{<:Real, 5},
	thresholds::Union{Real, AbstractVector{<:Real}},
	n_lcc::Int;
	use_gpu::Bool = CUDA.functional(),
)
	n_channels = size(y_pred, 4)
	n_batches = size(y_pred, 5)
	thresh_vec = _resolve_channel_thresholds(thresholds, n_channels)
	out = zeros(Float32, size(y_pred))
	n_lcc == 0 && return out

	for b in 1:n_batches, c in 1:n_channels
		out[:, :, :, c, b] = apply_largest_connected_components(
			view(y_pred, :, :, :, c, b),
			thresh_vec[c],
			n_lcc;
			use_gpu = use_gpu,
		)
	end
	return out
end

function _resolve_channel_thresholds(thresholds::Real, n_channels::Int)
	return fill(Float32(thresholds), n_channels)
end

function _resolve_channel_thresholds(thresholds::AbstractVector{<:Real}, n_channels::Int)
	length(thresholds) == n_channels || throw(
		ArgumentError(
			"Expected $n_channels per-channel thresholds, got $(length(thresholds))",
		),
	)
	return Float32.(thresholds)
end
