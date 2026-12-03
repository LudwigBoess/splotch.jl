# Custom readers: a user function returns the particles of one file.

"""Files of a custom-format input (`input.files`, or the files matching `input.glob`)."""
function custom_files(inp::InputSpec)
    !isempty(inp.files) && return inp.files
    isempty(inp.glob) && throw(ArgumentError("input.format = \"custom\" needs input.files or input.glob"))
    dir, pat = dirname(inp.glob), basename(inp.glob)
    rx = Regex("^" * replace(pat, "." => "\\.", "*" => ".*", "?" => ".") * "\$")
    fs = sort([joinpath(dir, f) for f in readdir(isempty(dir) ? "." : dir) if occursin(rx, f)])
    isempty(fs) && throw(ArgumentError("no files match input.glob = $(inp.glob)"))
    return fs
end

"""
Convert the NamedTuple returned by a custom reader into per-species raw slices. Required fields:
`pos` (3 × n), `hsml`, `color` (n or 3 × n), `intensity`; optional: `species` (indices into
`[[species]]`, default 1), `id`, `vel`, `absorption`. The `fac` of each species field applies.
"""
function custom_slices(res, cfg::Config, where::AbstractString)
    bad(msg) = throw(ArgumentError("custom reader ($where): $msg"))
    res isa NamedTuple || bad("returned $(typeof(res)), expected a NamedTuple")
    for k in (:pos, :hsml, :color, :intensity)
        haskey(res, k) || bad("missing field $k")
    end
    n = size(res.pos, 2)
    size(res.pos, 1) == 3 || bad("pos must be 3 × n")
    length(res.hsml) == n && length(res.intensity) == n || bad("hsml and intensity need $n values")
    sp = haskey(res, :species) ? Int.(res.species) : ones(Int, n)
    length(sp) == n || bad("species needs $n values")
    out = Pair{Int,SpeciesRaw}[]
    for t in sort(unique(sp))
        1 <= t <= length(cfg.species) || bad("species index $t outside 1:$(length(cfg.species))")
        idx = findall(==(t), sp)
        s = cfg.species[t]
        col = res.color isa AbstractMatrix ? Matrix{Float32}(res.color[:, idx]) : reshape(Float32.(res.color[idx]), 1, :)
        size(col, 1) == (s.color.vector ? 3 : 1) || bad("color of species $t must have $(s.color.vector ? 3 : 1) rows")
        absb = nothing
        if !isnothing(s.absorption)
            if haskey(res, :absorption)
                a = res.absorption
                absb = a isa AbstractMatrix ? Matrix{Float32}(a[:, idx]) : reshape(Float32.(a[idx]), 1, :)
            else
                absb = fill(Float32(fixvalue(s.absorption, :absorption)), s.absorption.vector ? 3 : 1, length(idx))
            end
            absb .*= Float32(s.absorption.fac)
        end
        push!(out, t => SpeciesRaw(Matrix{Float32}(res.pos[:, idx]), Float32.(res.hsml[idx]) .* Float32(s.size.fac),
                                   col .* Float32(s.color.fac), Float32.(res.intensity[idx]) .* Float32(s.intensity.fac),
                                   absb, haskey(res, :id) ? UInt64.(res.id[idx]) : nothing,
                                   haskey(res, :vel) ? Matrix{Float32}(res.vel[:, idx]) : nothing))
    end
    return out
end

"""Read this process's share of a custom-format input (whole files per process)."""
function read_custom(cfg::Config; part::Int=1, nparts::Int=1)
    files = custom_files(cfg.input)
    f = user_function(cfg.input.reader)
    slices = Pair{Int,SpeciesRaw}[]
    for (k, file) in enumerate(files)
        mod1(k, nparts) == part || continue
        res = Base.invokelatest(f, FileContext(file, k, cfg, cfg.input.units))
        append!(slices, custom_slices(res, cfg, "file $file, worker $(Distributed.myid())"))
    end
    meta = SnapshotMeta(1.0, 0.0, cfg.input.boxsize, 0.3, 0.7, 0.7)
    return slices, meta
end
